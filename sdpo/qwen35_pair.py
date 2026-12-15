"""Qwen3.5 hybrid LMs (Gated DeltaNet + gated full attention) with explicit
state, for tree speculative decoding with a standalone draft
(Qwen3.5-0.8B draft / Qwen3.5-9B target; both models are hybrids).

Why not HF's own cached forward: Qwen3_5GatedDeltaNet only continues from its
cache for seq_len == 1. A multi-token step with a cache restarts the delta
rule from a zero state and the conv from zero padding, which is wrong for
verify / commit. ``HybridLM`` re-runs the same HF modules (same weights) with
the state handled here:

  * GDN layer: conv state [R, C, K-1] (last K-1 conv inputs) and recurrent
    state [R, Hv, dk, dv] fp32. Right padding is an exact no-op (beta = 0 and
    g = 0 leave the recurrent state unchanged; the conv state is gathered at
    each row's last real token), so rows of different lengths batch together.
  * attention layer: committed KV [B, Hkv, cap, d] plus per-row length.

``run`` evaluates tokens [B, M, T]: M query rows per committed row b (tree
nodes or root-to-leaf paths). Each query row sees the committed KV of b,
optional per-row "local" KV (its tree ancestors) and its own tokens causally.
Its GDN layers start from given per-row states (default: b's committed state).

The delta rule uses gdn_lm.delta_rule: fla Triton kernels on CUDA, a naive
recurrence on CPU (tests).
"""

import torch
import torch.nn.functional as F

from gdn_lm import delta_rule, l2norm


def load_qwen35(path, dtype=torch.bfloat16, device="cpu"):
    """Text-only Qwen3_5ForCausalLM from a Qwen3.5 (ConditionalGeneration) checkpoint
    or a local dir with a text config."""
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    cfg = AutoConfig.from_pretrained(path)
    tcfg = getattr(cfg, "text_config", None) or cfg
    if getattr(cfg, "tie_word_embeddings", None) is not None:
        tcfg.tie_word_embeddings = cfg.tie_word_embeddings
    m = Qwen3_5ForCausalLM.from_pretrained(path, config=tcfg, dtype=dtype,
                                           device_map=None if str(device) == "cpu" else device)
    return m.to(device).eval()


class HybridCache:
    """Committed state of B sequences for one model."""

    def __init__(self, conv, rec, k, v, lens):
        self.conv, self.rec, self.k, self.v, self.lens = conv, rec, k, v, lens

    def select(self, idx):
        sel = lambda d: {i: t.index_select(0, idx) for i, t in d.items()}  # noqa: E731
        return HybridCache(sel(self.conv), sel(self.rec), sel(self.k), sel(self.v),
                           self.lens.index_select(0, idx))

    @property
    def B(self):
        return self.lens.numel()


class NodeState:
    """Per-node draft state inside a tree: GDN states and ancestor KV (rows R)."""

    def __init__(self, conv, rec, k, v):
        self.conv, self.rec, self.k, self.v = conv, rec, k, v

    def select(self, idx):
        sel = lambda d: {i: t.index_select(0, idx) for i, t in d.items()}  # noqa: E731
        return NodeState(sel(self.conv), sel(self.rec), sel(self.k), sel(self.v))


class HybridLM:
    def __init__(self, hf):
        self.hf = hf
        self.cfg = cfg = hf.config
        self.model = hf.model
        self.layers = hf.model.layers
        self.types = list(cfg.layer_types)
        self.gdn_ids = [i for i, t in enumerate(self.types) if t == "linear_attention"]
        self.att_ids = [i for i, t in enumerate(self.types) if t == "full_attention"]
        self.K = cfg.linear_conv_kernel_dim

    @property
    def device(self):
        return self.hf.lm_head.weight.device

    @property
    def dtype(self):
        return self.hf.lm_head.weight.dtype

    def logits(self, h):
        return self.hf.lm_head(h)

    # ---------------- cache ----------------

    def new_cache(self, B, cap):
        dev, dt = self.device, self.dtype
        conv, rec, k, v = {}, {}, {}, {}
        for i in self.gdn_ids:
            m = self.layers[i].linear_attn
            conv[i] = torch.zeros(B, m.conv_dim, self.K - 1, device=dev, dtype=dt)
            rec[i] = torch.zeros(B, m.num_v_heads, m.head_k_dim, m.head_v_dim, device=dev,
                                 dtype=torch.float32)
        for i in self.att_ids:
            a = self.layers[i].self_attn
            hkv = self.cfg.num_key_value_heads
            k[i] = torch.zeros(B, hkv, cap, a.head_dim, device=dev, dtype=dt)
            v[i] = torch.zeros(B, hkv, cap, a.head_dim, device=dev, dtype=dt)
        return HybridCache(conv, rec, k, v, torch.zeros(B, dtype=torch.long, device=dev))

    # ---------------- layers ----------------

    def _gdn(self, mod, x, conv0, rec0, vmask):
        """x [R, T, D]; conv0 [R, C, K-1]; rec0 [R, Hv, dk, dv]; vmask [R, T] bool."""
        R, T, _ = x.shape
        qkv = mod.in_proj_qkv(x).transpose(1, 2)                       # [R, C, T]
        z = mod.in_proj_z(x).reshape(R, T, -1, mod.head_v_dim)
        b = mod.in_proj_b(x)
        a = mod.in_proj_a(x)
        full = torch.cat([conv0.to(qkv.dtype), qkv], dim=-1)           # [R, C, K-1+T]
        y = F.silu(F.conv1d(full, mod.conv1d.weight, mod.conv1d.bias, groups=full.shape[1]))
        nval = vmask.sum(1)
        idx = nval[:, None] + torch.arange(self.K - 1, device=x.device)
        conv1 = full.gather(2, idx[:, None, :].expand(R, full.shape[1], self.K - 1))
        y = y.transpose(1, 2)
        q, k, v = torch.split(y, [mod.key_dim, mod.key_dim, mod.value_dim], dim=-1)
        q = q.reshape(R, T, -1, mod.head_k_dim)
        k = k.reshape(R, T, -1, mod.head_k_dim)
        v = v.reshape(R, T, -1, mod.head_v_dim)
        vm = vmask.to(torch.float32)[..., None]
        beta = b.sigmoid().float() * vm
        g = -mod.A_log.float().exp() * F.softplus(a.float() + mod.dt_bias.float()) * vm
        rep = mod.num_v_heads // mod.num_k_heads
        if rep > 1:
            q = q.repeat_interleave(rep, dim=2)
            k = k.repeat_interleave(rep, dim=2)
        q, k = l2norm(q), l2norm(k)
        o, rec1 = delta_rule(q, k, v, g, beta.to(v.dtype), h0=rec0, want_state=True)
        o = mod.norm(o.reshape(-1, mod.head_v_dim), z.reshape(-1, mod.head_v_dim))
        return mod.out_proj(o.reshape(R, T, -1)), conv1, rec1

    def _attn(self, mod, x, cache, loc, cos, sin, P):
        """x [B, M, T, D]; loc (k, v) [B*M, Hkv, P, d] or None; returns out and the
        query rows' own KV (loc + these tokens) [B*M, Hkv, P+T, d]."""
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
        B, M, T, _ = x.shape
        R = B * M
        hd = mod.head_dim
        qg = mod.q_proj(x).view(B, M, T, -1, hd * 2)
        q, gate = torch.chunk(qg, 2, dim=-1)
        gate = gate.reshape(B, M, T, -1)
        q = mod.q_norm(q).reshape(R, T, -1, hd).transpose(1, 2)              # [R, Hq, T, d]
        k = mod.k_norm(mod.k_proj(x).view(B, M, T, -1, hd)).reshape(R, T, -1, hd).transpose(1, 2)
        v = mod.v_proj(x).view(R, T, -1, hd).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if loc is not None:
            lk, lv = torch.cat([loc[0], k], 2), torch.cat([loc[1], v], 2)
        else:
            lk, lv = k, v
        Hq, Hkv = q.shape[1], k.shape[1]
        G = Hq // Hkv
        S = lk.shape[2]
        qq = q.float().view(B, M, Hkv, G, T, hd) * mod.scaling
        s_l = torch.einsum("bmhgtd,bmhsd->bmhgts", qq, lk.float().view(B, M, Hkv, S, hd))
        t_i = torch.arange(T, device=x.device)
        s_i = torch.arange(S, device=x.device)
        vis = (s_i[None, :] < P) | ((s_i[None, :] - P) <= t_i[:, None])       # [T, S]
        s_l = s_l.masked_fill(~vis, float("-inf"))
        L = int(cache.lens.max().item()) if cache is not None else 0
        if L > 0:
            ck = cache.k[mod.layer_idx][:, :, :L].float()
            cv = cache.v[mod.layer_idx][:, :, :L].float()
            s_c = torch.einsum("bmhgtd,bhld->bmhgtl", qq, ck)
            cmask = torch.arange(L, device=x.device)[None, :] < cache.lens[:, None]   # [B, L]
            s_c = s_c.masked_fill(~cmask[:, None, None, None, None, :], float("-inf"))
            p = torch.softmax(torch.cat([s_c, s_l], -1), dim=-1)
            o = torch.einsum("bmhgtl,bhld->bmhgtd", p[..., :L], cv)
            o = o + torch.einsum("bmhgts,bmhsd->bmhgtd", p[..., L:],
                                 lv.float().view(B, M, Hkv, S, hd))
        else:
            p = torch.softmax(s_l, dim=-1)
            o = torch.einsum("bmhgts,bmhsd->bmhgtd", p, lv.float().view(B, M, Hkv, S, hd))
        o = o.permute(0, 1, 4, 2, 3, 5).reshape(B, M, T, Hq * hd).to(x.dtype)
        o = o * torch.sigmoid(gate)
        return mod.o_proj(o), (lk, lv)

    # ---------------- forward ----------------

    def run(self, cache, tokens, valid=None, gdn_in=None, local=None):
        """tokens [B, M, T] continuing the committed rows of `cache` (B rows).
        valid [B, M] real tokens per query row (default T); padding is a no-op.
        gdn_in: (conv {i: [B*M, ...]}, rec {i: ...}) start states (default: cache rows).
        local: ({i: k [B*M, Hkv, P, d]}, {i: v}) keys between the cache and the tokens.
        Returns (hidden [B, M, T, D] after the final norm, gdn_out (conv, rec) dicts,
        kv_out (k, v) dicts [B*M, Hkv, P+T, d])."""
        B, M, T = tokens.shape
        R = B * M
        dev = tokens.device
        if valid is None:
            valid = torch.full((B, M), T, dtype=torch.long, device=dev)
        vmask = (torch.arange(T, device=dev)[None, None, :] < valid[..., None]).reshape(R, T)
        P = 0
        if local is not None and self.att_ids:
            P = local[0][self.att_ids[0]].shape[2]
        lens = cache.lens if cache is not None else torch.zeros(B, dtype=torch.long, device=dev)
        pos = (lens[:, None, None] + P + torch.arange(T, device=dev)[None, None, :]
               ).expand(B, M, T).reshape(R, T)
        h = self.model.embed_tokens(tokens)                                    # [B, M, T, D]
        cos, sin = self.model.rotary_emb(h, pos)
        if gdn_in is None:
            rows = torch.arange(B, device=dev).repeat_interleave(M)
            gdn_in = ({i: cache.conv[i].index_select(0, rows) for i in self.gdn_ids},
                      {i: cache.rec[i].index_select(0, rows) for i in self.gdn_ids})
        conv_out, rec_out, k_out, v_out = {}, {}, {}, {}
        D = h.shape[-1]
        for i, layer in enumerate(self.layers):
            res = h
            x = layer.input_layernorm(h)
            if self.types[i] == "linear_attention":
                o, c1, r1 = self._gdn(layer.linear_attn, x.reshape(R, T, D), gdn_in[0][i],
                                      gdn_in[1][i], vmask)
                conv_out[i], rec_out[i] = c1, r1
                o = o.view(B, M, T, D)
            else:
                loc = (local[0][i], local[1][i]) if local is not None else None
                o, (lk, lv) = self._attn(layer.self_attn, x, cache, loc, cos, sin, P)
                k_out[i], v_out[i] = lk, lv
            h = res + o
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        h = self.model.norm(h)
        return h, (conv_out, rec_out), (k_out, v_out)

    # ---------------- decoding API ----------------

    @torch.no_grad()
    def commit(self, cache, seqs):
        """Append token lists seqs[b] (lengths may differ, each >= 1) to row b of
        `cache` (in place). Returns logits [B, V] at each row's last new token."""
        B = len(seqs)
        T = max(len(s) for s in seqs)
        dev = self.device
        tok = torch.zeros(B, 1, T, dtype=torch.long, device=dev)
        for b, s in enumerate(seqs):
            tok[b, 0, :len(s)] = torch.tensor(s, device=dev)
        nv = torch.tensor([len(s) for s in seqs], device=dev)
        h, (conv, rec), (ks, vs) = self.run(cache, tok, valid=nv[:, None])
        for i in self.gdn_ids:
            cache.conv[i], cache.rec[i] = conv[i], rec[i]
        if self.att_ids:
            b_idx = torch.cat([torch.full((len(s),), b, device=dev, dtype=torch.long)
                               for b, s in enumerate(seqs)])
            t_idx = torch.cat([torch.arange(len(s), device=dev) for s in seqs])
            p_idx = cache.lens[b_idx] + t_idx
            if int(p_idx.max().item()) >= cache.k[self.att_ids[0]].shape[2]:
                raise RuntimeError("HybridCache capacity exceeded")
            for i in self.att_ids:
                cache.k[i][b_idx, :, p_idx] = ks[i][b_idx, :, t_idx]
                cache.v[i][b_idx, :, p_idx] = vs[i][b_idx, :, t_idx]
        cache.lens = cache.lens + nv
        last = h[torch.arange(B, device=dev), 0, nv - 1]
        return self.logits(last)

    @torch.no_grad()
    def path_logits(self, cache, ptok, valid):
        """ptok [B, M, T] root-to-leaf paths continuing each committed row; logits
        [B, M, T, V]. Nothing is written to the cache."""
        h, _, _ = self.run(cache, ptok, valid=valid)
        return self.logits(h)

    @torch.no_grad()
    def node_step(self, cache, node_st, parent_rows, tokens, B):
        """One draft step for N = B * n tree nodes (row-major by committed row b):
        node j continues row parent_rows[j] of node_st (or of `cache` when node_st
        is None, i.e. the first depth) with its token. Returns (logits [N, V],
        NodeState of the N nodes)."""
        N = tokens.numel()
        n = N // B
        if node_st is None:
            conv = {i: cache.conv[i].index_select(0, parent_rows) for i in self.gdn_ids}
            rec = {i: cache.rec[i].index_select(0, parent_rows) for i in self.gdn_ids}
            local = None
        else:
            st = node_st.select(parent_rows)
            conv, rec, local = st.conv, st.rec, (st.k, st.v)
        h, (c1, r1), (ks, vs) = self.run(cache, tokens.view(B, n, 1), gdn_in=(conv, rec),
                                         local=local)
        return self.logits(h.view(N, -1)), NodeState(c1, r1, ks, vs)

    @torch.no_grad()
    def full_logits(self, ids):
        """Reference: logits [1, T, V] of one plain forward from an empty state."""
        cache = self.new_cache(1, ids.shape[1] + 1)
        h, _, _ = self.run(cache, ids.view(1, 1, -1))
        return self.logits(h[:, 0])


def cache_cap(prompt_lens, max_new, gamma):
    return int(max(prompt_lens)) + int(max_new) + int(gamma) + 4
