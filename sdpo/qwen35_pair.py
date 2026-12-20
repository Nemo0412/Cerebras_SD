"""Qwen3.5 hybrid LMs (Gated DeltaNet + gated full attention) with explicit
state, for tree speculative decoding with a standalone draft
(Qwen3.5-0.8B draft / Qwen3.5-9B target; both models are hybrids).

Why not HF's own cached forward: Qwen3_5GatedDeltaNet only continues from its
cache for seq_len == 1. A multi-token step with a cache restarts the delta
rule from a zero state and the conv from zero padding. ``HybridLM`` re-runs the
same HF modules (same weights) with the state handled here.

Committed state (HybridCache): per GDN layer the conv state [B, C, K-1] and the
recurrent state S0 [B, Hv, dk, dv] fp32; per attention layer the KV
[B, Hkv, cap, d] and a length per row. ``commit`` / ``run`` advance it over a
plain token sequence (prefill; right padding is an exact no-op: beta = g = 0).

Trees follow SpecLA (arXiv 2607.16673, Sec. 4.2 / 5):
  * tree-masked verification: every tree node's GDN output is computed from the
    same committed S0 in closed form, with the delta rule's UT transform
    restricted to ancestors (no per-branch state copies, no root-to-leaf replay):
        G_i = sum of log-decays g over i's ancestors-or-self
        u_i + sum_{j proper anc of i} beta_i e^{G_i-G_j} (k_i.k_j) u_j
            = beta_i (v_i - e^{G_i} S0^T k_i)            (unit-lower solve)
        o_i = scale * (e^{G_i} S0^T q_i + sum_{j anc-or-self} e^{G_i-G_j} (q_i.k_j) u_j)
  * factor buffering: the per-node factors (k, u, g, conv inputs, attention KV)
    stay in a TreeBuf; committing an accepted root-to-node path gathers them,
        S_A = e^{G_a} S0 + sum_{j on path} e^{G_a-G_j} k_j u_j^T,
    with no recomputation;
  * delayed update: the correction token is not run on its own; it is the root
    of the next round's tree.
SpecLA covers pure-GDN targets only. For the hybrid's attention layers a node
attends to the committed KV plus its ancestors-or-self (tree mask), and the GDN
short conv reads the K-1 previous inputs along the node's ancestor chain
(falling back into the committed conv state). The math is SpecLA's; the
implementation is plain PyTorch (no Triton kernels): alpha, not latency.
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


class TreeBuf:
    """Factors of the tree nodes processed so far in one round (rows B, nodes N).
    anc[b, i, j]: node j is i or an ancestor of i. Nodes are added in topological
    order (parents first). up[b, i, d]: where node i's conv input at distance d
    lives in cat(committed conv state (K-1 slots), node inputs)."""

    def __init__(self, B, K, dev):
        self.N = 0
        self.anc = torch.zeros(B, 0, 0, dtype=torch.bool, device=dev)
        self.pos = torch.zeros(B, 0, dtype=torch.long, device=dev)
        self.up = torch.zeros(B, 0, K, dtype=torch.long, device=dev)
        self.gdn = {}    # layer -> {"x": [B,N,C], "k": [B,N,H,dk], "u": [B,N,H,dv], "g": [B,N,H]}
        self.att = {}    # layer -> (k, v) [B, Hkv, N, d]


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

    # ---------------- trees (SpecLA) ----------------

    def new_tree(self, B):
        return TreeBuf(B, self.K, self.device)

    def _tree_meta(self, cache, buf, parent):
        """Extend anc / pos / up for new nodes with parents `parent` [B, n]
        (index of an earlier node, -1 = continues the committed sequence)."""
        B, n = parent.shape
        Nb, N, K = buf.N, buf.N + parent.shape[1], self.K
        dev = parent.device
        ar = torch.arange(B, device=dev)
        anc = torch.zeros(B, N, N, dtype=torch.bool, device=dev)
        anc[:, :Nb, :Nb] = buf.anc
        pos = torch.cat([buf.pos, torch.zeros(B, n, dtype=torch.long, device=dev)], 1)
        up = torch.cat([buf.up, torch.zeros(B, n, K, dtype=torch.long, device=dev)], 1)
        root_up = torch.arange(K - 2, -1, -1, device=dev)          # distance 1.. -> conv slots
        for t in range(n):
            i = Nb + t
            p = parent[:, t]
            root = p < 0
            pc = p.clamp(min=0)
            if (p >= i).any():
                raise ValueError("tree nodes must come after their parents")
            row = anc[ar, pc] & ~root[:, None]
            row[:, i] = True
            anc[:, i] = row
            pos[:, i] = torch.where(root, cache.lens, pos[ar, pc] + 1)
            up[:, i, 0] = K - 1 + i
            if K > 1:
                up[:, i, 1:] = torch.where(root[:, None], root_up[None, :], up[ar, pc, :K - 1])
        return anc, pos, up

    def _gdn_tree(self, i, mod, x, cache, buf, anc, up, valid):
        """Tree-masked GDN layer for n new nodes (x [B, n, D])."""
        B, n, _ = x.shape
        Nb = buf.N
        K = self.K
        old = buf.gdn.get(i)
        qkv = mod.in_proj_qkv(x)                                        # [B, n, C]
        C = qkv.shape[-1]
        z = mod.in_proj_z(x).reshape(B, n, -1, mod.head_v_dim)
        bb = mod.in_proj_b(x)
        aa = mod.in_proj_a(x)
        allx = qkv if old is None else torch.cat([old["x"], qkv], 1)    # [B, N, C]
        Z = torch.cat([cache.conv[i].transpose(1, 2).to(qkv.dtype), allx], 1)
        win = Z.gather(1, up[:, Nb:].reshape(B, n * K, 1).expand(-1, -1, C)).view(B, n, K, C)
        w = mod.conv1d.weight[:, 0, :].flip(-1).t()                     # [K, C]: distance d
        y = (win.float() * w.float()[None, None]).sum(2)
        if mod.conv1d.bias is not None:
            y = y + mod.conv1d.bias.float()
        y = F.silu(y).to(qkv.dtype)
        q, k, v = torch.split(y, [mod.key_dim, mod.key_dim, mod.value_dim], dim=-1)
        q = q.reshape(B, n, -1, mod.head_k_dim)
        k = k.reshape(B, n, -1, mod.head_k_dim)
        v = v.reshape(B, n, -1, mod.head_v_dim).float()
        rep = mod.num_v_heads // mod.num_k_heads
        if rep > 1:
            q = q.repeat_interleave(rep, dim=2)
            k = k.repeat_interleave(rep, dim=2)
        q, k = l2norm(q.float()), l2norm(k.float())
        q = q * mod.head_k_dim ** -0.5
        vm = valid.float()[..., None]
        beta = bb.float().sigmoid() * vm                                # [B, n, H]
        g = -mod.A_log.float().exp() * F.softplus(aa.float() + mod.dt_bias.float()) * vm
        k_all = k if old is None else torch.cat([old["k"], k], 1)       # [B, N, H, dk]
        g_all = g if old is None else torch.cat([old["g"], g], 1)
        G = torch.einsum("bij,bjh->bih", anc.float(), g_all)            # [B, N, H]
        Gn = G[:, Nb:]
        D = Gn[:, :, None, :] - G[:, None, :, :]                        # [B, n, N, H]
        anc_n = anc[:, Nb:]                                             # [B, n, N] incl. self
        pan = anc_n.clone()
        tt = torch.arange(n, device=x.device)
        pan[:, tt, Nb + tt] = False
        S0 = cache.rec[i].float()                                       # [B, H, dk, dv]
        dec_p = torch.exp(D.masked_fill(~pan[..., None], float("-inf")))
        Acoef = beta[:, :, None, :] * dec_p * torch.einsum("bihd,bjhd->bijh", k, k_all)
        rhs = beta[..., None] * (v - Gn.exp()[..., None] * torch.einsum("bhkv,bihk->bihv", S0, k))
        if old is not None:
            rhs = rhs - torch.einsum("bijh,bjhv->bihv", Acoef[:, :, :Nb], old["u"])
        L = torch.eye(n, device=x.device) + Acoef[:, :, Nb:].permute(0, 3, 1, 2)   # [B, H, n, n]
        u = torch.linalg.solve_triangular(L, rhs.permute(0, 2, 1, 3), upper=False,
                                          unitriangular=True).permute(0, 2, 1, 3)
        u_all = u if old is None else torch.cat([old["u"], u], 1)
        dec_i = torch.exp(D.masked_fill(~anc_n[..., None], float("-inf")))
        o = (Gn.exp()[..., None] * torch.einsum("bhkv,bihk->bihv", S0, q)
             + torch.einsum("bijh,bjhv->bihv", dec_i * torch.einsum("bihd,bjhd->bijh", q, k_all),
                            u_all))
        buf.gdn[i] = {"x": allx, "k": k_all, "u": u_all, "g": g_all}
        o = mod.norm(o.to(x.dtype).reshape(-1, mod.head_v_dim), z.reshape(-1, mod.head_v_dim))
        return mod.out_proj(o.reshape(B, n, -1))

    def _attn_tree(self, i, mod, x, cache, buf, anc, cos, sin):
        """Attention for n new nodes: committed KV + ancestors-or-self (tree mask)."""
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
        B, n, _ = x.shape
        hd = mod.head_dim
        q, gate = torch.chunk(mod.q_proj(x).view(B, n, -1, hd * 2), 2, dim=-1)
        gate = gate.reshape(B, n, -1)
        q = mod.q_norm(q).transpose(1, 2)                                # [B, Hq, n, d]
        k = mod.k_norm(mod.k_proj(x).view(B, n, -1, hd)).transpose(1, 2)
        v = mod.v_proj(x).view(B, n, -1, hd).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        old = buf.att.get(i)
        nk = k if old is None else torch.cat([old[0], k], 2)            # [B, Hkv, N, d]
        nv = v if old is None else torch.cat([old[1], v], 2)
        buf.att[i] = (nk, nv)
        Hq, Hkv = q.shape[1], k.shape[1]
        G = Hq // Hkv
        N = nk.shape[2]
        qq = q.float().view(B, Hkv, G, n, hd) * mod.scaling
        s_n = torch.einsum("bhgtd,bhsd->bhgts", qq, nk.float())
        s_n = s_n.masked_fill(~anc[:, None, None, buf.N:, :], float("-inf"))
        L = int(cache.lens.max().item())
        if L > 0:
            ck, cv = cache.k[i][:, :, :L].float(), cache.v[i][:, :, :L].float()
            s_c = torch.einsum("bhgtd,bhld->bhgtl", qq, ck)
            cm = torch.arange(L, device=x.device)[None, :] < cache.lens[:, None]
            s_c = s_c.masked_fill(~cm[:, None, None, None, :], float("-inf"))
            p = torch.softmax(torch.cat([s_c, s_n], -1), -1)
            o = torch.einsum("bhgtl,bhld->bhgtd", p[..., :L], cv) + \
                torch.einsum("bhgts,bhsd->bhgtd", p[..., L:], nv.float())
        else:
            o = torch.einsum("bhgts,bhsd->bhgtd", torch.softmax(s_n, -1), nv.float())
        o = o.reshape(B, Hq, n, hd).transpose(1, 2).reshape(B, n, Hq * hd).to(x.dtype)
        return mod.o_proj(o * torch.sigmoid(gate))

    @torch.no_grad()
    def tree_step(self, cache, buf, tokens, parent, valid=None):
        """Add n nodes per row (tokens, parent [B, n]; parent indexes an earlier node
        of `buf` or of this call, -1 = the node continues the committed sequence).
        Each node sees the committed state and its ancestors only. Returns logits
        [B, n, V] (node i's next-token distribution). valid=False marks padding nodes
        (no-ops; they must not be anyone's parent)."""
        B, n = tokens.shape
        if valid is None:
            valid = torch.ones(B, n, dtype=torch.bool, device=tokens.device)
        anc, pos, up = self._tree_meta(cache, buf, parent)
        h = self.model.embed_tokens(tokens)
        cos, sin = self.model.rotary_emb(h, pos[:, buf.N:])
        for i, layer in enumerate(self.layers):
            x = layer.input_layernorm(h)
            if self.types[i] == "linear_attention":
                o = self._gdn_tree(i, layer.linear_attn, x, cache, buf, anc, up, valid)
            else:
                o = self._attn_tree(i, layer.self_attn, x, cache, buf, anc, cos, sin)
            h = h + o
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        buf.anc, buf.pos, buf.up, buf.N = anc, pos, up, anc.shape[1]
        return self.logits(self.model.norm(h))

    @torch.no_grad()
    def commit_tree(self, cache, buf, last):
        """Commit, per row, the root-to-`last` path of `buf` (last [B], -1 = nothing):
        SpecLA factor gather, no recomputation. In place on `cache`."""
        B = last.numel()
        dev = last.device
        ar = torch.arange(B, device=dev)
        has = last >= 0
        lc = last.clamp(min=0)
        onp = buf.anc[ar, lc] & has[:, None]                            # [B, N]
        K = self.K
        for i in self.gdn_ids:
            f = buf.gdn[i]
            G = torch.einsum("bij,bjh->bih", buf.anc.float(), f["g"])  # [B, N, H]
            Ga = G[ar, lc]                                              # [B, H]
            dec = torch.exp((Ga[:, None, :] - G).masked_fill(~onp[..., None], float("-inf")))
            S = Ga.exp()[..., None, None] * cache.rec[i].float() + \
                torch.einsum("bjh,bjhk,bjhv->bhkv", dec, f["k"], f["u"])
            cache.rec[i] = torch.where(has[:, None, None, None], S, cache.rec[i].float())
            Z = torch.cat([cache.conv[i].transpose(1, 2).to(f["x"].dtype), f["x"]], 1)
            src = buf.up[ar, lc].flip(-1)[:, 1:]                       # distances K-2 .. 0
            new = Z.gather(1, src[..., None].expand(-1, -1, Z.shape[-1])).transpose(1, 2)
            cache.conv[i] = torch.where(has[:, None, None], new.to(cache.conv[i].dtype),
                                        cache.conv[i])
        if self.att_ids:
            b_idx, j_idx = onp.nonzero(as_tuple=True)
            p_idx = buf.pos[b_idx, j_idx]
            if p_idx.numel() and int(p_idx.max().item()) >= cache.k[self.att_ids[0]].shape[2]:
                raise RuntimeError("HybridCache capacity exceeded")
            for i in self.att_ids:
                nk, nv = buf.att[i]
                cache.k[i][b_idx, :, p_idx] = nk[b_idx, :, j_idx]
                cache.v[i][b_idx, :, p_idx] = nv[b_idx, :, j_idx]
        cache.lens = torch.where(has, buf.pos[ar, lc] + 1, cache.lens)

    @torch.no_grad()
    def full_logits(self, ids):
        """Reference: logits [1, T, V] of one plain forward from an empty state."""
        cache = self.new_cache(1, ids.shape[1] + 1)
        h, _, _ = self.run(cache, ids.view(1, 1, -1))
        return self.logits(h[:, 0])


def cache_cap(prompt_lens, max_new, gamma):
    return int(max(prompt_lens)) + int(max_new) + int(gamma) + 4
