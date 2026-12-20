"""Gated DeltaNet LM in plain PyTorch with explicit recurrent state.

Loads fla ``GatedDeltaNetForCausalLM`` checkpoints such as
m-a-p/1.3B-100B-GatedDeltaNet-pure. Parameter names match fla's. The
per-layer state is a dict holding
  h:    [B, H, K, V] fp32 recurrent state
  conv: (q, k, v) inputs of the last conv_size - 1 steps, each [B, conv_size - 1, D]
so callers can snapshot it, gather rows for tree branches, or advance it
over accepted tokens.

The delta rule runs on fla's Triton kernels on CUDA and on a naive
recurrence elsewhere (CPU tests). Set GDN_BACKEND=naive to force the
reference path on GPU. The math follows fla's GatedDeltaNet layer:
  g    = -exp(A_log) * softplus(a_proj(x) + dt_bias)    (log decay)
  beta = sigmoid(b_proj(x))     (x2 with allow_neg_eigval)
  q, k = l2norm(silu(conv(q_proj(x)))), ...;  v = silu(conv(v_proj(x)))
  S_t  = exp(g_t) S_{t-1} + beta_t k_t (v_t - exp(g_t) S_{t-1}^T k_t)^T
  o_t  = scale * S_t^T q_t, then RMSNorm(o) * silu(g_proj(x)) and o_proj.
fla's layer also defines ``D``, which its forward never uses. It is kept here
only so that checkpoints load strictly.
"""

import glob
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

_FLA = None


def _fla_ops():
    global _FLA
    if _FLA is None:
        try:
            from fla.ops.gated_delta_rule import (chunk_gated_delta_rule,
                                                  fused_recurrent_gated_delta_rule)
            _FLA = (chunk_gated_delta_rule, fused_recurrent_gated_delta_rule)
        except Exception:  # noqa: BLE001 - fla missing or no Triton
            _FLA = False
    return _FLA or None


def _backend(x):
    want = os.environ.get("GDN_BACKEND", "auto")
    if want == "naive" or not x.is_cuda:
        return "naive"
    if _fla_ops() is None:
        if want == "fla":
            raise RuntimeError("GDN_BACKEND=fla but fla.ops is not importable")
        return "naive"
    return "fla"


def l2norm(x, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).sum(-1, keepdim=True) + eps)).to(x.dtype)


def naive_delta_rule(q, k, v, g, beta, h0=None, scale=None):
    """q, k [B,T,H,K]; v [B,T,H,V]; g, beta [B,T,H]; h0 [B,H,K,V].
    Returns o [B,T,H,V] (dtype of v) and the final state [B,H,K,V] fp32."""
    B, T, H, K = k.shape
    Vd = v.shape[-1]
    scale = K ** -0.5 if scale is None else scale
    qf, kf, vf = (t.float().transpose(1, 2) for t in (q, k, v))     # [B,H,T,*]
    gf, bf = g.float().transpose(1, 2), beta.float().transpose(1, 2)  # [B,H,T]
    h = (torch.zeros(B, H, K, Vd, device=v.device, dtype=torch.float32)
         if h0 is None else h0.float())
    outs = []
    for t in range(T):
        h = h * gf[:, :, t].exp()[..., None, None]
        kt = kf[:, :, t]
        vt = (vf[:, :, t] - (h * kt[..., None]).sum(-2)) * bf[:, :, t, None]
        h = h + kt[..., None] * vt[..., None, :]
        outs.append(torch.einsum("bhk,bhkv->bhv", qf[:, :, t] * scale, h))
    o = torch.stack(outs, 2).transpose(1, 2) if T else vf.new_zeros(B, 0, H, Vd)
    return o.to(v.dtype), h


def delta_rule(q, k, v, g, beta, h0=None, want_state=False):
    """Gated delta rule over T steps from state h0 (None = zeros)."""
    if _backend(q) == "naive":
        o, h = naive_delta_rule(q, k, v, g, beta, h0)
        return o, (h if want_state else None)
    chunk, fused = _fla_ops()
    T = q.shape[1]
    op = chunk if (torch.is_grad_enabled() or T > 64) else fused
    o, h = op(q=q, k=k, v=v, g=g.float(), beta=beta.to(q.dtype),
              initial_state=None if h0 is None else h0.float().contiguous(),
              output_final_state=want_state)
    return o, (h.float() if want_state else None)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class GatedRMSNorm(RMSNorm):
    """fla FusedRMSNormGated(activation='swish'): RMSNorm(x) * w * silu(gate)."""

    def forward(self, x, gate):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float() * F.silu(gate.float())).to(x.dtype)


class ShortConv(nn.Module):
    """Causal depthwise conv + SiLU (fla ShortConvolution). cache = the
    conv_size - 1 previous inputs, [B, conv_size - 1, D]."""

    def __init__(self, dim, size):
        super().__init__()
        self.size = size
        self.weight = nn.Parameter(torch.empty(dim, 1, size))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x, cache=None):
        B, T, D = x.shape
        prev = (x.new_zeros(B, self.size - 1, D) if cache is None else cache.to(x.dtype))
        xp = torch.cat([prev, x], dim=1)
        y = F.conv1d(xp.transpose(1, 2), self.weight.to(x.dtype), groups=D)
        return F.silu(y.transpose(1, 2)), xp[:, xp.size(1) - (self.size - 1):]


class GDNAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, head_dim, expand_v=1.0, conv_size=4,
                 norm_eps=1e-6, allow_neg_eigval=False, in_size=None):
        super().__init__()
        in_size = in_size or hidden_size
        self.num_heads, self.head_k = num_heads, head_dim
        self.head_v = int(head_dim * expand_v)
        self.allow_neg_eigval = allow_neg_eigval
        kd, vd = num_heads * self.head_k, num_heads * self.head_v
        self.q_proj = nn.Linear(in_size, kd, bias=False)
        self.k_proj = nn.Linear(in_size, kd, bias=False)
        self.v_proj = nn.Linear(in_size, vd, bias=False)
        self.a_proj = nn.Linear(in_size, num_heads, bias=False)
        self.b_proj = nn.Linear(in_size, num_heads, bias=False)
        A = torch.empty(num_heads).uniform_(0, 16)
        self.A_log = nn.Parameter(torch.log(A))
        dt = torch.exp(torch.rand(num_heads) * (math.log(0.1) - math.log(0.001))
                       + math.log(0.001)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.D = nn.Parameter(torch.ones(num_heads))  # unused by fla's forward
        self.q_conv1d = ShortConv(kd, conv_size)
        self.k_conv1d = ShortConv(kd, conv_size)
        self.v_conv1d = ShortConv(vd, conv_size)
        self.g_proj = nn.Linear(in_size, vd, bias=False)
        self.o_norm = GatedRMSNorm(self.head_v, eps=norm_eps)
        self.o_proj = nn.Linear(vd, hidden_size, bias=False)

    def forward(self, x, state=None, want_state=False):
        B, T, _ = x.shape
        cq, ck, cv = state["conv"] if state is not None else (None, None, None)
        q, cq = self.q_conv1d(self.q_proj(x), cq)
        k, ck = self.k_conv1d(self.k_proj(x), ck)
        v, cv = self.v_conv1d(self.v_proj(x), cv)
        H = self.num_heads
        q = l2norm(q.view(B, T, H, self.head_k))
        k = l2norm(k.view(B, T, H, self.head_k))
        v = v.view(B, T, H, self.head_v)
        g = -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias.float())
        beta = self.b_proj(x).float().sigmoid()
        if self.allow_neg_eigval:
            beta = beta * 2
        o, h = delta_rule(q, k, v, g, beta, None if state is None else state["h"], want_state)
        o = self.o_norm(o, self.g_proj(x).view(B, T, H, self.head_v))
        out = self.o_proj(o.reshape(B, T, -1))
        return out, ({"h": h, "conv": (cq, ck, cv)} if want_state else None)


class GatedMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def mlp_size(cfg):
    if cfg.get("intermediate_size"):
        return int(cfg["intermediate_size"])
    n = int(cfg["hidden_size"] * cfg.get("hidden_ratio", 4) * 2 / 3)
    return 256 * ((n + 255) // 256)


class GDNBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        H, eps = cfg["hidden_size"], cfg.get("norm_eps", 1e-6)
        self.attn_norm = RMSNorm(H, eps)
        self.attn = GDNAttention(H, cfg["num_heads"], cfg["head_dim"], cfg.get("expand_v", 1),
                                 cfg.get("conv_size", 4), eps, cfg.get("allow_neg_eigval", False))
        self.mlp_norm = RMSNorm(H, eps)
        self.mlp = GatedMLP(H, mlp_size(cfg))

    def forward(self, x, state=None, want_state=False):
        a, st = self.attn(self.attn_norm(x), state, want_state)
        x = x + a
        return x + self.mlp(self.mlp_norm(x)), st


class _Body(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embeddings = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.layers = nn.ModuleList(GDNBlock(cfg) for _ in range(cfg["num_hidden_layers"]))
        self.norm = RMSNorm(cfg["hidden_size"], cfg.get("norm_eps", 1e-6))


class GdnLM(nn.Module):
    """forward() returns dict(hidden=[B,T,H] after the final norm,
    hidden_states=[emb, layer 1 out, ...] (HF convention) if asked,
    states=per-layer states if want_state)."""

    def __init__(self, cfg):
        super().__init__()
        if cfg.get("attn"):
            raise NotImplementedError("hybrid attention layers are not supported")
        if not cfg.get("use_short_conv", True) or not cfg.get("use_gate", True):
            raise NotImplementedError("only use_short_conv=True, use_gate=True")
        self.config = dict(cfg)
        self.model = _Body(cfg)
        self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)

    @property
    def dtype(self):
        return self.lm_head.weight.dtype

    def forward(self, input_ids=None, states=None, want_state=False,
                output_hidden_states=False, inputs_embeds=None):
        x = self.model.embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        hs = [x] if output_hidden_states else None
        new = [] if want_state else None
        for i, blk in enumerate(self.model.layers):
            x, st = blk(x, None if states is None else states[i], want_state)
            if want_state:
                new.append(st)
            if output_hidden_states:
                hs.append(x)
        return {"hidden": self.model.norm(x), "hidden_states": hs, "states": new}

    def logits(self, hidden):
        return self.lm_head(hidden).float()

    @classmethod
    def from_pretrained(cls, path, dtype=torch.bfloat16, device="cpu"):
        path = resolve_path(path)
        with open(os.path.join(path, "config.json")) as f:
            cfg = json.load(f)
        with torch.device("meta"):
            model = cls(cfg)
        sd = load_safetensors_dir(path)
        missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
        if missing or unexpected:
            raise RuntimeError(f"{path}: missing={missing} unexpected={unexpected}")
        model = model.to(device)
        model.fp32_gates = {k: v.detach().float().clone() for k, v in sd.items()
                            if k.endswith(("A_log", "dt_bias"))}
        return model.to(dtype)

    def restore_fp32_gates(self):
        """Put A_log/dt_bias back in fp32 after a blanket .to(bf16) (e.g. by
        DeepSpeed). Frozen-target use only."""
        gates = getattr(self, "fp32_gates", None) or {}
        named = dict(self.named_parameters())
        for k, v in gates.items():
            named[k].data = v.to(named[k].device)


def resolve_path(path):
    """Local dir, or an HF repo id resolved through the local HF cache."""
    if os.path.isdir(path):
        return path
    from huggingface_hub import snapshot_download
    return snapshot_download(path)


def load_safetensors_dir(path):
    from safetensors.torch import load_file
    sd = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        sd.update(load_file(f))
    if not sd:
        raise FileNotFoundError(f"no *.safetensors in {path}")
    return sd


# ---- state helpers: a state is a list (one per layer) of {"h", "conv"} ----

def state_index(states, idx):
    return [{"h": s["h"].index_select(0, idx),
             "conv": tuple(c.index_select(0, idx) for c in s["conv"])} for s in states]


def state_cat(parts):
    return [{"h": torch.cat([p[i]["h"] for p in parts], 0),
             "conv": tuple(torch.cat([p[i]["conv"][j] for p in parts], 0) for j in range(3))}
            for i in range(len(parts[0]))]
