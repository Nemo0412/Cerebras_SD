#!/usr/bin/env python3
"""Compare next-token distributions: Target vs EAGLE non-greedy SD (issue #329).

EAGLE's evaluate_posterior uses qx=1 (one-hot draft) + residual after zeroing
rejected tokens. Ideal Speculative Decoding uses soft q with
accept min(1,p/q) and residual norm(max(0,p-q)).

This script:
  1) Collects real (p, q) next-token pairs from GPT-OSS-20B + EAGLE3 draft
  2) Monte-Carlo samples under Target / EAGLE-rule / Ideal-SD
  3) Reports TV / accept rates and writes a JSON + PNG summary

Usage:
  CUDA_VISIBLE_DEVICES=1 python sdpo/diagnose/eagle_sd_vs_target_dist.py \
    --basepath .../gpt-oss-20b/... --draftpath .../EAGLE3-gpt-oss-20b \
    --datapath .../quick_val_16.jsonl --out .../eagle_sd_vs_target
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "sdpo"))
sys.path.insert(0, str(_ROOT))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--basepath", required=True)
    p.add_argument("--draftpath", required=True)
    p.add_argument("--datapath", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max_samples", type=int, default=16)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--n_positions", type=int, default=64,
                   help="Max (p,q) pairs to keep after filtering")
    p.add_argument("--mc_per_pair", type=int, default=2000)
    p.add_argument("--top_m", type=int, default=64,
                   help="Restrict MC support to top-M under mix(p,q) for speed")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def eagle_onehot_sample(p: torch.Tensor, x: int, gen: torch.Generator) -> int:
    """Exact single-candidate branch of EAGLE evaluate_posterior (qx=1)."""
    px = p[x].clamp(min=0)
    r = torch.rand((), generator=gen, device=p.device)
    if r <= px:
        return x
    p2 = p.clone()
    p2[x] = 0
    s = p2.sum()
    if s <= 0:
        return int(torch.argmax(p).item())
    p2 = p2 / s
    return int(torch.multinomial(p2, 1, generator=gen).item())


def ideal_sd_sample(p: torch.Tensor, q: torch.Tensor, gen: torch.Generator) -> int:
    x = int(torch.multinomial(q, 1, generator=gen).item())
    qx = q[x].clamp(min=1e-12)
    px = p[x].clamp(min=0)
    r = torch.rand((), generator=gen, device=p.device)
    if r <= (px / qx).clamp(max=1.0):
        return x
    resid = (p - q).clamp(min=0)
    s = resid.sum()
    if s <= 0:
        return int(torch.multinomial(p, 1, generator=gen).item())
    resid = resid / s
    return int(torch.multinomial(resid, 1, generator=gen).item())


def eagle_propose_from_q_sample(p, q, gen):
    x = int(torch.multinomial(q, 1, generator=gen).item())
    return eagle_onehot_sample(p, x, gen)


@torch.no_grad()
def tv_distance(emp: torch.Tensor, p: torch.Tensor) -> float:
    return 0.5 * float((emp - p).abs().sum().item())


@torch.no_grad()
def collect_pq_pairs(args):
    from transformers import AutoTokenizer
    from data_pipeline import build_dataset
    from traineagle3.configs import EConfig
    from rejection_model import RejectionModel

    device = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(args.basepath, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # Lightweight ds/training stubs — Model only needs them for config fields.
    ds_config = {
        "bf16": {"enabled": True},
        "train_micro_batch_size_per_gpu": 1,
        "gradient_accumulation_steps": 1,
        "optimizer": {"type": "AdamW", "params": {"lr": 0}},
        "scheduler": {"type": "WarmupLR", "params": {
            "warmup_min_lr": 0, "warmup_max_lr": 0, "warmup_num_steps": 0}},
        "zero_optimization": {"stage": 0},
    }
    train_cfg = type("C", (), {
        "num_epochs": 1, "gamma": 1, "max_len": args.max_len,
        "gradient_checkpointing": False,
    })()

    econfig = EConfig.from_pretrained(os.path.join(args.draftpath, "config.json"))
    model = RejectionModel(
        econfig, ds_config, train_cfg, path=args.basepath,
        load_emb=True, load_head=True)
    # Load draft weights + vocab maps
    from safetensors.torch import load_file
    sd = load_file(os.path.join(args.draftpath, "model.safetensors"))
    # buffers t2d/d2t
    if "t2d" in sd:
        t2d = sd["t2d"]
        if t2d.dtype != torch.bool:
            # AngelSlim often stores 0/1 int; training uses bool mask or index.
            if t2d.dtype in (torch.int32, torch.int64) and t2d.numel() == model.vocab_size:
                # could be bool-as-int OR token-index map — EAGLE3 gpt-oss uses 0/1
                if int(t2d.max()) <= 1:
                    model.t2d = t2d.bool()
                else:
                    model.t2d = t2d
            else:
                model.t2d = t2d
        else:
            model.t2d = t2d
    if "d2t" in sd:
        model.d2t = sd["d2t"].long()
    # load midlayer / heads
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[load] missing={len(missing)} unexpected={len(unexpected)}")

    # Attach target (same path as training)
    from transformers import AutoModelForCausalLM, AutoConfig
    print("[load] target…")
    tgt = AutoModelForCausalLM.from_pretrained(
        args.basepath, torch_dtype="auto", trust_remote_code=True,
        device_map={"": device})
    tgt.eval()
    for p_ in tgt.parameters():
        p_.requires_grad_(False)
    model.target_model = tgt
    model.to(device)
    model.eval()

    # build_dataset API changed after original run; current signature is
    # (tokenizer, datapath, max_len, max_samples, gamma) with family auto-detected.
    ds = build_dataset(tok, args.datapath, args.max_len, max_samples=200, gamma=7)
    n = min(args.max_samples, len(ds))

    pairs = []
    d2t = model.d2t.to(device).long()
    t2d = model.t2d.to(device)
    draft_v = model.lm_head.out_features

    for i in tqdm(range(n), desc="collect p,q"):
        ex = ds[i]
        input_ids = ex["input_ids"].unsqueeze(0).to(device)
        attention_mask = ex["attention_mask"].unsqueeze(0).to(device)
        loss_mask = ex["loss_mask"].unsqueeze(0).to(device)
        hidden, target_logits, loss_mask_3d, input_ids_shifted = model.dataprepare(
            input_ids, attention_mask, loss_mask)
        loss_2d = loss_mask_3d.squeeze(-1).bool()[0]
        hs = model.fc(hidden.to(model.fc.weight.dtype))
        # one draft step at teacher-forced positions
        B, L, _ = hs.shape
        attn = model._prepare_decoder_attention_mask(
            attention_mask, (B, L), hs, 0)
        pos = torch.arange(L, device=device).unsqueeze(0)
        embeds = model.embed_tokens(input_ids_shifted).to(hs.dtype)
        cache = [[], []]
        layer_out, _ = model.midlayer(
            input_emb=embeds, hidden_states=hs, cache_hidden=cache,
            attention_mask=attn, position_ids=pos, past_key_value=None,
            output_attentions=False, use_cache=True)
        draft_logits = model.lm_head(model.norm(layer_out[0])).float()[0]  # [L, Vd]
        tgt_logits = target_logits.float()[0]  # [L, V]

        valid_pos = torch.nonzero(loss_2d, as_tuple=False).squeeze(-1)
        if valid_pos.numel() == 0:
            continue
        # subsample positions
        take = valid_pos[torch.linspace(0, valid_pos.numel() - 1,
                                        steps=min(8, valid_pos.numel())).long()]
        for pos_i in take.tolist():
            p_full = F.softmax(tgt_logits[pos_i], dim=-1)
            q_d = F.softmax(draft_logits[pos_i], dim=-1)
            q_full = torch.zeros_like(p_full)
            idx = torch.arange(draft_v, device=device) + d2t[:draft_v]
            idx = idx.clamp(0, p_full.numel() - 1)
            q_full.scatter_(0, idx, q_d)
            # numerical normalize
            q_full = q_full / q_full.sum().clamp(min=1e-12)
            pairs.append({
                "p": p_full.detach().cpu(),
                "q": q_full.detach().cpu(),
                "sample_i": i,
                "pos": int(pos_i),
            })
            if len(pairs) >= args.n_positions:
                return pairs
    return pairs


def restrict_support(p, q, top_m):
    score = p + q
    top = torch.topk(score, k=min(top_m, score.numel())).indices
    p2 = p[top]
    q2 = q[top]
    p2 = p2 / p2.sum().clamp(min=1e-12)
    q2 = q2 / q2.sum().clamp(min=1e-12)
    return p2, q2, top


def run_mc(pairs, mc_per_pair, top_m, seed):
    rows = []
    gen = torch.Generator()
    gen.manual_seed(seed)
    tvs = {"target": [], "eagle": [], "ideal": []}
    accepts = {"eagle": [], "ideal": []}

    for pi, pair in enumerate(tqdm(pairs, desc="MC")):
        p, q, top = restrict_support(pair["p"], pair["q"], top_m)
        V = p.numel()
        emp = {k: torch.zeros(V) for k in ("target", "eagle", "ideal")}
        acc_e = acc_i = 0
        for _ in range(mc_per_pair):
            # Target
            y_t = int(torch.multinomial(p, 1, generator=gen).item())
            emp["target"][y_t] += 1
            # Eagle: propose from q, accept with p (qx=1)
            x = int(torch.multinomial(q, 1, generator=gen).item())
            # track accept
            r = torch.rand((), generator=gen)
            if r <= p[x]:
                y_e = x
                acc_e += 1
            else:
                p2 = p.clone(); p2[x] = 0
                y_e = int(torch.multinomial(p2 / p2.sum().clamp(min=1e-12), 1, generator=gen).item())
            emp["eagle"][y_e] += 1
            # Ideal SD
            x2 = int(torch.multinomial(q, 1, generator=gen).item())
            r2 = torch.rand((), generator=gen)
            if r2 <= (p[x2] / q[x2].clamp(min=1e-12)).clamp(max=1.0):
                y_i = x2
                acc_i += 1
            else:
                resid = (p - q).clamp(min=0)
                y_i = int(torch.multinomial(resid / resid.sum().clamp(min=1e-12), 1, generator=gen).item())
            emp["ideal"][y_i] += 1

        for k in emp:
            emp[k] = emp[k] / emp[k].sum()
            tvs[k].append(tv_distance(emp[k], p))
        accepts["eagle"].append(acc_e / mc_per_pair)
        accepts["ideal"].append(acc_i / mc_per_pair)
        # KL(q||p) for context
        kl_qp = float((q * (q.clamp(min=1e-12).log() - p.clamp(min=1e-12).log())).sum())
        rows.append({
            "pair": pi,
            "sample_i": pair["sample_i"],
            "pos": pair["pos"],
            "kl_qp": kl_qp,
            "tv_target_mc": tvs["target"][-1],
            "tv_eagle": tvs["eagle"][-1],
            "tv_ideal": tvs["ideal"][-1],
            "accept_eagle": accepts["eagle"][-1],
            "accept_ideal": accepts["ideal"][-1],
            "emp_eagle_top": emp["eagle"].tolist(),
            "p_top": p.tolist(),
            "q_top": q.tolist(),
        })

    summary = {
        "n_pairs": len(pairs),
        "mc_per_pair": mc_per_pair,
        "top_m": top_m,
        "tv_mean": {k: float(np.mean(v)) for k, v in tvs.items()},
        "tv_std": {k: float(np.std(v)) for k, v in tvs.items()},
        "accept_mean": {k: float(np.mean(v)) for k, v in accepts.items()},
        "note": (
            "EAGLE non-greedy uses qx=1. With residual zeroing this is "
            "theoretically lossless for the marginal (TV→0 as MC→∞), but "
            "accept rate is lower than ideal soft-q SD when q≈p."
        ),
    }
    return summary, rows, tvs, accepts


def plot_summary(out: Path, summary, rows, tvs, accepts):
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))

    # 1) mean TV bars
    ax = axes[0]
    keys = ["target", "eagle", "ideal"]
    labels = ["Target MC\n(noise floor)", "EAGLE SD\n(qx=1)", "Ideal SD\n(soft q)"]
    means = [summary["tv_mean"][k] for k in keys]
    stds = [summary["tv_std"][k] for k in keys]
    colors = ["#4a4a4a", "#c45c26", "#2f6fad"]
    ax.bar(labels, means, yerr=stds, color=colors, capsize=4, width=0.65)
    ax.set_ylabel("TV distance to true p")
    ax.set_title("Output dist vs Target p")
    ax.set_ylim(0, max(means) * 1.6 + 1e-4)

    # 2) accept rate
    ax = axes[1]
    ax.bar(["EAGLE qx=1", "Ideal soft-q"],
           [summary["accept_mean"]["eagle"], summary["accept_mean"]["ideal"]],
           color=["#c45c26", "#2f6fad"], width=0.55)
    ax.set_ylabel("Draft accept rate")
    ax.set_title("Efficiency (same proposals ~q)")
    ax.set_ylim(0, 1)

    # 3) scatter TV_eagle vs KL(q||p)
    ax = axes[2]
    kl = [r["kl_qp"] for r in rows]
    ax.scatter(kl, tvs["eagle"], s=28, c="#c45c26", label="EAGLE", alpha=0.85)
    ax.scatter(kl, tvs["ideal"], s=28, c="#2f6fad", label="Ideal", alpha=0.85)
    ax.scatter(kl, tvs["target"], s=18, c="#4a4a4a", label="Target MC", alpha=0.5)
    ax.set_xlabel("KL(q ‖ p) on top-M support")
    ax.set_ylabel("TV to p")
    ax.set_title("Per-context bias vs draft mismatch")
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle(
        "EAGLE non-greedy SD vs Target  (GPT-OSS-20B + EAGLE3, issue #329)",
        fontsize=11, y=1.02)
    fig.tight_layout()
    png = out / "eagle_sd_vs_target.png"
    fig.savefig(png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return str(png)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("[1/3] collecting real (p,q) from GPT-OSS + EAGLE3…")
    pairs = collect_pq_pairs(args)
    print(f"  got {len(pairs)} pairs")
    if not pairs:
        raise SystemExit("no (p,q) pairs collected")

    print("[2/3] Monte Carlo…")
    summary, rows, tvs, accepts = run_mc(
        pairs, args.mc_per_pair, args.top_m, args.seed)

    print("[3/3] plot…")
    png = plot_summary(out, summary, rows, tvs, accepts)

    # strip bulky emp arrays from saved rows
    slim = [{k: v for k, v in r.items() if k not in ("emp_eagle_top", "p_top", "q_top")}
            for r in rows]
    payload = {"summary": summary, "rows": slim, "png": png}
    (out / "eagle_sd_vs_target.json").write_text(json.dumps(payload, indent=2))

    print(json.dumps(summary, indent=2))
    print(f"wrote {png}")
    print(f"wrote {out / 'eagle_sd_vs_target.json'}")


if __name__ == "__main__":
    main()
