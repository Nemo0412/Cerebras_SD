#!/usr/bin/env python3
"""Plot Target vs EAGLE SD vs RSD distributions from cached (p,q) pairs.

Original experiment: GPT-OSS-20B target + EAGLE3 draft.
  - EAGLE: soft propose + qx=1 + residual (zero rejected)
  - RSD:   soft propose + min(1,p/q) + norm(max(0,p-q))

Usage:
  python sdpo/diagnose/plot_eagle_rsd_vs_target.py \
    --cache logs/gptoss_eagle/eagle_sd_vs_target/pq_pairs_cache.pt \
    --out logs/gptoss_eagle/eagle_sd_vs_target/eagle_rsd_vs_target_distributions
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch

def restrict(p, q, m):
    score = p + q
    top = torch.topk(score, k=min(m, score.numel())).indices
    p2 = p[top]; q2 = q[top]
    return p2 / p2.sum().clamp_min(1e-12), q2 / q2.sum().clamp_min(1e-12), top

def mc_eagle(p, q, n, gen):
    emp = torch.zeros_like(p)
    for _ in range(n):
        x = int(torch.multinomial(q, 1, generator=gen))
        if torch.rand((), generator=gen) <= p[x]:
            emp[x] += 1
        else:
            p2 = p.clone(); p2[x] = 0
            emp[int(torch.multinomial(p2 / p2.sum().clamp_min(1e-12), 1, generator=gen))] += 1
    return emp / n

def mc_rsd(p, q, n, gen):
    emp = torch.zeros_like(p)
    for _ in range(n):
        x = int(torch.multinomial(q, 1, generator=gen))
        if torch.rand((), generator=gen) <= (p[x] / q[x].clamp_min(1e-12)).clamp(max=1):
            emp[x] += 1
        else:
            resid = (p - q).clamp_min(0)
            emp[int(torch.multinomial(resid / resid.sum().clamp_min(1e-12), 1, generator=gen))] += 1
    return emp / n

def mc_rsd_siblings(p, q, n, gen, k=4):
    emp = torch.zeros_like(p); V = p.numel()
    for _ in range(n):
        qs = q.clone(); props = []
        for _j in range(k):
            if qs.sum() <= 1e-12: break
            x = int(torch.multinomial(qs, 1, generator=gen)); props.append(x)
            qs[x] = 0; qs = qs / qs.sum().clamp_min(1e-12)
        u = p.clone(); alive = torch.ones(V); q_res = q.clone(); accepted = None
        for x in props:
            q_x = (q_res[x] / (q_res * alive).sum().clamp_min(1e-12))
            a = float((u[x] / q_x.clamp_min(1e-12)).clamp(max=1))
            if torch.rand((), generator=gen) <= a:
                accepted = x; break
            u = torch.clamp(u - q_res, min=0); u = u / u.sum().clamp_min(1e-12)
            alive[x] = 0
            q_res = q * alive; q_res = q_res / q_res.sum().clamp_min(1e-12)
        if accepted is None:
            accepted = int(torch.multinomial(u, 1, generator=gen))
        emp[accepted] += 1
    return emp / n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top-m", type=int, default=256)
    ap.add_argument("--mc", type=int, default=30000)
    ap.add_argument("--show", type=int, default=20)
    args = ap.parse_args()

    pairs = torch.load(args.cache, map_location="cpu")
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    payload = []
    fig, axes = plt.subplots(len(pairs), 1, figsize=(12, 3.4 * len(pairs)))
    if len(pairs) == 1: axes = [axes]
    for ax, row in zip(axes, pairs):
        p, q = row["p"], row["q"]
        pr, qr, idx = restrict(p, q, args.top_m)
        gen = torch.Generator().manual_seed(100 + row["sample"])
        emp_e = mc_eagle(pr, qr, args.mc, gen)
        gen = torch.Generator().manual_seed(200 + row["sample"])
        emp_r = mc_rsd(pr, qr, args.mc, gen)
        gen = torch.Generator().manual_seed(300 + row["sample"])
        emp_rs = mc_rsd_siblings(pr, qr, args.mc, gen, k=4)
        show = torch.topk(pr, k=min(args.show, pr.numel())).indices
        show = show[torch.argsort(pr[show], descending=True)]
        labels = [str(int(idx[i])) for i in show.tolist()]
        x = np.arange(len(show)); w = 0.28
        ax.bar(x - w, pr[show].numpy(), width=w, label="Target p", color="#4a4a4a")
        ax.bar(x, emp_e[show].numpy(), width=w, label="EAGLE SD", color="#c45c26")
        ax.bar(x + w, emp_r[show].numpy(), width=w, label="RSD", color="#2f6fad")
        tv_e = 0.5 * float((emp_e - pr).abs().sum())
        tv_r = 0.5 * float((emp_r - pr).abs().sum())
        tv_rs = 0.5 * float((emp_rs - pr).abs().sum())
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("probability")
        ax.set_title(f"sample {row['sample']} pos {row['pos']}  |  TV EAGLE={tv_e:.4f}  RSD={tv_r:.4f}  RSD-k4={tv_rs:.4f}  |  top-{len(show)}")
        ax.legend(frameon=False, loc="upper right", fontsize=8)
        payload.append({
            "sample": row["sample"], "pos": row["pos"],
            "tv_eagle": tv_e, "tv_rsd": tv_r, "tv_rsd_k4": tv_rs,
            "token_ids": [int(idx[i]) for i in show.tolist()],
            "p": pr[show].tolist(), "eagle": emp_e[show].tolist(),
            "rsd": emp_r[show].tolist(), "rsd_k4": emp_rs[show].tolist(),
        })
        print(f"s{row['sample']} TV eagle={tv_e:.4f} rsd={tv_r:.4f} rsd_k4={tv_rs:.4f}", flush=True)
    fig.suptitle("GPT-OSS-20B + EAGLE3 draft: Target vs EAGLE SD vs RSD\n"
                 "EAGLE: soft propose + qx=1 + residual · RSD: soft propose + min(1,p/q) + norm(max(0,p−q))", fontsize=11)
    fig.tight_layout()
    png = out.with_suffix(".png")
    fig.savefig(png, dpi=160, bbox_inches="tight"); plt.close()
    out.with_suffix(".json").write_text(json.dumps(payload, indent=2))
    print("wrote", png)

if __name__ == "__main__":
    main()
