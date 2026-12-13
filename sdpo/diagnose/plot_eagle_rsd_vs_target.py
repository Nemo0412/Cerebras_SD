#!/usr/bin/env python3
"""Compare Target vs EAGLE vs train-style RSD (path_topk prune).

Matches Tree sample_rsd eval semantics on a single slot:
  1) Draft samples ``draft_k`` siblings without replacement from soft q
  2) If path_topk>0: keep the path_topk highest-q drafted tokens (deterministic)
     — one-slot analogue of leaf-product path_topk
  3) Residual sibling verify only on the kept set, but residual still uses the
     FULL draft q (off-union siblings do not get tested; same as verify_tree_step)

EAGLE: soft propose + qx=1 + zero-rejected residual (always lossless).

Usage:
  python sdpo/diagnose/plot_eagle_rsd_vs_target.py \\
    --cache /mnt/ssd_ext/lls/cerebras_sd/logs/gptoss_eagle/eagle_sd_vs_target/pq_pairs_cache.pt \\
    --out /mnt/ssd_ext/lls/cerebras_sd/logs/gptoss_eagle/eagle_sd_vs_target/eagle_rsd_path_topk
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def restrict(p, q, m):
    score = p + q
    top = torch.topk(score, k=min(m, score.numel())).indices
    p2 = p[top]
    q2 = q[top]
    return p2 / p2.sum().clamp_min(1e-12), q2 / q2.sum().clamp_min(1e-12), top


def mc_eagle(p, q, n, gen):
    emp = torch.zeros_like(p)
    for _ in range(n):
        x = int(torch.multinomial(q, 1, generator=gen))
        if torch.rand((), generator=gen) <= p[x]:
            emp[x] += 1
        else:
            p2 = p.clone()
            p2[x] = 0
            emp[int(torch.multinomial(p2 / p2.sum().clamp_min(1e-12), 1, generator=gen))] += 1
    return emp / n


def mc_rsd_single(p, q, n, gen):
    """Classic one-token Leviathan RSD (strictly lossless)."""
    emp = torch.zeros_like(p)
    for _ in range(n):
        x = int(torch.multinomial(q, 1, generator=gen))
        if torch.rand((), generator=gen) <= (p[x] / q[x].clamp_min(1e-12)).clamp(max=1):
            emp[x] += 1
        else:
            resid = (p - q).clamp_min(0)
            emp[int(torch.multinomial(resid / resid.sum().clamp_min(1e-12), 1, generator=gen))] += 1
    return emp / n


def _sample_without_replacement(q, k, gen):
    qs = q.clone()
    props = []
    for _ in range(k):
        if float(qs.sum()) <= 1e-12:
            break
        x = int(torch.multinomial(qs, 1, generator=gen))
        props.append(x)
        qs[x] = 0
        qs = qs / qs.sum().clamp_min(1e-12)
    return props


def _rsd_residual_walk(p, q, props, gen):
    """RSD sibling walk on ``props`` order; residual uses FULL q (training match)."""
    V = p.numel()
    u = p.clone()
    alive = torch.ones(V, dtype=p.dtype)
    q_res = q.clone()
    for x in props:
        denom = (q_res * alive).sum().clamp_min(1e-12)
        q_x = q_res[x] / denom
        a = float((u[x] / q_x.clamp_min(1e-12)).clamp(max=1))
        if float(torch.rand((), generator=gen)) <= a:
            return x
        u = torch.clamp(u - q_res, min=0)
        u = u / u.sum().clamp_min(1e-12)
        alive[x] = 0
        q_res = q * alive
        q_res = q_res / q_res.sum().clamp_min(1e-12)
    return int(torch.multinomial(u, 1, generator=gen))


def mc_rsd_train_style(p, q, n, gen, draft_k=16, path_topk=0):
    """Sample ``draft_k`` siblings, optionally keep deterministic top-``path_topk`` by q.

    path_topk=0 → keep every drafted sibling (near-lossless if draft_k is large).
    path_topk>0 → keep highest-q drafted tokens only (lossy, matches path prune).
    """
    emp = torch.zeros_like(p)
    for _ in range(n):
        props = _sample_without_replacement(q, draft_k, gen)
        if path_topk and path_topk > 0 and len(props) > path_topk:
            # Deterministic prune by draft probability product (one slot ⇒ just q).
            scored = sorted(props, key=lambda t: float(q[t]), reverse=True)
            props = scored[: int(path_topk)]
            # Verify order = descending q among kept (stable analogue of ranks).
        elif props:
            # path_topk=0: keep sample order (draft ranks).
            pass
        emp[_rsd_residual_walk(p, q, props, gen)] += 1
    return emp / n


def mc_rsd_det_topk(p, q, n, gen, k=4):
    """No sampling: deterministic top-k by q, then residual with full q (more lossy)."""
    props = torch.topk(q, k=min(k, q.numel())).indices.tolist()
    emp = torch.zeros_like(p)
    for _ in range(n):
        emp[_rsd_residual_walk(p, q, props, gen)] += 1
    return emp / n


def tv(emp, p):
    return 0.5 * float((emp - p).abs().sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top-m", type=int, default=256)
    ap.add_argument("--mc", type=int, default=30000)
    ap.add_argument("--show", type=int, default=20)
    ap.add_argument("--draft-k", type=int, default=16,
                    help="How many siblings to sample before path_topk prune")
    ap.add_argument("--path-topk", type=int, default=4,
                    help="Single-k mode when --path-topk-list is empty")
    ap.add_argument("--path-topk-list", type=str, default="",
                    help="Comma list e.g. 2,4,6,8 — sweep plot of deterministic keep-k")
    args = ap.parse_args()

    ks = []
    if args.path_topk_list.strip():
        ks = [int(x) for x in args.path_topk_list.split(",") if x.strip()]
        if max(ks) > args.draft_k:
            raise SystemExit(f"draft_k={args.draft_k} must be >= max path_topk {max(ks)}")

    pairs = torch.load(args.cache, map_location="cpu")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if ks:
        _run_sweep(pairs, out, args, ks)
    else:
        _run_single(pairs, out, args)


def _run_sweep(pairs, out, args, ks):
    """Target / EAGLE / path0 / path_topk∈ks distributions + TV-vs-k curve."""
    colors = {
        "target": "#4a4a4a",
        "eagle": "#c45c26",
        "path0": "#2f6fad",
        2: "#8e1b1b",
        4: "#6b3fa0",
        6: "#2a9d8f",
        8: "#e9c46a",
    }
    payload = []
    n_rows = len(pairs) + 1  # last row = TV vs k
    fig, axes = plt.subplots(n_rows, 1, figsize=(14, 3.4 * n_rows))
    tv_ax = axes[-1]

    for ax, row in zip(axes[:-1], pairs):
        p, q = row["p"], row["q"]
        pr, qr, idx = restrict(p, q, args.top_m)

        gen = torch.Generator().manual_seed(100 + row["sample"])
        emp_e = mc_eagle(pr, qr, args.mc, gen)
        gen = torch.Generator().manual_seed(200 + row["sample"])
        emp_r1 = mc_rsd_single(pr, qr, args.mc, gen)
        gen = torch.Generator().manual_seed(300 + row["sample"])
        emp_pt0 = mc_rsd_train_style(
            pr, qr, args.mc, gen, draft_k=args.draft_k, path_topk=0)

        emps_k = {}
        for ki, k in enumerate(ks):
            gen = torch.Generator().manual_seed(400 + 17 * k + row["sample"])
            emps_k[k] = mc_rsd_train_style(
                pr, qr, args.mc, gen, draft_k=args.draft_k, path_topk=k)

        show = torch.topk(pr, k=min(args.show, pr.numel())).indices
        show = show[torch.argsort(pr[show], descending=True)]
        labels = [str(int(idx[i])) for i in show.tolist()]
        x = np.arange(len(show))
        series = (
            [("Target p", pr, colors["target"])]
            + [("EAGLE", emp_e, colors["eagle"])]
            + [(f"path0 (keep-all)", emp_pt0, colors["path0"])]
            + [(f"path_topk={k}", emps_k[k], colors.get(k, f"C{i}"))
               for i, k in enumerate(ks)]
        )
        n_s = len(series)
        w = 0.8 / n_s
        for si, (name, emp, col) in enumerate(series):
            ax.bar(x + (si - 0.5 * (n_s - 1)) * w, emp[show].numpy(),
                   width=w, label=name, color=col)

        tvs = {
            "tv_eagle": tv(emp_e, pr),
            "tv_rsd_single": tv(emp_r1, pr),
            "tv_rsd_path0": tv(emp_pt0, pr),
            **{f"tv_path_topk_{k}": tv(emps_k[k], pr) for k in ks},
        }
        tv_bits = "  ".join(
            [f"EAGLE={tvs['tv_eagle']:.4f}", f"path0={tvs['tv_rsd_path0']:.4f}"]
            + [f"k{k}={tvs[f'tv_path_topk_{k}']:.4f}" for k in ks]
        )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("probability")
        ax.set_title(f"sample {row['sample']} pos {row['pos']}  |  TV {tv_bits}")
        ax.legend(frameon=False, loc="upper right", fontsize=7, ncol=2)

        entry = {
            "sample": row["sample"], "pos": row["pos"],
            "draft_k": args.draft_k, "path_topk_list": ks, **tvs,
            "token_ids": [int(idx[i]) for i in show.tolist()],
            "p": pr[show].tolist(),
            "eagle": emp_e[show].tolist(),
            "rsd_path0": emp_pt0[show].tolist(),
            "rsd_single": emp_r1[show].tolist(),
            **{f"rsd_path_topk_{k}": emps_k[k][show].tolist() for k in ks},
        }
        payload.append(entry)
        print(
            f"s{row['sample']} TV eagle={tvs['tv_eagle']:.4f} "
            f"rsd1={tvs['tv_rsd_single']:.4f} path0={tvs['tv_rsd_path0']:.4f} "
            + " ".join(f"k{k}={tvs[f'tv_path_topk_{k}']:.4f}" for k in ks),
            flush=True,
        )

    # TV vs k summary
    for row, entry in zip(pairs, payload):
        ys = [entry["tv_rsd_path0"]] + [entry[f"tv_path_topk_{k}"] for k in ks]
        xs = [0] + ks
        tv_ax.plot(xs, ys, marker="o", label=f"sample {row['sample']} pos {row['pos']}")
    tv_ax.axhline(0, color="#888", lw=0.8)
    tv_ax.set_xlabel("path_topk (0 = keep all drafted siblings)")
    tv_ax.set_ylabel("TV to target p")
    tv_ax.set_title("Larger path_topk → closer to lossless (lower TV)")
    tv_ax.legend(frameon=False, fontsize=8)
    tv_ax.set_xticks([0] + ks)

    fig.suptitle(
        "GPT-OSS-20B + EAGLE3: path_topk sweep (train-style RSD)\n"
        f"Draft sample {args.draft_k} → deterministic keep-k by q; "
        f"k∈{ks}; residual uses full soft q",
        fontsize=11,
    )
    fig.tight_layout()
    png = out.with_suffix(".png")
    fig.savefig(png, dpi=160, bbox_inches="tight")
    plt.close()
    out.with_suffix(".json").write_text(json.dumps(payload, indent=2))
    print("wrote", png)


def _run_single(pairs, out, args):
    payload = []
    fig, axes = plt.subplots(len(pairs), 1, figsize=(13, 3.6 * len(pairs)))
    if len(pairs) == 1:
        axes = [axes]

    for ax, row in zip(axes, pairs):
        p, q = row["p"], row["q"]
        pr, qr, idx = restrict(p, q, args.top_m)

        gen = torch.Generator().manual_seed(100 + row["sample"])
        emp_e = mc_eagle(pr, qr, args.mc, gen)

        gen = torch.Generator().manual_seed(200 + row["sample"])
        emp_r1 = mc_rsd_single(pr, qr, args.mc, gen)

        gen = torch.Generator().manual_seed(300 + row["sample"])
        emp_pt0 = mc_rsd_train_style(
            pr, qr, args.mc, gen, draft_k=args.draft_k, path_topk=0)

        gen = torch.Generator().manual_seed(400 + row["sample"])
        emp_ptk = mc_rsd_train_style(
            pr, qr, args.mc, gen, draft_k=args.draft_k, path_topk=args.path_topk)

        gen = torch.Generator().manual_seed(500 + row["sample"])
        emp_det = mc_rsd_det_topk(pr, qr, args.mc, gen, k=args.path_topk)

        show = torch.topk(pr, k=min(args.show, pr.numel())).indices
        show = show[torch.argsort(pr[show], descending=True)]
        labels = [str(int(idx[i])) for i in show.tolist()]
        x = np.arange(len(show))
        w = 0.2
        ax.bar(x - 1.5 * w, pr[show].numpy(), width=w, label="Target p", color="#4a4a4a")
        ax.bar(x - 0.5 * w, emp_e[show].numpy(), width=w, label="EAGLE", color="#c45c26")
        ax.bar(x + 0.5 * w, emp_pt0[show].numpy(), width=w,
               label=f"RSD sample{args.draft_k}+keep-all", color="#2f6fad")
        ax.bar(x + 1.5 * w, emp_ptk[show].numpy(), width=w,
               label=f"RSD sample{args.draft_k}+topk{args.path_topk}", color="#6b3fa0")

        tvs = {
            "tv_eagle": tv(emp_e, pr),
            "tv_rsd_single": tv(emp_r1, pr),
            "tv_rsd_path0": tv(emp_pt0, pr),
            "tv_rsd_path_topk": tv(emp_ptk, pr),
            "tv_rsd_det_topk": tv(emp_det, pr),
        }
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("probability")
        ax.set_title(
            f"sample {row['sample']} pos {row['pos']}  |  "
            f"TV EAGLE={tvs['tv_eagle']:.4f}  "
            f"RSD1={tvs['tv_rsd_single']:.4f}  "
            f"path0={tvs['tv_rsd_path0']:.4f}  "
            f"path{args.path_topk}={tvs['tv_rsd_path_topk']:.4f}  "
            f"det-top{args.path_topk}={tvs['tv_rsd_det_topk']:.4f}"
        )
        ax.legend(frameon=False, loc="upper right", fontsize=8)
        payload.append({
            "sample": row["sample"],
            "pos": row["pos"],
            "draft_k": args.draft_k,
            "path_topk": args.path_topk,
            **tvs,
            "token_ids": [int(idx[i]) for i in show.tolist()],
            "p": pr[show].tolist(),
            "eagle": emp_e[show].tolist(),
            "rsd_path0": emp_pt0[show].tolist(),
            "rsd_path_topk": emp_ptk[show].tolist(),
            "rsd_det_topk": emp_det[show].tolist(),
            "rsd_single": emp_r1[show].tolist(),
        })
        print(
            f"s{row['sample']} TV eagle={tvs['tv_eagle']:.4f} "
            f"rsd1={tvs['tv_rsd_single']:.4f} "
            f"path0={tvs['tv_rsd_path0']:.4f} "
            f"path{args.path_topk}={tvs['tv_rsd_path_topk']:.4f} "
            f"det{args.path_topk}={tvs['tv_rsd_det_topk']:.4f}",
            flush=True,
        )

    fig.suptitle(
        "GPT-OSS-20B + EAGLE3: Target vs EAGLE vs train-style RSD\n"
        f"Draft sample {args.draft_k} siblings → keep-all (path0) vs deterministic "
        f"top-{args.path_topk} by q; residual always uses full soft q",
        fontsize=11,
    )
    fig.tight_layout()
    png = out.with_suffix(".png")
    fig.savefig(png, dpi=160, bbox_inches="tight")
    plt.close()
    out.with_suffix(".json").write_text(json.dumps(payload, indent=2))
    print("wrote", png)


if __name__ == "__main__":
    main()
