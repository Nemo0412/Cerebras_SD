#!/usr/bin/env python3
"""Path-topk trend: Target / EAGLE / path4 / path16 / path32 / keep-all.

Collects 5 high-entropy (p,q) pairs from target+draft, then Monte-Carlo under
train-style RSD (sample draft_k siblings → deterministic keep-k by q → residual
with FULL soft q). Shows that larger path_topk approaches keep-all.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


def restrict(p, q, m):
    top = torch.topk(p + q, k=min(m, p.numel())).indices
    p2, q2 = p[top], q[top]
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


def _sample_wor(q, k, gen):
    qs, props = q.clone(), []
    for _ in range(k):
        if float(qs.sum()) <= 1e-12:
            break
        x = int(torch.multinomial(qs, 1, generator=gen))
        props.append(x)
        qs[x] = 0
        qs = qs / qs.sum().clamp_min(1e-12)
    return props


def _rsd_walk(p, q, props, gen):
    V = p.numel()
    u = p.clone()
    alive = torch.ones(V, dtype=p.dtype)
    q_res = q.clone()
    for x in props:
        denom = (q_res * alive).sum().clamp_min(1e-12)
        a = float((u[x] / (q_res[x] / denom).clamp_min(1e-12)).clamp(max=1))
        if float(torch.rand((), generator=gen)) <= a:
            return x
        u = torch.clamp(u - q_res, min=0)
        u = u / u.sum().clamp_min(1e-12)
        alive[x] = 0
        q_res = (q * alive)
        q_res = q_res / q_res.sum().clamp_min(1e-12)
    return int(torch.multinomial(u, 1, generator=gen))


def mc_rsd_train(p, q, n, gen, draft_k, path_topk):
    emp = torch.zeros_like(p)
    for _ in range(n):
        props = _sample_wor(q, draft_k, gen)
        if path_topk and path_topk > 0 and len(props) > path_topk:
            props = sorted(props, key=lambda t: float(q[t]), reverse=True)[:path_topk]
        emp[_rsd_walk(p, q, props, gen)] += 1
    return emp / n


def tv(emp, p):
    return 0.5 * float((emp - p).abs().sum())


@torch.inference_mode()
def collect_pairs(target_path, draft_path, datapath, n_keep=5, max_samples=40,
                  max_len=256, device="cuda:0"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data_pipeline import build_dataset

    tok = AutoTokenizer.from_pretrained(target_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tgt = AutoModelForCausalLM.from_pretrained(
        target_path, torch_dtype=torch.float16, trust_remote_code=True,
        attn_implementation="sdpa").to(device).eval()
    drf = AutoModelForCausalLM.from_pretrained(
        draft_path, torch_dtype=torch.float16, trust_remote_code=True,
        attn_implementation="sdpa").to(device).eval()
    ds = build_dataset(tok, datapath, max_len, max_samples=max_samples, gamma=7)

    scored = []
    for i in range(min(max_samples, len(ds))):
        ex = ds[i]
        ids = torch.as_tensor(ex["input_ids"], dtype=torch.long).unsqueeze(0).to(device)
        mask = torch.as_tensor(ex["attention_mask"], dtype=torch.long).unsqueeze(0).to(device)
        loss = torch.as_tensor(ex["loss_mask"]).bool()
        out_t = tgt(input_ids=ids, attention_mask=mask).logits.float()[0]
        out_d = drf(input_ids=ids, attention_mask=mask).logits.float()[0]
        # next-token slots: logits[t] predicts token t+1; use loss positions
        valid = torch.nonzero(loss, as_tuple=False).squeeze(-1)
        valid = valid[(valid >= 1) & (valid < out_t.size(0))]
        if valid.numel() == 0:
            continue
        for pos in valid[torch.linspace(0, valid.numel() - 1,
                                        steps=min(6, valid.numel())).long()].tolist():
            # logits at pos-1 predict token at pos
            p = F.softmax(out_t[pos - 1], dim=-1).cpu()
            q = F.softmax(out_d[pos - 1], dim=-1).cpu()
            ent = float(-(p * p.clamp_min(1e-12).log()).sum())
            scored.append({
                "p": p, "q": q, "sample": i, "pos": int(pos),
                "entropy": ent, "maxp": float(p.max()),
            })
    # Prefer diverse, non-degenerate: sort by entropy, pick spread
    scored.sort(key=lambda r: r["entropy"], reverse=True)
    # take top entropy then subsample to cover high/mid
    if len(scored) < n_keep:
        raise SystemExit(f"only got {len(scored)} pairs")
    picks = []
    # high, high-mid, mid, mid-low from top half, plus one more high
    idxs = np.linspace(0, min(len(scored) - 1, max(20, n_keep * 4)),
                       num=n_keep).round().astype(int).tolist()
    seen = set()
    for j in idxs:
        while j in seen and j + 1 < len(scored):
            j += 1
        seen.add(j)
        picks.append(scored[j])
    for i, r in enumerate(picks):
        src = r["sample"]
        r["sample"] = i
        r["src_ex"] = src
        print(f"  pick{i}: src_ex={src} pos={r['pos']} "
              f"H={r['entropy']:.3f} maxp={r['maxp']:.3f}", flush=True)
    del tgt, drf
    torch.cuda.empty_cache()
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="",
                    help="Optional .pt list of pairs; if empty, collect fresh")
    ap.add_argument("--target", default="/mnt/ssd_ext/lls/cerebras_sd/models/qwen3-8b")
    ap.add_argument("--draft", default="/mnt/ssd_ext/lls/cerebras_sd/models/Qwen3-0.6B")
    ap.add_argument("--datapath",
                    default="/mnt/ssd_ext/lls/cerebras_sd/data/mixed_val_80.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-samples", type=int, default=5)
    ap.add_argument("--draft-k", type=int, default=64)
    ap.add_argument("--path-topk-list", default="4,16,32")
    ap.add_argument("--top-m", type=int, default=512)
    ap.add_argument("--mc", type=int, default=20000)
    ap.add_argument("--show", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    ks = [int(x) for x in args.path_topk_list.split(",") if x.strip()]
    assert max(ks) <= args.draft_k

    if args.cache:
        pairs = torch.load(args.cache, map_location="cpu")
        # if only 3 GPT-OSS pairs, still use them but warn
        if len(pairs) < args.n_samples:
            print(f"[warn] cache has {len(pairs)} < {args.n_samples}; collecting more",
                  flush=True)
            pairs = None
        else:
            pairs = pairs[: args.n_samples]
    else:
        pairs = None

    if pairs is None:
        print("[collect] target+draft (p,q)…", flush=True)
        pairs = collect_pairs(
            args.target, args.draft, args.datapath,
            n_keep=args.n_samples, device=args.device)
        cache_out = Path(args.out).with_name(Path(args.out).stem + "_pairs.pt")
        torch.save(pairs, cache_out)
        print("wrote", cache_out, flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    colors = {
        "target": "#4a4a4a", "eagle": "#c45c26", "path0": "#2f6fad",
        4: "#8e1b1b", 16: "#6b3fa0", 32: "#2a9d8f",
    }
    payload = []
    fig, axes = plt.subplots(len(pairs) + 1, 1, figsize=(14, 3.2 * (len(pairs) + 1)))
    tv_ax = axes[-1]

    for ax, row in zip(axes[:-1], pairs):
        p, q = row["p"], row["q"]
        pr, qr, idx = restrict(p, q, args.top_m)
        sid = int(row.get("sample", 0))
        pos = int(row.get("pos", -1))

        gen = torch.Generator().manual_seed(100 + sid)
        emp_e = mc_eagle(pr, qr, args.mc, gen)
        gen = torch.Generator().manual_seed(300 + sid)
        emp_all = mc_rsd_train(pr, qr, args.mc, gen, args.draft_k, path_topk=0)
        emps = {}
        for k in ks:
            gen = torch.Generator().manual_seed(400 + 31 * k + sid)
            emps[k] = mc_rsd_train(pr, qr, args.mc, gen, args.draft_k, path_topk=k)

        show = torch.topk(pr, k=min(args.show, pr.numel())).indices
        show = show[torch.argsort(pr[show], descending=True)]
        labels = [str(int(idx[i])) for i in show.tolist()]
        x = np.arange(len(show))
        series = (
            [("Target p", pr, colors["target"]),
             ("EAGLE", emp_e, colors["eagle"]),
             ("keep-all paths", emp_all, colors["path0"])]
            + [(f"path_topk={k}", emps[k], colors.get(k, f"C{i}"))
               for i, k in enumerate(ks)]
        )
        n_s, w = len(series), 0.8 / len(series)
        for si, (name, emp, col) in enumerate(series):
            ax.bar(x + (si - 0.5 * (n_s - 1)) * w, emp[show].numpy(),
                   width=w, label=name, color=col)

        tvs = {
            "tv_eagle": tv(emp_e, pr),
            "tv_keep_all": tv(emp_all, pr),
            **{f"tv_k{k}": tv(emps[k], pr) for k in ks},
        }
        bits = "  ".join(
            [f"EAGLE={tvs['tv_eagle']:.4f}", f"all={tvs['tv_keep_all']:.4f}"]
            + [f"k{k}={tvs[f'tv_k{k}']:.4f}" for k in ks]
        )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("probability")
        ax.set_title(f"sample {sid} pos {pos}  |  TV {bits}")
        ax.legend(frameon=False, loc="upper right", fontsize=7, ncol=2)

        payload.append({
            "sample": sid, "pos": pos,
            "entropy": float(row.get("entropy", -1)),
            "draft_k": args.draft_k, "path_topk_list": ks, **tvs,
            "token_ids": [int(idx[i]) for i in show.tolist()],
            "p": pr[show].tolist(),
            "eagle": emp_e[show].tolist(),
            "keep_all": emp_all[show].tolist(),
            **{f"path_topk_{k}": emps[k][show].tolist() for k in ks},
        })
        print(f"s{sid} {bits}", flush=True)

    for entry in payload:
        xs = ks + [args.draft_k]
        ys = [entry[f"tv_k{k}"] for k in ks] + [entry["tv_keep_all"]]
        tv_ax.plot(xs, ys, marker="o",
                   label=f"s{entry['sample']} pos{entry['pos']} H={entry['entropy']:.2f}")
    tv_ax.axhline(0, color="#888", lw=0.8)
    tv_ax.set_xlabel(f"path_topk  (rightmost = keep-all = draft_k={args.draft_k})")
    tv_ax.set_ylabel("TV to target p")
    tv_ax.set_title("Trend: larger path_topk → closer to keep-all (lower TV)")
    tv_ax.set_xticks(ks + [args.draft_k])
    tv_ax.set_xticklabels([str(k) for k in ks] + ["keep-all"])
    tv_ax.legend(frameon=False, fontsize=7)

    fig.suptitle(
        f"Target vs EAGLE vs path_topk∈{ks} vs keep-all\n"
        f"Draft expand sample {args.draft_k} siblings → deterministic keep-k by q; "
        f"residual uses full soft q (train-style)",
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
