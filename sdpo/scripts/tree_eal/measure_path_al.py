#!/usr/bin/env python
"""Measure per-path EAL and hard AL on a draft, before or after training.

Path order is draft-score topk: path 1 is the highest draft-probability path.
path EAL = sum of RSD accept mass on that path.
path AL = greedy consecutive accept length along that path.
Variance is the population variance across the kept paths of one tree.
"""
import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from data_pipeline import DataCollator, build_dataset
from small_lm_tree_v2_model import SmallLMTreeV2Model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--draft", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--gamma", type=int, default=3)
    p.add_argument("--top-k", default="2,2,1")
    p.add_argument("--path-topk", type=int, default=4)
    p.add_argument("--n-anchors", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=1.0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    top_k = [int(x) for x in args.top_k.split(",")]
    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    ds = build_dataset(tok, args.data, args.max_len, gamma=args.gamma)
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=DataCollator())

    model = SmallLMTreeV2Model(
        args.base, args.draft, top_k, dtype=torch.bfloat16, tree_budget=None)
    model.tree_draft_mode = "greedy"
    model.sample_rsd_objective = "rsd"
    model.srsd_tgt_cache = False
    model.to(device)
    model.eval()

    keys = None
    sums = {}
    n = 0
    with torch.no_grad():
        for batch in loader:
            _, _, metrics = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                loss_mask=batch["loss_mask"].to(device),
                anchor_kl_coef=0.1,
                eal_aux_coef=1.0,
                temperature=args.temperature,
                eal_mode="sample_rsd",
                path_topk=args.path_topk,
                n_anchors=args.n_anchors,
                path_eal_var_coef=0.0,
            )
            if keys is None:
                keys = [k for k in metrics if k.startswith("path")]
                sums = {k: 0.0 for k in keys}
                sums["tree_eal"] = 0.0
            for k in keys:
                sums[k] += float(metrics[k])
            sums["tree_eal"] += float(metrics["eal_mean"])
            n += 1

    report = {"tag": args.tag, "draft": args.draft, "n": n, "seed": args.seed}
    for k, v in sums.items():
        report[k] = v / max(n, 1)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
