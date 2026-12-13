#!/usr/bin/env python3
"""Overnight debug: why Tree EAL ⊀ Chain EAL ⊀ KL under greedy+RSD.

Checks:
  1) Train-time Tree really multinomial-samples a tree (code path assert).
  2) Chain al_tv is teacher-forced (no chain rollout).
  3) Same draft ckpt: accept length under sample+rsd vs greedy+rsd
     (train/eval draft-mode mismatch).
  4) Grad flows into draft for dense_tv / al_tv.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "sdpo"))


def _load_causal(path, dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=dtype, trust_remote_code=True)
    m.eval()
    return m


def check_code_paths():
    from small_lm_tree_v2_model import (
        sampled_tree_dense_tv_eal, sampled_tree_rsd_eal)
    import inspect
    import tree_spec_decode as tsd
    import small_lm_model as slm
    src_roll = inspect.getsource(
        __import__("small_lm_tree_v2_model").SmallLMTreeV2Model._rollout_batch)
    findings = []
    findings.append({
        "check": "tree_train_samples_tokens",
        "ok": "torch.multinomial" in src_roll and "sample_tree" in src_roll,
        "detail": "sample_rsd sets sample_tree=True and multinomial under no_grad",
    })
    # Chain al_tv: look for sliding window, no multinomial in aux
    al = inspect.getsource(slm.SmallLMDraftModel.forward)
    # crude: al_tv block has no multinomial
    idx = al.find("aux_loss == 'al_tv'")
    chunk = al[idx:idx + 1200] if idx >= 0 else ""
    findings.append({
        "check": "chain_al_tv_teacher_forced",
        "ok": "multinomial" not in chunk and "beta = torch.sum(torch.min" in chunk,
        "detail": "al_tv uses Σmin(p,q) on teacher-forced prefix windows; no chain sample",
    })
    # greedy build keeps dists after our fix
    build = inspect.getsource(tsd.build_draft_tree_incremental)
    findings.append({
        "check": "greedy_keep_dists_fixed",
        "ok": "if need_probs or keep_dists" in build,
        "detail": "argmax branch must store parent_dists for RSD eval",
    })
    # dense_loss hardcoded 0
    from small_lm_tree_v2_model import SmallLMTreeV2Model
    # search metrics dense_loss: 0.0 in file
    import small_lm_tree_v2_model as m
    findings.append({
        "check": "dense_loss_metric_hardcoded_zero",
        "ok": '"dense_loss": 0.0' in Path(m.__file__).read_text(),
        "detail": "logged dense_loss always 0; real objective is eal_loss=-dense_tv",
    })
    # tiny grad check dense_tv
    B, N, V = 1, 3, 8
    tokens = torch.tensor([[1, 2, 3]])
    parents = torch.tensor([[-1, 0, 0]])
    tgt = torch.randn(B, N, V, requires_grad=False)
    drf = torch.randn(B, N, V, requires_grad=True)
    e = sampled_tree_dense_tv_eal(tokens, tgt, drf, parents)
    (-e.mean()).backward()
    findings.append({
        "check": "dense_tv_grad_to_draft_logits",
        "ok": drf.grad is not None and float(drf.grad.abs().sum()) > 0,
        "detail": f"grad_abs_sum={float(drf.grad.abs().sum()) if drf.grad is not None else None}",
    })
    e2, _ = sampled_tree_rsd_eal(tokens, tgt, drf.detach().requires_grad_(True), parents)
    # rsd live grad through q[x]
    drf2 = torch.randn(B, N, V, requires_grad=True)
    e2, _ = sampled_tree_rsd_eal(tokens, tgt, drf2, parents)
    (-e2.mean()).backward()
    findings.append({
        "check": "rsd_eal_grad_to_draft_logits",
        "ok": drf2.grad is not None and float(drf2.grad.abs().sum()) > 0,
        "detail": f"grad_abs_sum={float(drf2.grad.abs().sum()) if drf2.grad is not None else None}",
    })
    return findings


@torch.no_grad()
def eval_accept(target, draft, tokenizer, prompts, gamma, top_k, budget,
                draft_mode, verify_mode, path_topk, temperature, max_new,
                device):
    from eval_small_lm_tree import spec_decode_tree_smalllm
    alphas = []
    for text in prompts:
        ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
        # trim long prompts
        if ids.size(1) > 512:
            ids = ids[:, -512:]
        r = spec_decode_tree_smalllm(
            target, draft, ids,
            max_new_tokens=max_new, gamma=gamma, top_k=top_k, budget=budget,
            temperature=temperature, draft_mode=draft_mode,
            verify_mode=verify_mode, path_topk=path_topk,
            exit_layer=len(draft.model.layers),
        )
        # r is (tokens, mean_alpha, ...) — match eval_small_lm_tree return
        if isinstance(r, dict):
            alphas.append(float(r.get("mean_alpha", r.get("accepted_length", 0))))
        elif isinstance(r, (tuple, list)):
            # (out_ids, mean_alpha, ...)
            alphas.append(float(r[1]))
        else:
            alphas.append(float(r))
    return sum(alphas) / max(len(alphas), 1), alphas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--base", default="/mnt/ssd_ext/lls/cerebras_sd/models/qwen3-8b")
    ap.add_argument("--num-prompts", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--out", default="/mnt/ssd_ext/lls/cerebras_sd/logs/user_fair_trio/MORNING_DEBUG.json")
    args = ap.parse_args()

    report = {"code_checks": check_code_paths(), "evals": {}}
    print(json.dumps(report["code_checks"], indent=2))

    ckpts = {
        "tree_eal_kl": "/mnt/ssd_ext/lls/cerebras_sd/checkpoints/user_fair_trio/tree_eal_kl/hf_epoch_2",
        "chain_eal_kl": "/mnt/ssd_ext/lls/cerebras_sd/checkpoints/user_fair_trio/chain_eal_kl/state_2_stripped",
        "pure_kl": "/mnt/ssd_ext/lls/cerebras_sd/checkpoints/user_fair_trio/pure_kl/state_2_stripped",
    }
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    # short prompts from gsm-style
    prompts = [
        "User: What is 12+35?\nAssistant:",
        "User: Name three colors.\nAssistant:",
        "User: Write a Python hello world.\nAssistant:",
        "User: Capital of France?\nAssistant:",
        "User: 2+2=?\nAssistant:",
        "User: List two mammals.\nAssistant:",
        "User: Translate 'cat' to Spanish.\nAssistant:",
        "User: What day comes after Monday?\nAssistant:",
    ][: args.num_prompts]

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[load] target {args.base} on {device}")
    target = _load_causal(args.base).to(device)

    gamma, top_k, budget = 7, [4, 3, 2, 1, 1, 1, 1], 128
    modes = [
        ("greedy_rsd", "argmax", "rsd", 4),
        ("sample_rsd", "sample", "rsd", 4),
    ]

    for name, path in ckpts.items():
        print(f"[load] draft {name} {path}")
        draft = _load_causal(path).to(device)
        report["evals"][name] = {}
        for tag, dmode, vmode, ptopk in modes:
            mean_a, xs = eval_accept(
                target, draft, tok, prompts, gamma, top_k, budget,
                dmode, vmode, ptopk, 1.0, args.max_new, device)
            report["evals"][name][tag] = {"mean_alpha": mean_a, "per_prompt": xs}
            print(f"  {name} {tag}: {mean_a:.4f}  {xs}")
        del draft
        torch.cuda.empty_cache()

    # ranking deltas
    report["analysis"] = {
        "hypothesis": (
            "Tree was trained with SAMPLE draft trees but evaluated with GREEDY. "
            "Chain al_tv never rolls out a chain (teacher-forced). "
            "Under tree+greedy+RSD, Chain≈KL is expected; Tree failing means "
            "sample-trained dense_tv does not transfer to greedy RSD."
        ),
    }
    if all(k in report["evals"] for k in ckpts):
        for name in ckpts:
            g = report["evals"][name].get("greedy_rsd", {}).get("mean_alpha")
            s = report["evals"][name].get("sample_rsd", {}).get("mean_alpha")
            if g is not None and s is not None:
                report["evals"][name]["sample_minus_greedy"] = s - g

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[wrote] {args.out}")


if __name__ == "__main__":
    main()
