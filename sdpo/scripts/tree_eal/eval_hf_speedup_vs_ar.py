#!/usr/bin/env python3
"""HF speculative decode speedup vs autoregressive (same prompts).

SGLang on this A6000 box is currently broken (sglang-kernel CUDA13 / torch ABI
mismatch). This measures what the user asked for with the HF loops:

  tree / chain speculative tok/s  ÷  vanilla AR tok/s
plus mean accept length α.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = os.environ.get(
    "CEREBRAS_SD_REPO",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")),
)
sys.path.insert(0, os.path.join(REPO, "sdpo"))
from eval_small_lm_tree import (  # noqa: E402
    baseline_chain_decode,
    load_questions,
    spec_decode_tree_smalllm,
)


def tokenize_prompt(tokenizer, q, device, enable_thinking=False):
    prompt = q.get("turns", [q.get("prompt", "")])[0] if "turns" in q else q.get("prompt", "")
    msgs = [{"role": "user", "content": prompt}]
    try:
        text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True,
        )
    return tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)


@torch.inference_mode()
def ar_decode(target, input_ids, max_new_tokens, eos_id):
    t0 = time.perf_counter()
    out = target.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=eos_id,
        pad_token_id=eos_id,
        use_cache=True,
    )
    n = int(out.shape[1] - input_ids.shape[1])
    elapsed = time.perf_counter() - t0
    return {
        "total_tokens": max(n, 0),
        "total_time": elapsed,
        "tokens_per_sec": max(n, 0) / max(elapsed, 1e-6),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model-path", required=True)
    ap.add_argument("--draft-model-path", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--bench-name", default="mt_bench,gsm8k,humaneval")
    ap.add_argument("--data-dir", default=os.path.join(REPO, "data"))
    ap.add_argument("--num-samples", type=int, default=40)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--gamma", type=int, default=7)
    ap.add_argument("--top-k", default="4,3,2,1,1,1,1")
    ap.add_argument("--path-topk", type=int, default=4)
    ap.add_argument("--budget", type=int, default=0)
    ap.add_argument("--modes", default="tree,chain,vanilla")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.base_model_path, trust_remote_code=True)
    eos_id = tok.eos_token_id
    dtype = torch.float16
    print(f"[HF-SPEEDUP] load target {args.base_model_path}", flush=True)
    target = AutoModelForCausalLM.from_pretrained(
        args.base_model_path, torch_dtype=dtype, trust_remote_code=True,
        attn_implementation="sdpa",
    ).to(args.device).eval()
    print(f"[HF-SPEEDUP] load draft {args.draft_model_path}", flush=True)
    draft = AutoModelForCausalLM.from_pretrained(
        args.draft_model_path, torch_dtype=dtype, trust_remote_code=True,
        attn_implementation="sdpa",
    ).to(args.device).eval()
    exit_layer = len(draft.model.layers)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    benches = [b.strip() for b in args.bench_name.split(",") if b.strip()]
    if isinstance(args.top_k, str) and "," in args.top_k:
        top_k = [int(k.strip()) for k in args.top_k.split(",") if k.strip()]
    else:
        top_k = int(args.top_k)

    summary = {"tag": args.tag, "draft": args.draft_model_path, "benches": {}, "overall": {}}
    overall = {m: {"tokens": 0, "time": 0.0, "accepted": 0, "rounds": 0} for m in modes}

    for bench in benches:
        qs = load_questions(bench, args.data_dir)[: args.num_samples]
        if not qs:
            print(f"[HF-SPEEDUP] skip empty bench {bench}", flush=True)
            continue
        print(f"\n[HF-SPEEDUP] {bench} n={len(qs)} modes={modes}", flush=True)
        bench_out = {}
        for mode in modes:
            tokens = time_s = accepted = rounds = 0
            for qi, q in enumerate(qs):
                input_ids = tokenize_prompt(tok, q, args.device, enable_thinking=False)
                if mode == "vanilla":
                    r = ar_decode(target, input_ids, args.max_new_tokens, eos_id)
                    tokens += r["total_tokens"]
                    time_s += r["total_time"]
                elif mode == "chain":
                    r = baseline_chain_decode(
                        target, draft, input_ids,
                        args.max_new_tokens, args.gamma,
                        temperature=0.0, draft_mode="argmax", verify_mode="greedy",
                    )
                    tokens += r["total_tokens"]
                    time_s += r["total_time"]
                    accepted += r["total_accepted"]
                    rounds += r["total_rounds"]
                elif mode == "tree":
                    r = spec_decode_tree_smalllm(
                        target, draft, input_ids, args.max_new_tokens,
                        exit_layer, args.gamma, top_k, args.budget,
                        eos_token_id=eos_id, temperature=0.0,
                        draft_mode="argmax", verify_mode="greedy",
                        path_topk=args.path_topk,
                    )
                    tokens += r["total_tokens"]
                    time_s += r["total_time"]
                    accepted += r["total_accepted"]
                    rounds += r["total_rounds"]
                else:
                    raise ValueError(mode)
            tps = tokens / max(time_s, 1e-6)
            alpha = 1.0 if mode == "vanilla" else accepted / max(rounds, 1)
            bench_out[mode] = {
                "tokens": tokens,
                "time": time_s,
                "tokens_per_sec": tps,
                "mean_accept_length": alpha,
            }
            overall[mode]["tokens"] += tokens
            overall[mode]["time"] += time_s
            overall[mode]["accepted"] += accepted
            overall[mode]["rounds"] += rounds
            print(
                f"  {mode:8s} tok/s={tps:.2f}  α={alpha:.3f}  tokens={tokens}",
                flush=True,
            )
        if "vanilla" in bench_out:
            v = bench_out["vanilla"]["tokens_per_sec"]
            for mode in modes:
                if mode == "vanilla":
                    bench_out[mode]["speedup_vs_ar"] = 1.0
                else:
                    bench_out[mode]["speedup_vs_ar"] = (
                        bench_out[mode]["tokens_per_sec"] / max(v, 1e-6)
                    )
        summary["benches"][bench] = bench_out

    ov = {}
    v_tps = None
    for mode in modes:
        tps = overall[mode]["tokens"] / max(overall[mode]["time"], 1e-6)
        alpha = (
            1.0 if mode == "vanilla"
            else overall[mode]["accepted"] / max(overall[mode]["rounds"], 1)
        )
        ov[mode] = {"tokens_per_sec": tps, "mean_accept_length": alpha}
        if mode == "vanilla":
            v_tps = tps
    if v_tps is not None:
        for mode in modes:
            ov[mode]["speedup_vs_ar"] = (
                1.0 if mode == "vanilla"
                else ov[mode]["tokens_per_sec"] / max(v_tps, 1e-6)
            )
    summary["overall"] = ov

    print("\n=== OVERALL vs AR ===", flush=True)
    for mode, s in ov.items():
        print(
            f"  {mode:8s} tok/s={s['tokens_per_sec']:.2f}  α={s['mean_accept_length']:.3f}  "
            f"speedup={s.get('speedup_vs_ar', float('nan')):.3f}x",
            flush=True,
        )

    out = os.path.join(args.output_dir, f"{args.tag}_speedup.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[HF-SPEEDUP] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
