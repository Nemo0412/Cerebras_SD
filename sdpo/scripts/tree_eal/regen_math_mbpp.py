#!/usr/bin/env python3
"""Regenerate MATH-500 and MBPP answers with the target model.

Uses the same Qwen3 chat template as tree eval (thinking on). Decoding is
greedy so the training replies are deterministic. Existing ids are skipped.
"""
from __future__ import annotations

import argparse
import json
import os

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def load_prompts(path):
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def done_ids(path):
    seen = set()
    if not os.path.isfile(path):
        return seen
    with open(path) as f:
        for line in f:
            seen.add(json.loads(line)["id"])
    return seen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-mem-util", type=float, default=0.90)
    args = p.parse_args()

    prompts = load_prompts(args.prompts)
    seen = done_ids(args.out)
    todo = [r for r in prompts if r["id"] not in seen]
    print(f"[regen] {args.prompts}: todo {len(todo)} / {len(prompts)}", flush=True)
    if not todo:
        return

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    chat = []
    for row in todo:
        msgs = [{"role": "user", "content": row["prompt"]}]
        try:
            text = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True,
                enable_thinking=True)
        except TypeError:
            text = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)
        chat.append(text)

    llm = LLM(
        model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util, seed=0,
        enable_prefix_caching=True, trust_remote_code=True)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, seed=0)
    outs = llm.generate(chat, sp)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    kept = 0
    with open(args.out, "a") as f:
        for row, out in zip(todo, outs):
            reply = out.outputs[0].text
            if not reply.strip():
                continue
            rec = {
                "id": row["id"],
                "conversations": [
                    {"from": "human", "value": row["prompt"]},
                    {"from": "gpt", "value": reply},
                ],
                "source": row.get("source", ""),
                "split": row.get("split", ""),
                "finish_reason": out.outputs[0].finish_reason,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
    print(f"[regen] wrote {kept} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
