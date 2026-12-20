"""GPU sanity check for the real Qwen3.5 draft/target (bf16, fla kernels):
  1  HybridLM full forward vs HF forward (argmax agreement, TV)
  2  incremental commits (fused-recurrent steps) vs one full forward (chunk)
  3  target greedy continuation: draft top-1 agreement and E[p_target(draft argmax)]
     teacher-forced on it (depth-1 accept rate at greedy / T=1)
"""

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from qwen35_pair import HybridLM, load_qwen35  # noqa: E402

PROMPTS = ["What is the capital of France? Answer in one sentence.",
           "Write a Python function that returns the n-th Fibonacci number.",
           "Natalia sold clips to 48 of her friends in April, and then she sold half as many "
           "clips in May. How many clips did Natalia sell altogether in April and May?"]


def tv(a, b):
    return 0.5 * (torch.softmax(a.float(), -1) - torch.softmax(b.float(), -1)).abs().sum(-1)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model-path", required=True)
    ap.add_argument("--draft-model-path", required=True)
    ap.add_argument("--gen-tokens", type=int, default=128)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.base_model_path)
    out = {}
    models = {"target": HybridLM(load_qwen35(args.base_model_path, torch.bfloat16, "cuda")),
              "draft": HybridLM(load_qwen35(args.draft_model_path, torch.bfloat16, "cuda"))}
    ids = [tok(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False),
               add_special_tokens=False).input_ids for p in PROMPTS]
    # target greedy continuations (incremental)
    tgt = models["target"]
    seqs = []
    for p in ids:
        c = tgt.new_cache(1, len(p) + args.gen_tokens + 8)
        z = tgt.commit(c, [p])
        s = list(p)
        for _ in range(args.gen_tokens):
            y = int(z[0].argmax())
            s.append(y)
            z = tgt.commit(c, [[y]])
        seqs.append(s)
        print(f"[gpu_check] greedy: {tok.decode(s[len(p):])[:300]!r}", flush=True)
    for name, lm in models.items():
        r = {"hf_agree": [], "hf_tv": [], "inc_agree": [], "inc_tv": []}
        for s in seqs:
            x = torch.tensor([s], device="cuda")
            full = lm.full_logits(x)[0]
            hf = lm.hf(x).logits[0]
            r["hf_agree"].append((full.argmax(-1) == hf.argmax(-1)).float().mean().item())
            r["hf_tv"].append(tv(full, hf).mean().item())
            c = lm.new_cache(1, len(s) + 4)
            n0 = len(s) // 3
            z = [lm.commit(c, [s[:n0]])]
            pos, step = n0, 1
            while pos < len(s):
                z.append(lm.commit(c, [s[pos:pos + step]]))
                pos += step
                step = step % 5 + 1
            ends = [n0 - 1]
            pos, step = n0, 1
            while pos < len(s):
                pos = min(pos + step, len(s))
                ends.append(pos - 1)
                step = step % 5 + 1
            inc = torch.stack([zz[0] for zz in z])
            ref = full[ends]
            r["inc_agree"].append((inc.argmax(-1) == ref.argmax(-1)).float().mean().item())
            r["inc_tv"].append(tv(inc, ref).mean().item())
            # SpecLA tree verify on the last 9 tokens: chain 0..8 plus a side branch of
            # 3 random tokens off node 2; real-chain nodes vs the full forward, then
            # commit_tree to node 5 and continue == full forward.
            n1 = len(s) - 9
            c = lm.new_cache(1, len(s) + 8)
            lm.commit(c, [s[:n1]])
            side = torch.randint(0, lm.cfg.vocab_size, (3,)).tolist()
            toks = torch.tensor([s[n1:] + side], device="cuda")
            par = torch.tensor([list(range(-1, 8)) + [2, 9, 10]], device="cuda")
            buf = lm.new_tree(1)
            tl = lm.tree_step(c, buf, toks, par)[0]
            r["tree_agree"] = r.get("tree_agree", []) + [
                (tl[:9].argmax(-1) == full[n1:].argmax(-1)).float().mean().item()]
            r["tree_tv"] = r.get("tree_tv", []) + [tv(tl[:9], full[n1:]).mean().item()]
            lm.commit_tree(c, buf, torch.tensor([5], device="cuda"))
            zc = lm.commit(c, [s[n1 + 6:]])
            r["commit_tree_tv"] = r.get("commit_tree_tv", []) + [tv(zc[0], full[-1]).item()]
        out[name] = {k: sum(v) / len(v) for k, v in r.items()}
        print(f"[gpu_check] {name}: {out[name]}", flush=True)
    # depth-1 quality of the zero-shot draft on target greedy text
    top1 = pa1 = n = 0.0
    for p, s in zip(ids, seqs):
        x = torch.tensor([s], device="cuda")
        zt = models["target"].full_logits(x)[0, len(p) - 1:-1].float()
        zd = models["draft"].full_logits(x)[0, len(p) - 1:-1].float()
        da = zd.argmax(-1)
        top1 += (da == zt.argmax(-1)).float().sum().item()
        pa1 += torch.softmax(zt, -1).gather(-1, da[:, None]).sum().item()
        n += da.numel()
    out["draft_on_target_greedy"] = {"top1": top1 / n, "p_target_at_draft_argmax_T1": pa1 / n,
                                     "n": int(n)}
    print(f"[gpu_check] draft depth-1 on target greedy text: {out['draft_on_target_greedy']}",
          flush=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
