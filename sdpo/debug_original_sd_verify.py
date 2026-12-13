#!/usr/bin/env python3
"""
debug_original_sd_verify.py
===========================
Overnight debug for ORIGINAL chain Speculative Decoding (Leviathan / Chen):

  WHY does the paper derive draft~q + target rejection-sampling (ratio),
  but at inference people often see draft-sample + target-GREEDY looking
  "better" than draft-sample + target-SAMPLE (ratio)?

This file is the single place for that investigation. It does three things:

  1) THEORY DUMP  (printed + written into the report)
  2) ONLINE PROTOCOLS on the same (target, draft, prompts, gamma, seed):
       A. sample + ratio_full   ← exact original SD (distribution = p)
       B. sample + ratio        ← legacy biased correction (common in codebases)
       C. sample + greedy       ← hybrid people run "because α looks high"
       D. argmax + greedy       ← pure greedy SD (not the paper's setting)
  3) COUPLED / ANALYTIC DIAGNOSTICS on shared prefixes:
       - per position: q(x*),  SpS β=Σ_x min(p,q),  1[draft==x*]
       - prove β ≥ q(x*) always; compare online α to these quantities
       - fraction of ratio-accepts that are NON-mode tokens
         (tokens greedy would have rejected)

Key claim to test overnight
---------------------------
"Better" is almost always an apples-to-oranges metric confusion:

  • Original SD maximises NOTHING about accept length. It enforces
    output ~ target distribution p. Accept prob of one drafted token x~q is
        α_ratio(x) = min(1, p(x)/q(x))
    so E_{x~q}[α_ratio] = Σ_x min(p(x), q(x)) =: β = 1 − TV(p,q).

  • sample+greedy accepts iff x == argmax(p) =: x*.
    E accept = q(x*).
    Always:  q(x*)  ≤  β  = Σ min(p,q).
    So on the SAME draft distribution, sample+ratio should have
    HIGHER or equal expected single-token accept rate than sample+greedy.

  • If online mean accept-length of sample+greedy > sample+ratio, the cause
    is NOT "greedy verify is a better rejection rule". It must be one of:
      (i)  different draft mode / temperature (argmax draft vs sample draft)
      (ii) trajectory drift (correction policy changes future prefixes)
      (iii) measuring quality / match-to-greedy, not α
      (iv) implementation mismatch (T used in softmax, top-k, etc.)

Usage
-----
  CUDA_VISIBLE_DEVICES=3 python sdpo/debug_original_sd_verify.py \\
    --base-model-path /mnt/ssd_ext/lls/cerebras_sd/models/qwen3-8b \\
    --draft-model-path /mnt/ssd_ext/lls/cerebras_sd/models/Qwen3-0.6B \\
    --bench-name mt_bench,gsm8k,humaneval --num-samples 40 \\
    --gamma 7 --max-new-tokens 256 --temperature 1.0 --seed 0 \\
    --tag vanilla_06b --output-dir /mnt/ssd_ext/lls/cerebras_sd/debug_original_sd
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from eval_small_lm_tree import (  # noqa: E402
    _al_stats,
    _seed_all,
    load_questions,
)
from tree_spec_decode import (  # noqa: E402
    VerifyState,
    _cache_reorder,
    prefill_minus_one,
)


THEORY = r"""
================================================================================
ORIGINAL SD — what the derivation actually says
================================================================================

Setup. Target p(·|prefix), draft q(·|prefix). Want samples from p, faster.

One-token speculative step (Leviathan et al. / Chen et al.):
  1. Sample x ~ q.
  2. Accept with probability min(1, p(x)/q(x)); else reject.
  3. On reject, resample from the residual
       p_res(x) ∝ max(0, p(x) − q(x)).
  Theorem: the emitted token is exactly distributed as p.
  Expected accept rate = Σ_x min(p(x), q(x)) =: β = 1 − TV(p, q).

Chain of γ drafts: accept a prefix until the first reject, then residual
correction; accepted length L satisfies E[L] related to the per-step β's
along the drafted path (not independent, but the same identity holds
marginally at each drafted position conditioned on reaching it).

GREEDY verify is a different algorithm:
  Accept while draft_token == argmax(p). Output ≈ greedy decode of p,
  NOT a sample from p. Single-token accept rate = q(x*), x*=argmax(p).

Inequality (always true):
  q(x*) = min(p(x*), q(x*)) + max(0, q(x*)−p(x*))
        ≤ min(p(x*), q(x*)) + Σ_{x≠x*} min(p(x), q(x*))
        = Σ_x min(p,q) = β
  with equality iff q puts no mass on non-mode tokens that p also likes,
  AND q(x*) ≤ p(x*). In practice β − q(x*) = mass of "useful non-mode
  tokens" that ratio can accept and greedy cannot.

So: if your goal is exact sampling from p, ratio is correct and should
accept at least as often as greedy on the same q. If greedy "looks better",
you are almost certainly changing the question (different draft, different
metric, or different trajectory).

Why practitioners like greedy verify anyway
-------------------------------------------
  • Many serving paths want greedy / low-T decode, not samples from p.
    Then argmax-match is the right verifier; ratio at T=1 solves the
    wrong problem.
  • Measuring α of argmax-draft+greedy vs sample-draft+ratio confuses
    "concentrated draft" with "better verify rule".
  • Greedy trajectories stay near the mode; sample+ratio trajectories
    wander into high-entropy regions where subsequent β drops — so
    multi-step mean α can look close even when per-step β ≥ q(x*).
================================================================================
"""


@dataclass
class WindowDiag:
    """Diagnostics for one speculative window (up to gamma drafted tokens)."""
    n_acc_greedy: int
    n_acc_ratio: int
    # analytic (position 0 of this window, under current prefix)
    q_at_mode: float
    sps_beta: float          # Σ min(p,q)
    tv: float                # 0.5 Σ |p-q| = 1-β
    draft0_is_mode: int
    # across accepted ratio positions: how many were non-mode?
    ratio_accept_nonmode: int
    ratio_accept_total: int


def _softmax_probs(logits_row: torch.Tensor, T: float) -> torch.Tensor:
    return torch.softmax(logits_row.float() / max(T, 1e-6), dim=-1)


@torch.inference_mode()
def coupled_window_diag(
    draft_logits_list: List[torch.Tensor],
    target_logits: torch.Tensor,
    draft_tokens: List[int],
    draft_p_list: List[float],
    temperature: float,
    rng: random.Random,
) -> WindowDiag:
    """Apply greedy AND ratio verify to the SAME drafted tokens.

    target_logits: [gamma+1, V]  (slot i verifies draft token i)
    draft_logits_list: length gamma, each [V]
    """
    T = max(temperature, 1e-6)
    gamma = len(draft_tokens)
    t_argmax = target_logits[:gamma].argmax(dim=-1).tolist()

    # greedy accept length
    n_g = 0
    for i in range(gamma):
        if draft_tokens[i] == t_argmax[i]:
            n_g += 1
        else:
            break

    # ratio accept length (independent RNG stream decision)
    n_r = 0
    ratio_nonmode = 0
    for i in range(gamma):
        p = _softmax_probs(target_logits[i], T)
        p_t = p[draft_tokens[i]].item()
        p_d = max(draft_p_list[i], 1e-20)
        if rng.random() <= min(1.0, p_t / p_d):
            n_r += 1
            if draft_tokens[i] != t_argmax[i]:
                ratio_nonmode += 1
        else:
            break

    # analytic at position 0
    p0 = _softmax_probs(target_logits[0], T)
    q0 = _softmax_probs(draft_logits_list[0], T)
    xstar = int(p0.argmax().item())
    q_at_mode = float(q0[xstar].item())
    sps = float(torch.minimum(p0, q0).sum().item())
    tv = float(0.5 * (p0 - q0).abs().sum().item())

    return WindowDiag(
        n_acc_greedy=n_g,
        n_acc_ratio=n_r,
        q_at_mode=q_at_mode,
        sps_beta=sps,
        tv=tv,
        draft0_is_mode=int(draft_tokens[0] == xstar),
        ratio_accept_nonmode=ratio_nonmode,
        ratio_accept_total=n_r,
    )


@torch.inference_mode()
def run_protocol(
    target_model,
    draft_model,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    gamma: int,
    temperature: float,
    draft_mode: str,
    verify_mode: str,
    seed: int,
    collect_coupled: bool = False,
) -> Dict:
    """Online chain SD for one protocol. Optionally also log coupled diags
    on each window's draft (greedy vs ratio on identical drafts) WITHOUT
    affecting the online accept/correction of this protocol.
    """
    assert verify_mode in ("greedy", "ratio", "ratio_full")
    assert draft_mode in ("argmax", "sample")
    device = input_ids.device
    tdtype = next(target_model.parameters()).dtype
    min_val = torch.finfo(tdtype).min
    _seed_all(seed)
    rng = random.Random(seed)

    cur_ids = input_ids.clone()
    prompt_len = input_ids.shape[1]
    total_tokens = 0
    total_rounds = 0
    total_accepted = 0
    accept_lengths: List[int] = []
    coupled: List[dict] = []

    d_state = prefill_minus_one(draft_model, input_ids)
    t_state = prefill_minus_one(target_model, input_ids)
    T = max(temperature, 1e-6)
    t0 = time.time()

    while total_tokens < max_new_tokens:
        draft_tokens_list = []
        draft_p_list = []
        draft_logits_list = []
        draft_probs_list = []
        cur_tok = d_state.pending_token
        d_cache = d_state.cache

        for step in range(gamma + 1):
            pos_d = torch.tensor(
                [[d_state.cache_len + step]], device=device, dtype=torch.long)
            out = draft_model(
                input_ids=cur_tok,
                position_ids=pos_d,
                past_key_values=d_cache,
                use_cache=True,
            )
            d_cache = out.past_key_values
            if step < gamma:
                logits = out.logits[:, -1, :].float()
                draft_logits_list.append(logits[0].detach())
                if draft_mode == "sample":
                    d_probs = torch.softmax(logits / T, dim=-1)
                    next_tok = torch.multinomial(d_probs[0], 1).view(1, 1)
                    p_draft_at = d_probs[0, next_tok[0, 0]].item()
                    draft_probs_list.append(d_probs[0].detach())
                else:
                    next_tok = logits.argmax(-1, keepdim=True)
                    d_probs = torch.softmax(logits / T, dim=-1)
                    p_draft_at = d_probs[0, next_tok[0, 0]].item()
                    draft_probs_list.append(d_probs[0].detach())
                draft_tokens_list.append(next_tok)
                draft_p_list.append(p_draft_at)
                cur_tok = next_tok

        draft_tokens = torch.cat(draft_tokens_list, dim=1)
        draft_cpu = draft_tokens[0].cpu().tolist()

        input_toks = torch.cat([t_state.pending_token, draft_tokens], dim=1)
        seq_len = gamma + 1
        t_cache_len = t_state.cache_len
        pos_t = torch.arange(
            t_cache_len, t_cache_len + seq_len, device=device).unsqueeze(0)
        mask_bool = torch.zeros(seq_len, t_cache_len + seq_len, dtype=torch.bool)
        mask_bool[:, :t_cache_len] = True
        mask_bool[:, t_cache_len:] = torch.tril(
            torch.ones(seq_len, seq_len, dtype=torch.bool))
        attn_mask = torch.where(
            mask_bool.to(device, non_blocking=True),
            torch.zeros((), dtype=tdtype, device=device),
            torch.full((), min_val, dtype=tdtype, device=device),
        ).unsqueeze(0).unsqueeze(0)
        t_out = target_model(
            input_ids=input_toks,
            attention_mask=attn_mask,
            position_ids=pos_t,
            past_key_values=t_state.cache,
            use_cache=True,
        )
        t_cache = t_out.past_key_values
        t_logits = t_out.logits[0].float()  # [gamma+1, V]

        if collect_coupled and draft_mode == "sample":
            diag = coupled_window_diag(
                draft_logits_list, t_logits, draft_cpu, draft_p_list,
                temperature, random.Random(rng.randint(0, 2**30)))
            coupled.append(asdict(diag))

        # --- online verify for THIS protocol ---
        n_accepted = 0
        if verify_mode == "greedy":
            t_argmax = t_logits.argmax(dim=-1)
            t_argmax_cpu = t_argmax.cpu().tolist()
            for i in range(gamma):
                if t_argmax_cpu[i] == draft_cpu[i]:
                    n_accepted += 1
                else:
                    break
            correction = t_argmax[n_accepted].view(1, 1)
        else:
            t_probs = torch.softmax(t_logits / T, dim=-1)
            for i in range(gamma):
                p_t = t_probs[i, draft_cpu[i]].item()
                p_d = max(draft_p_list[i], 1e-20)
                if rng.random() <= min(1.0, p_t / p_d):
                    n_accepted += 1
                else:
                    break
            if verify_mode == "ratio_full" and n_accepted < gamma:
                p_diff = torch.clamp(
                    t_probs[n_accepted] - draft_probs_list[n_accepted].to(
                        t_probs.device),
                    min=0.0)
                denom = p_diff.sum()
                if denom > 1e-20:
                    correction = torch.multinomial(
                        p_diff / denom, 1).view(1, 1)
                else:
                    correction = torch.multinomial(
                        t_probs[n_accepted], 1).view(1, 1)
            else:
                correction = torch.multinomial(
                    t_probs[n_accepted], 1).view(1, 1)

        new_tokens = torch.cat(
            [draft_tokens[:, :n_accepted], correction], dim=1)

        # Both caches share layout [prefix-1][pending][draft...]; truncate identically.
        keep_len = t_cache_len + 1 + n_accepted
        sel_idx = torch.arange(keep_len, device=device, dtype=torch.long)
        _cache_reorder(t_cache, sel_idx)
        _cache_reorder(d_cache, sel_idx)
        t_state = VerifyState(
            cache=t_cache, cache_len=keep_len, pending_token=correction)
        d_state = VerifyState(
            cache=d_cache, cache_len=keep_len, pending_token=correction)

        cur_ids = torch.cat([cur_ids, new_tokens], dim=1)
        total_tokens += new_tokens.shape[1]
        total_rounds += 1
        total_accepted += n_accepted
        accept_lengths.append(n_accepted)

        eos = getattr(target_model.config, "eos_token_id", None)
        if eos is not None:
            eos_list = eos if isinstance(eos, list) else [eos]
            if any(t in new_tokens[0].tolist() for t in eos_list):
                break

    elapsed = time.time() - t0
    out = {
        "mean_alpha": total_accepted / max(total_rounds, 1),
        "total_tokens": total_tokens,
        "total_rounds": total_rounds,
        "total_accepted": total_accepted,
        "tokens_per_sec": total_tokens / max(elapsed, 1e-6),
        "total_time": elapsed,
        "accept_lengths": accept_lengths,
        "al_stats": _al_stats(accept_lengths),
        "output_ids": cur_ids[0, prompt_len:].tolist(),
        "protocol": {
            "draft_mode": draft_mode,
            "verify_mode": verify_mode,
            "temperature": temperature,
            "gamma": gamma,
        },
    }
    if collect_coupled:
        out["coupled"] = coupled
    return out


def summarize_coupled(coupled_lists: List[List[dict]]) -> Dict:
    """Aggregate coupled window diagnostics across questions."""
    flat = [c for lst in coupled_lists for c in lst]
    if not flat:
        return {}
    def mean(key):
        return float(np.mean([x[key] for x in flat]))
    n = len(flat)
    # how often does ratio beat / tie / lose to greedy on SAME drafts?
    r_gt = sum(1 for x in flat if x["n_acc_ratio"] > x["n_acc_greedy"])
    r_eq = sum(1 for x in flat if x["n_acc_ratio"] == x["n_acc_greedy"])
    r_lt = sum(1 for x in flat if x["n_acc_ratio"] < x["n_acc_greedy"])
    nonmode_rate = (
        sum(x["ratio_accept_nonmode"] for x in flat)
        / max(sum(x["ratio_accept_total"] for x in flat), 1)
    )
    return {
        "n_windows": n,
        "mean_n_acc_greedy_coupled": mean("n_acc_greedy"),
        "mean_n_acc_ratio_coupled": mean("n_acc_ratio"),
        "mean_q_at_mode": mean("q_at_mode"),
        "mean_sps_beta": mean("sps_beta"),
        "mean_tv": mean("tv"),
        "mean_beta_minus_q_mode": mean("sps_beta") - mean("q_at_mode"),
        "frac_windows_ratio_gt_greedy": r_gt / n,
        "frac_windows_ratio_eq_greedy": r_eq / n,
        "frac_windows_ratio_lt_greedy": r_lt / n,
        "frac_ratio_accepts_that_are_nonmode": nonmode_rate,
        "frac_draft0_is_mode": mean("draft0_is_mode"),
    }


PROTOCOLS = [
    # name, draft_mode, verify_mode, collect_coupled
    ("sample_ratio_full", "sample", "ratio_full", True),   # original SD
    ("sample_ratio", "sample", "ratio", False),
    ("sample_greedy", "sample", "greedy", False),
    ("argmax_greedy", "argmax", "greedy", False),
]


def build_report(tag: str, results: Dict, theory: str) -> str:
    lines = []
    lines.append(f"# Original SD verify debug — {tag}")
    lines.append("")
    lines.append("## Theory")
    lines.append("```")
    lines.append(theory.strip())
    lines.append("```")
    lines.append("")
    lines.append("## Online mean accept length α (higher = longer draft keep)")
    lines.append("")
    benches = list(results["benches"].keys())
    # protocols that actually ran (preserve PROTOCOLS order)
    ran = []
    for p0 in PROTOCOLS:
        if any(p0[0] in results["benches"][b]["protocols"] for b in benches):
            ran.append(p0[0])
    proto_names = ran
    header = f"| protocol | " + " | ".join(benches) + " | avg |"
    lines.append(header)
    lines.append("|" + "---|" * (len(benches) + 2))
    for pname in proto_names:
        cells = []
        vals = []
        for b in benches:
            a = results["benches"][b]["protocols"].get(pname, {}).get("mean_alpha")
            if isinstance(a, (int, float)):
                cells.append(f"{a:.4f}")
                vals.append(a)
            else:
                cells.append("NA")
        avg = sum(vals) / len(vals) if vals else float("nan")
        lines.append(f"| `{pname}` | " + " | ".join(cells) + f" | {avg:.4f} |")
    lines.append("")
    lines.append("## Coupled / analytic (from `sample_ratio_full` windows)")
    lines.append("")
    lines.append(
        "On the **same** drafted tokens, we also score greedy vs ratio. "
        "Analytic: `sps_beta = Σ min(p,q)` and `q_at_mode = q(argmax p)`. "
        "Theory requires `sps_beta ≥ q_at_mode`."
    )
    lines.append("")
    for b in benches:
        c = results["benches"][b].get("coupled_summary") or {}
        if not c:
            continue
        lines.append(f"### {b}")
        lines.append(f"- windows: {c.get('n_windows')}")
        lines.append(
            f"- coupled mean n_acc: greedy={c.get('mean_n_acc_greedy_coupled'):.4f}, "
            f"ratio={c.get('mean_n_acc_ratio_coupled'):.4f}"
        )
        lines.append(
            f"- analytic: q(x*)={c.get('mean_q_at_mode'):.4f}, "
            f"β=Σmin(p,q)={c.get('mean_sps_beta'):.4f}, "
            f"β−q(x*)={c.get('mean_beta_minus_q_mode'):.4f}, "
            f"TV={c.get('mean_tv'):.4f}"
        )
        lines.append(
            f"- window vote ratio vs greedy: "
            f"gt={c.get('frac_windows_ratio_gt_greedy'):.3f}, "
            f"eq={c.get('frac_windows_ratio_eq_greedy'):.3f}, "
            f"lt={c.get('frac_windows_ratio_lt_greedy'):.3f}"
        )
        lines.append(
            f"- fraction of ratio-accepted tokens that are NON-mode "
            f"(greedy would reject): "
            f"{c.get('frac_ratio_accepts_that_are_nonmode'):.3f}"
        )
        lines.append("")
    lines.append("## Verdict template (fill from numbers)")
    lines.append("")
    lines.append(
        "1. If `sample_ratio_full` α ≥ `sample_greedy` α online, and coupled "
        "β ≥ q(x*), the paper is consistent: ratio is not worse; greedy "
        "'wins' only when people compare against `argmax_greedy` or judge "
        "quality under a greedy target."
    )
    lines.append(
        "2. If online `sample_greedy` α > `sample_ratio_full` α but coupled "
        "still has ratio ≥ greedy, blame **trajectory drift** "
        "(different corrections → different prefixes)."
    )
    lines.append(
        "3. If coupled ratio < greedy, that is a bug (RNG / T / p_draft) — "
        "inspect implementation."
    )
    lines.append(
        "4. `argmax_greedy` beating `sample_*` does **not** contradict the "
        "paper: different draft distribution (delta vs soft q)."
    )
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model-path", required=True)
    ap.add_argument("--draft-model-path", required=True)
    ap.add_argument("--bench-name", default="mt_bench,gsm8k,humaneval")
    ap.add_argument("--num-samples", type=int, default=40)
    ap.add_argument("--gamma", type=int, default=7)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="Softmax T for sample draft + ratio verify. "
                         "Greedy verify uses argmax (T-independent).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="original_sd_debug")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--protocols", default="all",
                    help="Comma list of protocol names, or 'all'.")
    ap.add_argument("--enable-thinking", action="store_true", default=True)
    ap.add_argument("--no-thinking", dest="enable_thinking", action="store_false")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    benches = [b.strip() for b in args.bench_name.split(",") if b.strip()]
    if args.protocols == "all":
        protocols = PROTOCOLS
    else:
        want = {x.strip() for x in args.protocols.split(",")}
        protocols = [p for p in PROTOCOLS if p[0] in want]

    print(THEORY)
    print(f"[DEBUG-SD] target={args.base_model_path}")
    print(f"[DEBUG-SD] draft ={args.draft_model_path}")
    print(f"[DEBUG-SD] protocols={[p[0] for p in protocols]}")

    target = AutoModelForCausalLM.from_pretrained(
        args.base_model_path, torch_dtype=torch.float16,
        attn_implementation="sdpa").cuda().eval()
    draft = AutoModelForCausalLM.from_pretrained(
        args.draft_model_path, torch_dtype=torch.float16,
        attn_implementation="sdpa").cuda().eval()
    tok = AutoTokenizer.from_pretrained(args.base_model_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    results = {
        "tag": args.tag,
        "base_model_path": args.base_model_path,
        "draft_model_path": args.draft_model_path,
        "temperature": args.temperature,
        "gamma": args.gamma,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "benches": {},
    }

    for bench in benches:
        questions = load_questions(bench)
        if args.num_samples is not None:
            questions = questions[: args.num_samples]
        if not questions:
            continue
        print(f"\n[DEBUG-SD] === {bench} n={len(questions)} ===")
        bench_out = {"protocols": {}, "coupled_summary": None}
        coupled_lists = []

        for pname, dmode, vmode, do_coupled in protocols:
            print(f"[DEBUG-SD] {bench} :: {pname}")
            alphas = []
            al_all = []
            coupled_this = []
            tps = []
            for qi, q in enumerate(tqdm(questions, desc=f"{bench}/{pname}")):
                turns = q["turns"] if "turns" in q else [q.get("prompt", "")]
                # mirror eval_small_lm_tree chat formatting for Qwen
                messages = [{"role": "user", "content": turns[0]}]
                text = tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=args.enable_thinking,
                )
                input_ids = tok(text, return_tensors="pt").input_ids.cuda()
                seed_i = args.seed * 1000 + qi
                out = run_protocol(
                    target, draft, input_ids,
                    max_new_tokens=args.max_new_tokens,
                    gamma=args.gamma,
                    temperature=args.temperature,
                    draft_mode=dmode,
                    verify_mode=vmode,
                    seed=seed_i,
                    collect_coupled=do_coupled,
                )
                alphas.append(out["mean_alpha"])
                al_all.extend(out["accept_lengths"])
                tps.append(out["tokens_per_sec"])
                if do_coupled:
                    coupled_this.append(out.get("coupled") or [])

            mean_alpha = float(np.mean(alphas)) if alphas else float("nan")
            bench_out["protocols"][pname] = {
                "mean_alpha": mean_alpha,
                "mean_tps": float(np.mean(tps)) if tps else float("nan"),
                "al_stats": _al_stats(al_all),
                "per_question_alpha": alphas,
            }
            print(f"  → α={mean_alpha:.4f}  tps={np.mean(tps):.1f}")
            if do_coupled:
                coupled_lists = coupled_this
                bench_out["coupled_summary"] = summarize_coupled(coupled_lists)
                cs = bench_out["coupled_summary"]
                print(
                    f"  → coupled: greedy_n={cs['mean_n_acc_greedy_coupled']:.3f} "
                    f"ratio_n={cs['mean_n_acc_ratio_coupled']:.3f} "
                    f"q(x*)={cs['mean_q_at_mode']:.3f} β={cs['mean_sps_beta']:.3f} "
                    f"Δ={cs['mean_beta_minus_q_mode']:.3f}"
                )

        results["benches"][bench] = bench_out

    out_json = os.path.join(args.output_dir, f"{args.tag}.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    report = build_report(args.tag, results, THEORY)
    out_md = os.path.join(args.output_dir, f"{args.tag}_REPORT.md")
    with open(out_md, "w") as f:
        f.write(report)
    # also dump theory standalone
    with open(os.path.join(args.output_dir, "THEORY.md"), "w") as f:
        f.write(THEORY)
    print(f"\n[DEBUG-SD] wrote {out_json}")
    print(f"[DEBUG-SD] wrote {out_md}")
    print(report)


if __name__ == "__main__":
    main()
