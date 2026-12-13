#!/usr/bin/env bash
# Overnight original-SD verify debug.
# Compares sample+ratio_full vs sample+greedy vs argmax+greedy on:
#   1) vanilla Qwen3-0.6B draft  (true original SD)
#   2) aligned_chain_eal state_2  (trained draft, secondary)
set -euo pipefail

ROOT=/mnt/ssd_ext/lls/cerebras_sd
REPO=/home/lls/workspace/Cerebras_SD
PY=/mnt/ssd_ext/xth/conda_envs/longreason/bin/python
BASE=$ROOT/models/qwen3-8b
OUT=$ROOT/debug_original_sd
LOG=$OUT/logs
mkdir -p "$OUT" "$LOG"
cd "$REPO"

pick_gpu() {
  for g in 3 0 1 2; do
    free=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    if [ "${free:-0}" -ge 22000 ]; then echo "$g"; return 0; fi
  done
  return 1
}

wait_gpu() {
  # IMPORTANT: only the GPU integer goes to stdout (captured by $()).
  # All status lines go to the log via stderr.
  echo "[overnight] waiting free>=22GB $(date -Is)" | tee -a "$LOG/overnight.log" >&2
  while true; do
    G=$(pick_gpu) || { sleep 30; continue; }
    echo "[overnight] using GPU $G $(date -Is)" | tee -a "$LOG/overnight.log" >&2
    printf '%s\n' "$G"
    return 0
  done
}

run_tag() {
  local TAG=$1 DRAFT=$2
  local G
  G=$(wait_gpu)
  # Must be a single digit 0-3 — never scrape digits from log text.
  case "$G" in
    0|1|2|3) ;;
    *) echo "[overnight] BAD GPU id '$G'" | tee -a "$LOG/overnight.log" >&2; exit 2 ;;
  esac
  echo "[overnight] START $TAG draft=$DRAFT GPU=$G $(date -Is)" | tee -a "$LOG/overnight.log" >&2
  CUDA_VISIBLE_DEVICES=$G $PY -c "import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1"
  CUDA_VISIBLE_DEVICES=$G $PY sdpo/debug_original_sd_verify.py \
    --base-model-path "$BASE" \
    --draft-model-path "$DRAFT" \
    --bench-name mt_bench,gsm8k,humaneval \
    --num-samples 40 \
    --gamma 7 \
    --max-new-tokens 256 \
    --temperature 1.0 \
    --seed 0 \
    --tag "$TAG" \
    --output-dir "$OUT" \
    > "$LOG/${TAG}.log" 2>&1
  echo "[overnight] DONE $TAG exit=$? $(date -Is)" | tee -a "$LOG/overnight.log"
}

# 1) vanilla original draft
run_tag vanilla_qwen06b "$ROOT/models/Qwen3-0.6B"

# 2) trained chain EAL draft (same ckpt as earlier α tables)
run_tag chain_eal_s2 \
  "$ROOT/checkpoints/aligned_rsd_trio/aligned_chain_eal/state_2_stripped"

# Consolidate morning answer
$PY - <<'PY'
import json, os, glob
from datetime import datetime
OUT = "/mnt/ssd_ext/lls/cerebras_sd/debug_original_sd"
theory = open(os.path.join(OUT, "THEORY.md")).read() if os.path.isfile(os.path.join(OUT, "THEORY.md")) else ""
paths = sorted(glob.glob(os.path.join(OUT, "*.json")))
lines = []
lines.append(f"# Morning answer — original SD sample+ratio vs sample+greedy")
lines.append(f"_generated {datetime.now().isoformat(timespec='seconds')}_")
lines.append("")
lines.append("## Short answer")
lines.append("")
lines.append(
    "Original SD is derived for **exact sampling from the target** `p`. "
    "The ratio test is not chosen to maximise accept length; it is chosen so "
    "the output distribution equals `p`. "
    "Greedy verify solves a **different problem** (match `argmax p`). "
    "On the **same** draft distribution `q`, single-token accept rates satisfy "
    "`q(argmax p) ≤ Σ min(p,q)`, so sample+ratio should not lose to "
    "sample+greedy on α unless trajectories diverge or the comparison mixed "
    "in `argmax` drafting."
)
lines.append("")
lines.append("## Empirical tables")
lines.append("")
for p in paths:
    tag = os.path.splitext(os.path.basename(p))[0]
    d = json.load(open(p))
    benches = list(d["benches"].keys())
    protos = list(next(iter(d["benches"].values()))["protocols"].keys())
    lines.append(f"### `{tag}`  draft=`{d['draft_model_path']}`")
    lines.append("")
    lines.append("| protocol | " + " | ".join(benches) + " | avg |")
    lines.append("|" + "---|" * (len(benches) + 2))
    for proto in protos:
        cells, vals = [], []
        for b in benches:
            a = d["benches"][b]["protocols"][proto]["mean_alpha"]
            cells.append(f"{a:.4f}"); vals.append(a)
        avg = sum(vals) / len(vals)
        lines.append(f"| `{proto}` | " + " | ".join(cells) + f" | **{avg:.4f}** |")
    lines.append("")
    lines.append("Coupled / analytic (same drafts, from `sample_ratio_full` windows):")
    lines.append("")
    for b in benches:
        c = d["benches"][b].get("coupled_summary") or {}
        if not c: continue
        lines.append(
            f"- **{b}**: coupled n_acc greedy={c['mean_n_acc_greedy_coupled']:.3f} "
            f"vs ratio={c['mean_n_acc_ratio_coupled']:.3f}; "
            f"q(x*)={c['mean_q_at_mode']:.3f}, β={c['mean_sps_beta']:.3f}, "
            f"β−q(x*)={c['mean_beta_minus_q_mode']:.3f}; "
            f"nonmode fraction of ratio accepts="
            f"{c['frac_ratio_accepts_that_are_nonmode']:.3f}; "
            f"windows ratio>greedy={c['frac_windows_ratio_gt_greedy']:.2f}, "
            f"ratio<greedy={c['frac_windows_ratio_lt_greedy']:.2f}"
        )
    lines.append("")

# Auto verdict from first available tag preferring vanilla
prefer = [p for p in paths if "vanilla" in os.path.basename(p)] or paths
verdict_bits = []
if prefer:
    d = json.load(open(prefer[0]))
    # average across benches
    def avg_alpha(proto):
        vals = [d["benches"][b]["protocols"][proto]["mean_alpha"] for b in d["benches"]]
        return sum(vals)/len(vals)
    try:
        a_rf = avg_alpha("sample_ratio_full")
        a_sg = avg_alpha("sample_greedy")
        a_ag = avg_alpha("argmax_greedy")
        # coupled
        betas, qms, c_g, c_r = [], [], [], []
        for b in d["benches"]:
            c = d["benches"][b].get("coupled_summary") or {}
            if not c: continue
            betas.append(c["mean_sps_beta"]); qms.append(c["mean_q_at_mode"])
            c_g.append(c["mean_n_acc_greedy_coupled"]); c_r.append(c["mean_n_acc_ratio_coupled"])
        lines.append("## Filled verdict (from vanilla / first tag)")
        lines.append("")
        lines.append(
            f"- Online α: `sample_ratio_full`={a_rf:.4f}, "
            f"`sample_greedy`={a_sg:.4f}, `argmax_greedy`={a_ag:.4f}."
        )
        if betas:
            lines.append(
                f"- Coupled: mean n_acc greedy={sum(c_g)/len(c_g):.3f}, "
                f"ratio={sum(c_r)/len(c_r):.3f}; "
                f"analytic q(x*)={sum(qms)/len(qms):.3f}, "
                f"β={sum(betas)/len(betas):.3f}."
            )
        if a_ag > max(a_rf, a_sg) + 0.05:
            verdict_bits.append(
                "`argmax_greedy` wins online α — that is **draft concentration**, "
                "not evidence that greedy verify beats ratio under sampling."
            )
        if a_rf + 0.02 >= a_sg:
            verdict_bits.append(
                "Under **fixed draft=sample**, ratio_full α ≥ sample_greedy α "
                "(within noise): consistent with β ≥ q(x*)."
            )
        elif betas and sum(c_r)/len(c_r) + 0.02 >= sum(c_g)/len(c_g):
            verdict_bits.append(
                "Online sample_greedy α > ratio, but **coupled** still has "
                "ratio ≥ greedy → cause is **trajectory drift** from different "
                "corrections, not a better rejection rule."
            )
        else:
            verdict_bits.append(
                "Numbers disagree with β≥q(x*); treat as implementation bug "
                "until rechecked (temperature / p_draft / RNG)."
            )
        lines.append("")
        for v in verdict_bits:
            lines.append(f"- {v}")
        lines.append("")
    except Exception as e:
        lines.append(f"(auto-verdict failed: {e})")

lines.append("## Theory appendix")
lines.append("")
lines.append("```")
lines.append(theory.strip())
lines.append("```")
ans = os.path.join(OUT, "MORNING_ANSWER.md")
open(ans, "w").write("\n".join(lines))
print("wrote", ans)
print("\n".join(lines[:80]))
PY

echo "[overnight] ALL DONE $(date -Is)" | tee -a "$LOG/overnight.log"
