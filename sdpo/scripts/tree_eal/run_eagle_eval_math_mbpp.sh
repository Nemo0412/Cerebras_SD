#!/bin/bash
# Greedy draft eval. Target sampling at T=1 uses EAGLE one-hot q.
# Waits until GPUs are free. Does not stop other jobs.
set -euo pipefail

REPO=${REPO:-/home/lls/workspace/Cerebras_SD}
ROOT=${ROOT:-/mnt/ssd_ext/lls/cerebras_sd}
PY=${PY:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/python}
BASE=${BASE:-$ROOT/models/qwen3-8b}
DRAFT0=${DRAFT0:-$ROOT/models/Qwen3-0.6B}
CKPT=$ROOT/checkpoints/eagle_eval_math_mbpp
LOG=$ROOT/logs/eagle_eval_math_mbpp
BENCH=mt_bench,gsm8k,humaneval,math500,mbpp
NUM_EVAL=${NUM_EVAL:-40}

export HF_HOME=${HF_HOME:-$ROOT/hf}
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$CKPT" "$LOG"
cd "$REPO"

log() { echo "$*" | tee -a "$LOG/orchestrator.log"; }

wait_gpus_free() {
  local need_mib=${1:-2500}
  while true; do
    local busy=0
    while IFS=',' read -r idx used; do
      used=${used// /}
      used=${used%% *}
      if [ "${used:-0}" -gt "$need_mib" ]; then
        busy=1
      fi
    done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
    if [ "$busy" -eq 0 ]; then
      log "[wait] GPUs free $(date -Is)"
      return 0
    fi
    log "[wait] GPUs busy, sleep 120s $(date -Is)"
    sleep 120
  done
}

regen_and_mix() {
  local math_out=$ROOT/data/aligned_mix/math500_qwen3_8b_regen.jsonl
  local mbpp_out=$ROOT/data/aligned_mix/mbpp_qwen3_8b_regen.jsonl
  local mix=$ROOT/data/aligned_mix/mix_sg_gsm_he_mt_math_mbpp.jsonl
  log "[regen] MATH-500 $(date -Is)"
  CUDA_VISIBLE_DEVICES=0 "$PY" -u sdpo/scripts/tree_eal/regen_math_mbpp.py \
    --model "$BASE" \
    --prompts "$ROOT/data/aligned_mix/math500_prompts.jsonl" \
    --out "$math_out" \
    > "$LOG/regen_math500.log" 2>&1
  log "[regen] MBPP $(date -Is)"
  CUDA_VISIBLE_DEVICES=0 "$PY" -u sdpo/scripts/tree_eal/regen_math_mbpp.py \
    --model "$BASE" \
    --prompts "$ROOT/data/aligned_mix/mbpp_prompts.jsonl" \
    --out "$mbpp_out" \
    > "$LOG/regen_mbpp.log" 2>&1
  "$PY" sdpo/scripts/tree_eal/build_mix_math_mbpp.py \
    --base-mix "$ROOT/data/aligned_mix/mix_sg_gsm_he_mt_40k.jsonl" \
    --math-regen "$math_out" \
    --mbpp-regen "$mbpp_out" \
    --out "$mix" | tee -a "$LOG/orchestrator.log"
}

eval_one() {
  local tag=$1 draft=$2 gpu=$3 temp=$4 verify=$5
  local outdir=$CKPT/eval_t${temp}_${verify}
  local out=$outdir/${tag}_tree_greedy_${verify}_t${temp}.json
  if [ -f "$out" ]; then
    log "[eval] skip $tag T=$temp $verify"
    return 0
  fi
  if [ ! -f "$draft/config.json" ]; then
    log "[eval] missing draft $draft"
    return 1
  fi
  mkdir -p "$outdir"
  log "[eval] $tag draft=$draft gpu=$gpu T=$temp verify=$verify $(date -Is)"
  CUDA_VISIBLE_DEVICES=$gpu "$PY" -u sdpo/eval_small_lm_tree.py \
    --base-model-path "$BASE" --draft-model-path "$draft" \
    --bench-name "$BENCH" --data-dir "$REPO/data" \
    --gamma 7 --top-k 4,3,2,1,1,1,1 --budget 128 --path-topk 4 \
    --max-new-tokens 256 --num-samples "$NUM_EVAL" --temperature "$temp" --seed 0 \
    --draft-mode argmax --verify-mode "$verify" \
    --tag "${tag}_tree_greedy_${verify}_t${temp}" --output-dir "$outdir" \
    > "$LOG/eval_${tag}_t${temp}_${verify}.log" 2>&1
  log "[eval] $tag T=$temp $verify exit=$? $(date -Is)"
}

summarize() {
  "$PY" - "$CKPT" <<'PY' | tee -a "$LOG/orchestrator.log"
import glob, json, os, sys
ckpt = sys.argv[1]
benches = ["mt_bench", "gsm8k", "humaneval", "math500", "mbpp"]
print("=== greedy draft, EAGLE one-hot ===")
for proto, sub in (("T=1 eagle", "eval_t1.0_eagle"),):
    print(proto)
    paths = sorted(glob.glob(os.path.join(ckpt, sub, "*.json")))
    if not paths:
        print("  NA")
        continue
    for path in paths:
        res = json.load(open(path)).get("results", {})
        vals = []
        bits = []
        for b in benches:
            v = res.get(b, {}).get("tree", {}).get("mean_alpha")
            bits.append(f"{b}={v if v is None else round(v, 3)}")
            if isinstance(v, (int, float)):
                vals.append(v)
        avg = sum(vals) / len(vals) if vals else float("nan")
        print(f"  {os.path.basename(path)} avg={avg:.3f} " + " ".join(bits))
PY
}

# Drafts that still exist. pure_kl and old tree_eal_kl weights are gone.
declare -a TAGS=(untrained chain_eal_kl slide_frac_m50 tree_rsd_full)
declare -a DRAFTS=(
  "$DRAFT0"
  "$ROOT/checkpoints/user_fair_trio/chain_eal_kl/state_2_stripped"
  "$ROOT/checkpoints/tree_slide_frac_m50_vs_chain/tree_slide_frac_m50/hf_best_al"
  "$ROOT/checkpoints/tree_rsd_full_vs_chain/tree_rsd_shift/hf_epoch_2"
)

log "[start] $(date -Is)"
wait_gpus_free 2500
regen_and_mix

mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader)
n_gpu=${#GPUS[@]}
job=0
for i in "${!TAGS[@]}"; do
  tag=${TAGS[$i]}
  draft=${DRAFTS[$i]}
  if [ ! -f "$draft/config.json" ]; then
    log "[eval] skip missing $tag $draft"
    continue
  fi
  for spec in "1.0 eagle"; do
    set -- $spec
    gpu=${GPUS[$((job % n_gpu))]}
    eval_one "$tag" "$draft" "$gpu" "$1" "$2" &
    job=$((job + 1))
    if [ $((job % n_gpu)) -eq 0 ]; then
      wait
    fi
  done
done
wait
summarize
log "[done] $(date -Is)"
