#!/bin/bash
# Fair re-eval after aligned_rsd_trio finishes:
#   1) Chain sample-ratio (T=1.0) — matches README ALTV win protocol
#   2) Tree sample-RSD path_topk=4 — matches Tree EAL train objective
set -euo pipefail

REPO=${REPO:-/home/lls/workspace/Cerebras_SD}
ROOT=${ROOT:-/mnt/ssd_ext/lls/cerebras_sd}
PY=${PY:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/python}
BASE=${BASE:-$ROOT/models/qwen3-8b}
DRAFT_BASE=${DRAFT_BASE:-$ROOT/models/Qwen3-0.6B}
CKPT=$ROOT/checkpoints/aligned_rsd_trio
LOG=$ROOT/logs/aligned_rsd_trio
NUM_EVAL=${NUM_EVAL:-40}
EVAL_GPUS=${EVAL_GPUS:-0,1,2}

export HF_HOME=${HF_HOME:-$ROOT/hf}
export TOKENIZERS_PARALLELISM=false
mkdir -p "$LOG" "$CKPT/eval_chain_ratio" "$CKPT/eval_tree_rsd"
cd "$REPO"

strip_chain () {
  local RAW=$1 OUT=$2
  [ -d "$OUT" ] && [ -f "$OUT/config.json" ] && return 0
  "$PY" - <<PY
import os, shutil, torch
from transformers import AutoConfig, AutoModelForCausalLM
ck, out, draft = "$RAW", "$OUT", "$DRAFT_BASE"
os.makedirs(out, exist_ok=True)
sd = torch.load(os.path.join(ck, "pytorch_model.bin"), map_location="cpu")
out_sd = {}
for k, v in sd.items():
    nk = k
    for p in ("module.", "draft_model.", "draft.base.", "draft."):
        if nk.startswith(p):
            nk = nk[len(p):]; break
    out_sd[nk] = v
cfg = AutoConfig.from_pretrained(draft, trust_remote_code=True)
m = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
m.load_state_dict(out_sd, strict=False)
m.save_pretrained(out); cfg.save_pretrained(out)
for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
             "generation_config.json", "chat_template.jinja"):
    src, dst = os.path.join(draft, name), os.path.join(out, name)
    if os.path.isfile(src) and not os.path.isfile(dst):
        shutil.copy2(src, dst)
print(out)
PY
}

find_hf_draft () {
  local SAVE=$1 best="" d
  for d in "$SAVE"/hf_epoch_*; do
    [ -d "$d" ] && [ -f "$d/config.json" ] || continue
    best=$d
  done
  [ -n "$best" ] && echo "$best" && return 0
  best=""
  for d in "$SAVE"/state_[0-9]*; do
    case "$d" in *_stripped) continue ;; esac
    [ -d "$d" ] && [ -f "$d/config.json" ] || continue
    best=$d
  done
  if [ -n "$best" ]; then
    strip_chain "$best" "${best}_stripped"
    echo "${best}_stripped"; return 0
  fi
  return 1
}

wait_tree_and_pipeline () {
  echo "[fair-eval] waiting for Tree + pipeline to finish $(date -Is)" | tee -a "$LOG/fair_eval.log"
  # 1) Tree train must succeed
  while true; do
    if rg -q '\[train\] aligned_tree_eal_rsd exit=[1-9]' "$LOG/orchestrator.log" 2>/dev/null; then
      echo "[fair-eval] tree FAILED — abort" | tee -a "$LOG/fair_eval.log"
      exit 1
    fi
    if rg -q '\[train\] aligned_tree_eal_rsd exit=0' "$LOG/orchestrator.log" 2>/dev/null || \
       [ -f "$CKPT/aligned_tree_eal_rsd/hf_epoch_2/config.json" ]; then
      echo "[fair-eval] tree train done $(date -Is)" | tee -a "$LOG/fair_eval.log"
      break
    fi
    sleep 120
  done
  # 2) Wait until the all-pipeline shell and any leftover train/eval procs exit
  #    so we do not fight the script's built-in tree-only eval for GPUs.
  while pgrep -af 'run_aligned_rsd_trio_a6000.sh' | grep -v grep >/dev/null 2>&1; do
    sleep 60
  done
  while pgrep -af 'main_small_lm|eval_small_lm_tree' | grep -v grep >/dev/null 2>&1; do
    sleep 60
  done
  echo "[fair-eval] pipeline idle — starting fair re-eval $(date -Is)" | tee -a "$LOG/fair_eval.log"
  sleep 20
}

eval_chain_ratio () {
  local TAG=$1 GPU=$2
  local DRAFT_CKPT OUTDIR
  DRAFT_CKPT=$(find_hf_draft "$CKPT/$TAG") || { echo "[eval] no ckpt $TAG"; return 1; }
  OUTDIR=$CKPT/eval_chain_ratio
  echo "[eval] chain sample-ratio T=1 $TAG gpu=$GPU $(date -Is)" | tee -a "$LOG/fair_eval.log"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" sdpo/eval_small_lm_tree.py \
    --base-model-path "$BASE" --draft-model-path "$DRAFT_CKPT" \
    --bench-name mt_bench,gsm8k,humaneval --baseline-only --baseline-gamma 7 \
    --max-new-tokens 256 --num-samples "$NUM_EVAL" --temperature 1.0 --seed 0 \
    --draft-mode sample --verify-mode ratio \
    --tag "${TAG}_chain_t1" --output-dir "$OUTDIR" \
    > "$LOG/eval_chain_ratio_${TAG}.log" 2>&1
  echo "[eval] chain $TAG exit=$? $(date -Is)" | tee -a "$LOG/fair_eval.log"
}

eval_tree_rsd () {
  local TAG=$1 GPU=$2
  local DRAFT_CKPT OUTDIR
  DRAFT_CKPT=$(find_hf_draft "$CKPT/$TAG") || { echo "[eval] no ckpt $TAG"; return 1; }
  OUTDIR=$CKPT/eval_tree_rsd
  echo "[eval] tree sample-rsd $TAG gpu=$GPU $(date -Is)" | tee -a "$LOG/fair_eval.log"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" sdpo/eval_small_lm_tree.py \
    --base-model-path "$BASE" --draft-model-path "$DRAFT_CKPT" \
    --bench-name mt_bench,gsm8k,humaneval \
    --gamma 7 --top-k 4,3,2,1,1,1,1 --budget 128 \
    --max-new-tokens 256 --num-samples "$NUM_EVAL" --temperature 1.0 --seed 0 \
    --draft-mode sample --verify-mode rsd --path-topk 4 \
    --tag "${TAG}_tree_rsd" --output-dir "$OUTDIR" \
    > "$LOG/eval_tree_rsd_${TAG}.log" 2>&1
  echo "[eval] tree $TAG exit=$? $(date -Is)" | tee -a "$LOG/fair_eval.log"
}

summarize () {
  "$PY" - <<'PY' | tee -a "$LOG/fair_eval.log"
import json, glob
ckpt = "/mnt/ssd_ext/lls/cerebras_sd/checkpoints/aligned_rsd_trio"
benches = ["mt_bench", "gsm8k", "humaneval"]
tags = ["aligned_tree_eal_rsd", "aligned_chain_eal", "aligned_pure_kl"]

print("\n=== Chain sample-ratio T=1 (mean_alpha) ===")
print(f"{'method':<24}" + "".join(f"{b:>10}" for b in benches) + f"{'avg':>10}")
for tag in tags:
    paths = sorted(glob.glob(f"{ckpt}/eval_chain_ratio/{tag}_chain_t1*.json"))
    if not paths:
        print(f"{tag:<24} NA"); continue
    res = json.load(open(paths[-1])).get("results", {})
    alphas, cells = [], []
    for b in benches:
        t = res.get(b, {})
        # baseline_only stores under baseline_chain
        a = None
        if isinstance(t, dict):
            a = (t.get("baseline_chain") or t.get("chain") or t.get("tree") or {}).get("mean_alpha")
            if a is None:
                a = t.get("mean_alpha")
        cells.append(f"{a:10.4f}" if isinstance(a, (int, float)) else f"{'NA':>10}")
        if isinstance(a, (int, float)):
            alphas.append(a)
    avg = f"{sum(alphas)/len(alphas):10.4f}" if alphas else f"{'NA':>10}"
    print(f"{tag:<24}" + "".join(cells) + avg)

print("\n=== Tree sample-RSD path_topk=4 (mean_alpha) ===")
print(f"{'method':<24}" + "".join(f"{b:>10}" for b in benches) + f"{'avg':>10}")
for tag in tags:
    paths = sorted(glob.glob(f"{ckpt}/eval_tree_rsd/{tag}_tree_rsd*.json"))
    if not paths:
        print(f"{tag:<24} NA"); continue
    res = json.load(open(paths[-1])).get("results", {})
    alphas, cells = [], []
    for b in benches:
        a = res.get(b, {}).get("tree", {}).get("mean_alpha")
        cells.append(f"{a:10.4f}" if isinstance(a, (int, float)) else f"{'NA':>10}")
        if isinstance(a, (int, float)):
            alphas.append(a)
    avg = f"{sum(alphas)/len(alphas):10.4f}" if alphas else f"{'NA':>10}"
    print(f"{tag:<24}" + "".join(cells) + avg)
PY
}

wait_tree_and_pipeline

TAGS=(aligned_tree_eal_rsd aligned_chain_eal aligned_pure_kl)
IFS=',' read -r -a GPU_ARR <<< "$EVAL_GPUS"

# Phase 1: chain sample-ratio (parallel)
PIDS=()
for i in "${!TAGS[@]}"; do
  eval_chain_ratio "${TAGS[$i]}" "${GPU_ARR[$((i % ${#GPU_ARR[@]}))]}" &
  PIDS+=($!)
done
for pid in "${PIDS[@]}"; do wait "$pid" || true; done

# Phase 2: tree RSD (parallel)
PIDS=()
for i in "${!TAGS[@]}"; do
  eval_tree_rsd "${TAGS[$i]}" "${GPU_ARR[$((i % ${#GPU_ARR[@]}))]}" &
  PIDS+=($!)
done
for pid in "${PIDS[@]}"; do wait "$pid" || true; done

summarize
echo "[fair-eval] DONE $(date -Is)" | tee -a "$LOG/fair_eval.log"
