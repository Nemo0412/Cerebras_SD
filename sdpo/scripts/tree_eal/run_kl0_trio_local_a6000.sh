#!/bin/bash
# Local A6000 port of Tree-EAL-upload KL=0 trio:
#   Pure Chain KL | Chain Sample EAL (al_tv) | Sample Tree EAL (sample_rsd)
# Then SGLang eval: tree / chain / vanilla (AR) → accept length + speedup.
#
# Usage:
#   bash sdpo/scripts/tree_eal/run_kl0_trio_local_a6000.sh prep
#   bash sdpo/scripts/tree_eal/run_kl0_trio_local_a6000.sh train
#   bash sdpo/scripts/tree_eal/run_kl0_trio_local_a6000.sh eval
#   bash sdpo/scripts/tree_eal/run_kl0_trio_local_a6000.sh all
set -euo pipefail

REPO=${REPO:-/home/lls/workspace/Cerebras_SD}
ROOT=${ROOT:-/mnt/ssd_ext/lls/cerebras_sd}
PY=${PY:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/python}
DS=${DS:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/deepspeed}
# 0.5.21 sglang_env needs CUDA13; A6000 box uses cu128-compatible 0.5.10 env.
SGL_PY=${SGL_PY:-/mnt/ssd_ext/lls/cerebras_sd/sglang_cu128/bin/python}

BASE=${BASE:-$ROOT/models/qwen3-8b}
DRAFT=${DRAFT:-$ROOT/models/Qwen3-0.6B}
DATA=$ROOT/data
MIX_DIR=$DATA/kl0_mix
MIX=$MIX_DIR/mix_sg_gsm_he_mt_4k5.jsonl
VAL=${VAL:-$DATA/mixed_val_80.jsonl}
CKPT=$ROOT/checkpoints/kl0_trio
LOG=$ROOT/logs/kl0_trio
NUM_EPOCHS=${NUM_EPOCHS:-2}
MAX_LEN=${MAX_LEN:-1024}
LR=${LR:-1e-6}
SEED=${SEED:-42}
# Alpaca already Qwen3-8B-regenerated; stands in for ShareGPT pool on this box.
SG_POOL=${SG_POOL:-$DATA/alpaca_qwen3_8b_regen.jsonl}
GSM_REGEN=$MIX_DIR/gsm8k_qwen3_8b_regen.jsonl
HE_REGEN=$MIX_DIR/humaneval_qwen3_8b_regen.jsonl
MT_REGEN=$MIX_DIR/mt_bench_qwen3_8b_regen.jsonl
MTQ=$REPO/data/mt_bench/question.jsonl

export HF_HOME=${HF_HOME:-$ROOT/hf}
export WANDB_MODE=offline
export WANDB_DIR=$LOG/wandb
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CEREBRAS_SD_REPO=$REPO

mkdir -p "$MIX_DIR" "$CKPT" "$LOG" "$WANDB_DIR"
cd "$REPO"
PHASE=${1:-all}

prep_data () {
  echo "[prep] start $(date -Is)" | tee -a "$LOG/orchestrator.log"
  if [ ! -f "$SG_POOL" ]; then
    echo "MISSING sharegpt/alpaca pool: $SG_POOL"; exit 1
  fi
  if [ ! -f "$GSM_REGEN" ]; then
    echo "[prep] regen GSM8K train (600)…"
    CUDA_VISIBLE_DEVICES=${PREP_GPU:-0} "$PY" sdpo/data/prepare_bench_regen.py \
      --bench gsm8k --model "$BASE" --output "$GSM_REGEN" \
      --num-samples 600 --tensor-parallel-size 1 --max-tokens 2048 \
      --gpu-mem-util 0.85 --no-thinking \
      2>&1 | tee "$LOG/prep_gsm8k.log"
  else
    echo "[prep] reuse $GSM_REGEN"
  fi
  if [ ! -f "$HE_REGEN" ]; then
    echo "[prep] regen HumanEval (non-test)…"
    CUDA_VISIBLE_DEVICES=${PREP_GPU:-0} "$PY" sdpo/data/prepare_bench_regen.py \
      --bench humaneval --model "$BASE" --output "$HE_REGEN" \
      --tensor-parallel-size 1 --max-tokens 2048 \
      --gpu-mem-util 0.85 --no-thinking \
      --humaneval-test-jsonl "$REPO/data/humaneval/question.jsonl" \
      2>&1 | tee "$LOG/prep_humaneval.log"
  else
    echo "[prep] reuse $HE_REGEN"
  fi
  echo "[prep] build mix (+ MT-Bench turn-1 regen if needed)…"
  CUDA_VISIBLE_DEVICES=${PREP_GPU:-0} "$PY" sdpo/scripts/tree_eal/build_mix_sg_gsm_he_mt.py \
    --out-dir "$MIX_DIR" \
    --sharegpt "$SG_POOL" \
    --gsm8k "$GSM_REGEN" \
    --humaneval "$HE_REGEN" \
    --mt-bench-questions "$MTQ" \
    --mt-regen "$MT_REGEN" \
    --base-model "$BASE" \
    --n-sharegpt 3600 --n-gsm8k 600 --seed "$SEED" \
    --max-new-tokens 512 \
    2>&1 | tee "$LOG/prep_mix.log"
  wc -l "$MIX"
  cat "$MIX_DIR/mix_sg_gsm_he_mt_4k5.meta.json"
  echo "[prep] done $(date -Is)" | tee -a "$LOG/orchestrator.log"
}

make_ds () {
  local OUT=$1 METHOD=$2 NGPU=$3 NTRAIN=$4
  "$PY" - "$OUT" "$METHOD" "$NGPU" "$NTRAIN" "$NUM_EPOCHS" <<'PY'
import json, sys, math, os
out, method, ngpu, ntrain, nepoch = sys.argv[1:6]
ngpu, ntrain, nepoch = int(ngpu), int(ntrain), int(nepoch)
tmpl = "sdpo/scripts/tree_eal/ds_zero2_a6000_3gpu.json"
if not os.path.isfile(tmpl):
    tmpl = "sdpo/scripts/tree_eal/ds_zero2_a100_2gpu.json"
cfg = json.load(open(tmpl))
if method == "tree_eal":
    micro, accum = 1, 8
else:
    micro, accum = 1, 8
cfg["train_micro_batch_size_per_gpu"] = micro
cfg["gradient_accumulation_steps"] = accum
cfg["gradient_clipping"] = 5.0 if method == "tree_eal" else 1.0
eff = micro * accum * ngpu
opt_steps = max(100, math.ceil(ntrain / eff) * nepoch)
cfg["scheduler"]["params"]["warmup_max_lr"] = float(os.environ.get("LR", "1e-6"))
cfg["scheduler"]["params"]["warmup_num_steps"] = min(100, max(20, opt_steps // 20))
cfg["scheduler"]["params"]["total_num_steps"] = opt_steps + 10
json.dump(cfg, open(out, "w"), indent=2)
print(f"wrote {out} method={method} ngpu={ngpu} micro={micro} accum={accum} steps≈{opt_steps}")
PY
}

train_one () {
  local METHOD=$1 TAG=$2 GPUS=$3 PORT=$4
  local SAVE=$CKPT/$TAG
  local NGPU
  NGPU=$(echo "$GPUS" | awk -F',' '{print NF}')
  local NTRAIN
  NTRAIN=$(wc -l < "$MIX")
  local DS_CFG=$SAVE/ds_train.json
  # Skip if a finished HF draft already exists (resume-friendly).
  if [ -f "$SAVE/hf_epoch_$((NUM_EPOCHS-1))/config.json" ] || [ -f "$SAVE/hf_epoch_1/config.json" ]; then
    echo "[train] skip $TAG (hf ckpt present) $(date -Is)" | tee -a "$LOG/orchestrator.log"
    return 0
  fi
  rm -rf "$SAVE"; mkdir -p "$SAVE"
  make_ds "$DS_CFG" "$METHOD" "$NGPU" "$NTRAIN"
  echo "[train] $TAG method=$METHOD gpus=$GPUS $(date -Is)" | tee -a "$LOG/orchestrator.log"
  local rc=0
  case "$METHOD" in
    tree_eal)
      "$DS" --master_port "$PORT" --include "localhost:$GPUS" \
        sdpo/main_small_lm_tree_v2.py \
        --basepath "$BASE" --draftpath "$DRAFT" \
        --trainpath "$MIX" --testpath "$VAL" \
        --deepspeed_config "$DS_CFG" --savedir "$SAVE" \
        --top_k_per_depth 4,3,2,1,1,1,1 --tree_budget 0 \
        --eal_mode sample_rsd --path_topk 4 --temperature 1.0 \
        --anchor_kl_coef 0.0 --eal_aux_coef 1.0 \
        --n_anchors 4 --anchor_chunk 2 \
        --lr "$LR" --max_len "$MAX_LEN" --num_epochs "$NUM_EPOCHS" \
        --save_every_steps 0 --seed "$SEED" \
        > "$LOG/${TAG}_train.log" 2>&1 || rc=$?
      ;;
    chain_eal)
      "$DS" --master_port "$PORT" --include "localhost:$GPUS" \
        sdpo/main_small_lm.py \
        --basepath "$BASE" --draftpath "$DRAFT" \
        --trainpath "$MIX" --testpath "$VAL" \
        --deepspeed_config "$DS_CFG" --savedir "$SAVE" \
        --anchor none --aux_loss al_tv --aux_weight uniform \
        --sigmoid_coef 1.0 \
        --T_max 0.1 --T_min 0.1 --prob_T_max 1.0 --prob_T_min 1.0 \
        --gamma 7 --lr "$LR" --max_len "$MAX_LEN" --num_epochs "$NUM_EPOCHS" \
        --seed "$SEED" \
        > "$LOG/${TAG}_train.log" 2>&1 || rc=$?
      ;;
    kl)
      "$DS" --master_port "$PORT" --include "localhost:$GPUS" \
        sdpo/main_small_lm.py \
        --basepath "$BASE" --draftpath "$DRAFT" \
        --trainpath "$MIX" --testpath "$VAL" \
        --deepspeed_config "$DS_CFG" --savedir "$SAVE" \
        --anchor kl --aux_loss none --sigmoid_coef 0.0 \
        --anchor_weight none --aux_weight pow08 \
        --T_max 0.1 --T_min 0.1 --prob_T_max 1.0 --prob_T_min 1.0 \
        --gamma 7 --lr "$LR" --max_len "$MAX_LEN" --num_epochs "$NUM_EPOCHS" \
        --seed "$SEED" \
        > "$LOG/${TAG}_train.log" 2>&1 || rc=$?
      ;;
    *) echo "bad METHOD=$METHOD"; exit 2 ;;
  esac
  echo "[train] $TAG exit=$rc $(date -Is)" | tee -a "$LOG/orchestrator.log"
  return "$rc"
}

strip_chain () {
  local RAW=$1 OUT=$2
  [ -d "$OUT" ] && [ -f "$OUT/config.json" ] && return 0
  "$PY" - <<PY
import os, shutil, torch
from transformers import AutoConfig, AutoModelForCausalLM
ck, out, draft = "$RAW", "$OUT", "$DRAFT"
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
for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"):
    src, dst = os.path.join(draft, name), os.path.join(out, name)
    if os.path.isfile(src) and not os.path.isfile(dst):
        shutil.copy2(src, dst)
print(out)
PY
}

find_hf_draft () {
  local SAVE=$1
  local best="" d
  # Prefer the latest hf_epoch_N (numeric), then hf_mid.
  for d in "$SAVE"/hf_epoch_*; do
    [ -d "$d" ] && [ -f "$d/config.json" ] || continue
    best=$d
  done
  if [ -n "$best" ]; then echo "$best"; return 0; fi
  if [ -d "$SAVE/hf_mid" ] && [ -f "$SAVE/hf_mid/config.json" ]; then
    echo "$SAVE/hf_mid"; return 0
  fi
  # Chain/KL save state_N with pytorch_model.bin — strip to plain HF draft.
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

eval_sglang () {
  local TAG=$1 DRAFT_CKPT=$2
  local OUTDIR=$CKPT/sglang_eval/$TAG
  mkdir -p "$OUTDIR"
  echo "[eval] sglang $TAG draft=$DRAFT_CKPT $(date -Is)" | tee -a "$LOG/orchestrator.log"
  CUDA_VISIBLE_DEVICES=${EVAL_GPU:-0} "$PY" sdpo/eval_sglang_tree.py \
    --base-model-path "$BASE" \
    --draft-model-path "$DRAFT_CKPT" \
    --sglang-python "$SGL_PY" \
    --bench-name mt_bench,gsm8k,humaneval \
    --data-dir "$REPO/data" \
    --num-samples ${NUM_EVAL:-40} \
    --max-new-tokens 256 \
    --num-steps 7 --eagle-topk 4 --num-draft-tokens 29 \
    --chain-steps 7 \
    --temperature 0.0 \
    --modes tree,chain,vanilla \
    --tag "$TAG" \
    --output-dir "$OUTDIR" \
    --no-thinking \
    2>&1 | tee "$LOG/eval_sglang_${TAG}.log"
}

train_all () {
  [ -f "$MIX" ] || { echo "MISSING $MIX — run prep first"; exit 1; }
  # Tree on 1,2,3; chain+KL serial on free GPU (default 0). Wait briefly so
  # prior DeepSpeed teardown releases VRAM before the next job.
  train_one tree_eal kl0_tree_eal_mix "1,2,3" 29731
  sleep 20
  train_one chain_eal kl0_chain_eal_mix "${CHAIN_GPU:-0}" 29732
  sleep 20
  train_one kl kl0_pure_kl_mix "${CHAIN_GPU:-0}" 29733
}

eval_all () {
  for TAG in kl0_tree_eal_mix kl0_chain_eal_mix kl0_pure_kl_mix; do
    DRAFT_CKPT=$(find_hf_draft "$CKPT/$TAG") || { echo "no ckpt $TAG"; continue; }
    eval_sglang "$TAG" "$DRAFT_CKPT"
  done
  "$PY" - <<'PY' | tee -a "$LOG/orchestrator.log"
import json, pathlib
root = pathlib.Path("/mnt/ssd_ext/lls/cerebras_sd/checkpoints/kl0_trio/sglang_eval")
print("\n=== SGLang speedup vs vanilla (AR) ===")
for tag_dir in sorted(root.glob("*")):
    for p in tag_dir.glob("*.json"):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        # expect per-mode summaries
        for mode, s in d.items():
            if isinstance(s, dict) and "tokens_per_sec" in s:
                sp = s.get("speedup_vs_vanilla", "")
                al = s.get("mean_accept_length", s.get("accept_length", ""))
                print(f"{tag_dir.name:24s} {p.name:20s} {mode:8s} tps={s['tokens_per_sec']:.2f} speedup={sp} al={al}")
PY
}

case "$PHASE" in
  prep) prep_data ;;
  train) train_all ;;
  eval) eval_all ;;
  all) prep_data; train_all; eval_all ;;
  *) echo "usage: $0 {prep|train|eval|all}"; exit 2 ;;
esac
