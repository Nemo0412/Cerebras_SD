#!/bin/bash
# KL=0.1 trio (canonical recipe from run_three_methods_regen.sh):
#   Sample Tree EAL (sample_rsd, anchor_kl_coef=0.1)
#   Chain Sample EAL (al_tv)
#   Pure Chain KL
# Eval: HF tree-RSD accept length only (matched train metric).
#
# Usage:
#   bash sdpo/scripts/tree_eal/run_kl01_trio_local_a6000.sh train
#   bash sdpo/scripts/tree_eal/run_kl01_trio_local_a6000.sh eval
#   bash sdpo/scripts/tree_eal/run_kl01_trio_local_a6000.sh all
#   bash sdpo/scripts/tree_eal/run_kl01_trio_local_a6000.sh train_tree   # only Tree
#   REUSE_KL0=1 ...   # symlink Chain/KL from kl0_trio (same args)
set -euo pipefail

REPO=${REPO:-/home/lls/workspace/Cerebras_SD}
ROOT=${ROOT:-/mnt/ssd_ext/lls/cerebras_sd}
PY=${PY:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/python}
DS=${DS:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/deepspeed}
SGL_PY=${SGL_PY:-/mnt/ssd_ext/lls/cerebras_sd/sglang_cu128/bin/python}

BASE=${BASE:-$ROOT/models/qwen3-8b}
DRAFT=${DRAFT:-$ROOT/models/Qwen3-0.6B}
MIX=${MIX:-$ROOT/data/kl0_mix/mix_sg_gsm_he_mt_4k5.jsonl}
VAL=${VAL:-$ROOT/data/mixed_val_80.jsonl}
CKPT=$ROOT/checkpoints/kl01_trio
LOG=$ROOT/logs/kl01_trio
KL0_CKPT=${KL0_CKPT:-$ROOT/checkpoints/kl0_trio}
REUSE_KL0=${REUSE_KL0:-1}

NUM_EPOCHS=${NUM_EPOCHS:-2}
MAX_LEN=${MAX_LEN:-1024}
LR=${LR:-1e-6}
SEED=${SEED:-42}
NUM_EVAL=${NUM_EVAL:-40}
TREE_GPUS=${TREE_GPUS:-0,1,2}
CHAIN_GPU=${CHAIN_GPU:-0}
EVAL_GPUS=${EVAL_GPUS:-0,1,2}

export HF_HOME=${HF_HOME:-$ROOT/hf}
export WANDB_MODE=offline
export WANDB_DIR=$LOG/wandb
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CEREBRAS_SD_REPO=$REPO

mkdir -p "$CKPT" "$LOG" "$WANDB_DIR"
cd "$REPO"
PHASE=${1:-all}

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
micro, accum = 1, 8
cfg["train_micro_batch_size_per_gpu"] = micro
cfg["gradient_accumulation_steps"] = accum
cfg["gradient_clipping"] = 5.0 if method == "tree_eal" else 1.0
eff = micro * accum * ngpu
opt_steps = max(100, math.ceil(ntrain / eff) * nepoch)
cfg["scheduler"]["params"]["warmup_max_lr"] = float(os.environ.get("LR", "1e-6"))
cfg["scheduler"]["params"]["warmup_num_steps"] = min(100, max(20, opt_steps // 20))
cfg["scheduler"]["params"]["total_num_steps"] = opt_steps + 10
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
json.dump(cfg, open(out, "w"), indent=2)
print(f"wrote {out} method={method} ngpu={ngpu} micro={micro} accum={accum} steps≈{opt_steps}")
PY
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
for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json", "chat_template.jinja"):
    src, dst = os.path.join(draft, name), os.path.join(out, name)
    if os.path.isfile(src) and not os.path.isfile(dst):
        shutil.copy2(src, dst)
print(out)
PY
}

find_hf_draft () {
  local SAVE=$1
  local best="" d
  for d in "$SAVE"/hf_epoch_*; do
    [ -d "$d" ] && [ -f "$d/config.json" ] || continue
    best=$d
  done
  if [ -n "$best" ]; then echo "$best"; return 0; fi
  if [ -d "$SAVE/hf_mid" ] && [ -f "$SAVE/hf_mid/config.json" ]; then
    echo "$SAVE/hf_mid"; return 0
  fi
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
  # Already-stripped sibling under reused kl0 path
  for d in "$SAVE"/state_*_stripped; do
    [ -d "$d" ] && [ -f "$d/config.json" ] && echo "$d" && return 0
  done
  return 1
}

link_or_copy_kl0 () {
  local TAG=$1
  local SRC=$KL0_CKPT/$TAG
  local DST=$CKPT/$TAG
  if [ -e "$DST" ]; then
    echo "[reuse] $DST already present"
    return 0
  fi
  if [ ! -d "$SRC" ]; then
    echo "[reuse] MISSING $SRC"; return 1
  fi
  ln -s "$SRC" "$DST"
  echo "[reuse] linked $DST -> $SRC"
}

train_one () {
  local METHOD=$1 TAG=$2 GPUS=$3 PORT=$4
  local SAVE=$CKPT/$TAG
  local NGPU
  NGPU=$(echo "$GPUS" | awk -F',' '{print NF}')
  local NTRAIN
  NTRAIN=$(wc -l < "$MIX")
  local DS_CFG=$SAVE/ds_train.json
  if [ -f "$SAVE/hf_epoch_$((NUM_EPOCHS-1))/config.json" ] || [ -f "$SAVE/hf_epoch_1/config.json" ]; then
    echo "[train] skip $TAG (hf ckpt present) $(date -Is)" | tee -a "$LOG/orchestrator.log"
    return 0
  fi
  # Chain/KL under reuse: finished if state_1 exists via symlink
  if [ "$METHOD" != "tree_eal" ] && [ -f "$SAVE/state_1/pytorch_model.bin" ]; then
    echo "[train] skip $TAG (state_1 present) $(date -Is)" | tee -a "$LOG/orchestrator.log"
    return 0
  fi
  rm -rf "$SAVE"; mkdir -p "$SAVE"
  make_ds "$DS_CFG" "$METHOD" "$NGPU" "$NTRAIN"
  echo "[train] $TAG method=$METHOD gpus=$GPUS kl_coef_tree=0.1 $(date -Is)" | tee -a "$LOG/orchestrator.log"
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
        --anchor_kl_coef 0.1 --eal_aux_coef 1.0 \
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

train_all () {
  [ -f "$MIX" ] || { echo "MISSING $MIX"; exit 1; }
  if [ "$REUSE_KL0" = "1" ]; then
    link_or_copy_kl0 kl0_chain_eal_mix || true
    link_or_copy_kl0 kl0_pure_kl_mix || true
    # Prefer kl01 tag names that point at reused dirs
    if [ ! -e "$CKPT/kl01_chain_eal_mix" ] && [ -e "$CKPT/kl0_chain_eal_mix" ]; then
      ln -sfn kl0_chain_eal_mix "$CKPT/kl01_chain_eal_mix"
    fi
    if [ ! -e "$CKPT/kl01_pure_kl_mix" ] && [ -e "$CKPT/kl0_pure_kl_mix" ]; then
      ln -sfn kl0_pure_kl_mix "$CKPT/kl01_pure_kl_mix"
    fi
  fi
  train_one tree_eal kl01_tree_eal_mix "$TREE_GPUS" 30731
  if [ "$REUSE_KL0" != "1" ]; then
    sleep 20
    train_one chain_eal kl01_chain_eal_mix "${CHAIN_GPU}" 30732
    sleep 20
    train_one kl kl01_pure_kl_mix "${CHAIN_GPU}" 30733
  fi
}

eval_hf_tree_rsd () {
  local TAG=$1 GPU=$2
  local SAVE=$CKPT/$TAG
  local DRAFT_CKPT
  DRAFT_CKPT=$(find_hf_draft "$SAVE") || { echo "[eval] no ckpt $TAG"; return 1; }
  local OUTDIR=$CKPT/eval_tree_rsd
  mkdir -p "$OUTDIR"
  echo "[eval] HF tree-rsd $TAG draft=$DRAFT_CKPT gpu=$GPU $(date -Is)" | tee -a "$LOG/orchestrator.log"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" sdpo/eval_small_lm_tree.py \
    --base-model-path "$BASE" --draft-model-path "$DRAFT_CKPT" \
    --bench-name mt_bench,gsm8k,humaneval \
    --gamma 7 --top-k 4,3,2,1,1,1,1 --budget 128 \
    --max-new-tokens 256 --num-samples "$NUM_EVAL" --temperature 1.0 --seed 0 \
    --draft-mode sample --verify-mode rsd --path-topk 4 \
    --tag "${TAG}_tree_rsd" --output-dir "$OUTDIR" \
    > "$LOG/eval_hf_${TAG}.log" 2>&1
  echo "[eval] $TAG exit=$? $(date -Is)" | tee -a "$LOG/orchestrator.log"
}

eval_sglang_tree_only () {
  local TAG=$1
  local DRAFT_CKPT
  DRAFT_CKPT=$(find_hf_draft "$CKPT/$TAG") || { echo "[eval] no ckpt $TAG"; return 1; }
  local OUTDIR=$CKPT/sglang_tree_eval/$TAG
  mkdir -p "$OUTDIR"
  echo "[eval] sglang-tree $TAG draft=$DRAFT_CKPT $(date -Is)" | tee -a "$LOG/orchestrator.log"
  CUDA_VISIBLE_DEVICES=${EVAL_GPU:-0} "$PY" sdpo/eval_sglang_tree.py \
    --base-model-path "$BASE" \
    --draft-model-path "$DRAFT_CKPT" \
    --sglang-python "$SGL_PY" \
    --bench-name mt_bench,gsm8k,humaneval \
    --data-dir "$REPO/data" \
    --num-samples "$NUM_EVAL" \
    --max-new-tokens 256 \
    --num-steps 7 --eagle-topk 4 --num-draft-tokens 29 \
    --temperature 0.0 \
    --modes tree \
    --tag "$TAG" \
    --output-dir "$OUTDIR" \
    --no-thinking \
    2>&1 | tee "$LOG/eval_sglang_${TAG}.log"
}

summarize_hf () {
  "$PY" - <<'PY' | tee -a "$LOG/orchestrator.log"
import json, glob, os
root = "/mnt/ssd_ext/lls/cerebras_sd/checkpoints/kl01_trio/eval_tree_rsd"
benches = ["mt_bench", "gsm8k", "humaneval"]
tags = ["kl01_tree_eal_mix", "kl01_chain_eal_mix", "kl01_pure_kl_mix"]
print(f"{'method':<22}" + "".join(f"{b:>12}" for b in benches) + f"{'avg':>10}")
for tag in tags:
    paths = sorted(glob.glob(f"{root}/{tag}_tree_rsd*.json"))
    if not paths:
        print(f"{tag:<22}" + " NA"*4); continue
    res = json.load(open(paths[-1])).get("results", {})
    alphas = []
    cells = []
    for b in benches:
        t = res.get(b, {}).get("tree", {})
        a = t.get("mean_alpha", t.get("mean_accept_length"))
        cells.append(f"{a:12.4f}" if isinstance(a, (int, float)) else f"{'NA':>12}")
        if isinstance(a, (int, float)):
            alphas.append(a)
    avg = f"{sum(alphas)/len(alphas):10.4f}" if alphas else f"{'NA':>10}"
    print(f"{tag:<22}" + "".join(cells) + avg)
PY
}

eval_all () {
  # Ensure tag names exist for chain/kl
  if [ ! -e "$CKPT/kl01_chain_eal_mix" ]; then
    if [ -e "$CKPT/kl0_chain_eal_mix" ]; then
      ln -sfn kl0_chain_eal_mix "$CKPT/kl01_chain_eal_mix"
    elif [ -d "$KL0_CKPT/kl0_chain_eal_mix" ]; then
      ln -sfn "$KL0_CKPT/kl0_chain_eal_mix" "$CKPT/kl01_chain_eal_mix"
    fi
  fi
  if [ ! -e "$CKPT/kl01_pure_kl_mix" ]; then
    if [ -e "$CKPT/kl0_pure_kl_mix" ]; then
      ln -sfn kl0_pure_kl_mix "$CKPT/kl01_pure_kl_mix"
    elif [ -d "$KL0_CKPT/kl0_pure_kl_mix" ]; then
      ln -sfn "$KL0_CKPT/kl0_pure_kl_mix" "$CKPT/kl01_pure_kl_mix"
    fi
  fi

  IFS=',' read -r -a GPU_ARR <<< "$EVAL_GPUS"
  TAGS=(kl01_tree_eal_mix kl01_chain_eal_mix kl01_pure_kl_mix)
  PIDS=()
  for i in "${!TAGS[@]}"; do
    TAG=${TAGS[$i]}
    GPU=${GPU_ARR[$((i % ${#GPU_ARR[@]}))]}
    eval_hf_tree_rsd "$TAG" "$GPU" &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do
    wait "$pid" || true
  done
  summarize_hf

  # Optional SGLang tree-only (serial on EVAL_GPU)
  if [ "${RUN_SGLANG:-1}" = "1" ]; then
    for TAG in "${TAGS[@]}"; do
      eval_sglang_tree_only "$TAG" || true
    done
  fi
}

case "$PHASE" in
  train) train_all ;;
  train_tree) train_one tree_eal kl01_tree_eal_mix "$TREE_GPUS" 30731 ;;
  eval) eval_all ;;
  all) train_all; eval_all ;;
  *) echo "usage: $0 {train|train_tree|eval|all}"; exit 2 ;;
esac
