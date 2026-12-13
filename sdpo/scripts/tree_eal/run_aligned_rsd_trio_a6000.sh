#!/bin/bash
# Aligned-scale trio with sample_rsd train loss = analytic RSD E[L]:
#   Tree EAL: sample_rsd --sample_rsd_objective rsd --anchor_kl_coef 0.1
#   Chain EAL: al_tv + pow08 + prob_T_min=0.1 (README-aligned)
#   Pure KL
# Data: ~40k mix, epochs=3, max_len=2048. Eval: HF tree-RSD only.
#
#   bash sdpo/scripts/tree_eal/run_aligned_rsd_trio_a6000.sh all
#   bash sdpo/scripts/tree_eal/run_aligned_rsd_trio_a6000.sh train
#   bash sdpo/scripts/tree_eal/run_aligned_rsd_trio_a6000.sh eval
set -euo pipefail

REPO=${REPO:-/home/lls/workspace/Cerebras_SD}
ROOT=${ROOT:-/mnt/ssd_ext/lls/cerebras_sd}
PY=${PY:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/python}
DS=${DS:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/deepspeed}

BASE=${BASE:-$ROOT/models/qwen3-8b}
DRAFT=${DRAFT:-$ROOT/models/Qwen3-0.6B}
MIX=${MIX:-$ROOT/data/aligned_mix/mix_sg_gsm_he_mt_40k.jsonl}
VAL=${VAL:-$ROOT/data/mixed_val_80.jsonl}
CKPT=$ROOT/checkpoints/aligned_rsd_trio
LOG=$ROOT/logs/aligned_rsd_trio

NUM_EPOCHS=${NUM_EPOCHS:-3}
MAX_LEN=${MAX_LEN:-2048}
LR=${LR:-1e-6}
SEED=${SEED:-0}
NUM_EVAL=${NUM_EVAL:-40}
TREE_GPUS=${TREE_GPUS:-0,1,2}
CHAIN_GPU=${CHAIN_GPU:-3}
EVAL_GPUS=${EVAL_GPUS:-0,3}

export HF_HOME=${HF_HOME:-$ROOT/hf}
export WANDB_MODE=offline
export WANDB_DIR=$LOG/wandb
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CEREBRAS_SD_REPO=$REPO
export LR

mkdir -p "$CKPT" "$LOG" "$WANDB_DIR"
cd "$REPO"
PHASE=${1:-all}

wait_gpus_free () {
  local gpus=$1
  local thr_mib=${2:-2000}
  echo "[wait] GPUs $gpus free (<${thr_mib} MiB) $(date -Is)" | tee -a "$LOG/orchestrator.log"
  while true; do
    local busy=0 g
    IFS=',' read -r -a arr <<< "$gpus"
    for g in "${arr[@]}"; do
      local used
      used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
      if [ "${used:-99999}" -gt "$thr_mib" ]; then busy=1; break; fi
    done
    [ "$busy" = "0" ] && break
    sleep 60
  done
  echo "[wait] GPUs $gpus ready $(date -Is)" | tee -a "$LOG/orchestrator.log"
}

make_ds () {
  local OUT=$1 METHOD=$2 NGPU=$3 NTRAIN=$4
  "$PY" - "$OUT" "$METHOD" "$NGPU" "$NTRAIN" "$NUM_EPOCHS" "$MAX_LEN" <<'PY'
import json, sys, math, os
out, method, ngpu, ntrain, nepoch, maxlen = sys.argv[1:7]
ngpu, ntrain, nepoch, maxlen = int(ngpu), int(ntrain), int(nepoch), int(maxlen)
tmpl = "sdpo/scripts/tree_eal/ds_zero2_a6000_3gpu.json"
if not os.path.isfile(tmpl):
    tmpl = "sdpo/scripts/tree_eal/ds_zero2_a100_2gpu.json"
cfg = json.load(open(tmpl))
# max_len=2048 is heavier: keep micro=1, raise accum so eff batch stays sane
micro = 1
accum = 8 if method == "tree_eal" else 8
if maxlen >= 2048 and method == "tree_eal":
    accum = 6  # match a6000 lean comment; eff = micro*accum*ngpu
cfg["train_micro_batch_size_per_gpu"] = micro
cfg["gradient_accumulation_steps"] = accum
cfg["gradient_clipping"] = 5.0 if method == "tree_eal" else 1.0
eff = micro * accum * ngpu
opt_steps = max(100, math.ceil(ntrain / eff) * nepoch)
cfg["scheduler"]["params"]["warmup_max_lr"] = float(os.environ.get("LR", "1e-6"))
cfg["scheduler"]["params"]["warmup_num_steps"] = min(200, max(50, opt_steps // 20))
cfg["scheduler"]["params"]["total_num_steps"] = opt_steps + 10
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
json.dump(cfg, open(out, "w"), indent=2)
print(f"wrote {out} method={method} ngpu={ngpu} micro={micro} accum={accum} "
      f"eff={eff} steps≈{opt_steps} max_len={maxlen}")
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

train_one () {
  local METHOD=$1 TAG=$2 GPUS=$3 PORT=$4
  local SAVE=$CKPT/$TAG
  local NGPU NTRAIN DS_CFG rc=0
  NGPU=$(echo "$GPUS" | awk -F',' '{print NF}')
  NTRAIN=$(wc -l < "$MIX")
  DS_CFG=$SAVE/ds_train.json
  if [ -f "$SAVE/hf_epoch_$((NUM_EPOCHS-1))/config.json" ] || \
     [ -f "$SAVE/hf_epoch_2/config.json" ] || \
     [ -f "$SAVE/state_2/pytorch_model.bin" ] || \
     [ -f "$SAVE/state_$((NUM_EPOCHS-1))/pytorch_model.bin" ]; then
    echo "[train] skip $TAG (finished ckpt) $(date -Is)" | tee -a "$LOG/orchestrator.log"
    return 0
  fi
  wait_gpus_free "$GPUS" 2500
  rm -rf "$SAVE"; mkdir -p "$SAVE"
  make_ds "$DS_CFG" "$METHOD" "$NGPU" "$NTRAIN"
  echo "[train] $TAG method=$METHOD gpus=$GPUS max_len=$MAX_LEN ep=$NUM_EPOCHS $(date -Is)" \
    | tee -a "$LOG/orchestrator.log"
  case "$METHOD" in
    tree_eal)
      "$DS" --master_port "$PORT" --include "localhost:$GPUS" \
        sdpo/main_small_lm_tree_v2.py \
        --basepath "$BASE" --draftpath "$DRAFT" \
        --trainpath "$MIX" --testpath "$VAL" \
        --deepspeed_config "$DS_CFG" --savedir "$SAVE" \
        --top_k_per_depth 4,3,2,1,1,1,1 --tree_budget 0 \
        --eal_mode sample_rsd --sample_rsd_objective rsd \
        --path_topk 4 --temperature 1.0 \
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
        --anchor none --aux_loss al_tv --sigmoid_coef 1.0 \
        --anchor_weight none --aux_weight pow08 \
        --T_max 0.1 --T_min 0.1 --prob_T_max 1.0 --prob_T_min 0.1 \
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
        --T_max 0.1 --T_min 0.1 --prob_T_max 1.0 --prob_T_min 0.1 \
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
  # Chain + KL on free single GPU; Tree waits for TREE_GPUS.
  train_one chain_eal aligned_chain_eal "$CHAIN_GPU" 31731
  sleep 15
  train_one kl aligned_pure_kl "$CHAIN_GPU" 31732
  sleep 15
  train_one tree_eal aligned_tree_eal_rsd "$TREE_GPUS" 31733
}

eval_hf_tree_rsd () {
  local TAG=$1 GPU=$2
  local DRAFT_CKPT OUTDIR
  DRAFT_CKPT=$(find_hf_draft "$CKPT/$TAG") || { echo "[eval] no ckpt $TAG"; return 1; }
  OUTDIR=$CKPT/eval_tree_rsd
  mkdir -p "$OUTDIR"
  echo "[eval] HF tree-rsd $TAG draft=$DRAFT_CKPT gpu=$GPU $(date -Is)" \
    | tee -a "$LOG/orchestrator.log"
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

summarize () {
  "$PY" - <<'PY' | tee -a "$LOG/orchestrator.log"
import json, glob
root = "/mnt/ssd_ext/lls/cerebras_sd/checkpoints/aligned_rsd_trio/eval_tree_rsd"
benches = ["mt_bench", "gsm8k", "humaneval"]
tags = ["aligned_tree_eal_rsd", "aligned_chain_eal", "aligned_pure_kl"]
print(f"{'method':<24}" + "".join(f"{b:>10}" for b in benches) + f"{'avg':>10}")
for tag in tags:
    paths = sorted(glob.glob(f"{root}/{tag}_tree_rsd*.json"))
    if not paths:
        print(f"{tag:<24} NA"); continue
    res = json.load(open(paths[-1]))["results"]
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

eval_all () {
  IFS=',' read -r -a GPU_ARR <<< "$EVAL_GPUS"
  TAGS=(aligned_tree_eal_rsd aligned_chain_eal aligned_pure_kl)
  PIDS=()
  for i in "${!TAGS[@]}"; do
    TAG=${TAGS[$i]}
    GPU=${GPU_ARR[$((i % ${#GPU_ARR[@]}))]}
    eval_hf_tree_rsd "$TAG" "$GPU" &
    PIDS+=($!)
  done
  # if more tags than GPUs, the extras wait on same GPUs via bash & — for 3 tags / 2 GPUs
  # run third after first two: simpler serial for overflow
  for pid in "${PIDS[@]}"; do wait "$pid" || true; done
  summarize
}

case "$PHASE" in
  train) train_all ;;
  eval) eval_all ;;
  all) train_all; eval_all ;;
  *) echo "usage: $0 {train|eval|all}"; exit 2 ;;
esac
