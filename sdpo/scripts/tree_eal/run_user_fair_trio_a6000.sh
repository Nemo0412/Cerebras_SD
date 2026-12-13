#!/bin/bash
# User fair trio (Qwen3-0.6B draft / Qwen3-8B target):
#   Tree EAL  = sample_rsd + dense_tv + KL(0.1)   [sampling tree EAL at train]
#   Chain EAL = al_tv + KL (rel. weight matched to Tree: L=KL + 10*(-E[L]))
#   Pure KL   = position KL only
#
# Eval (same for all three):
#   tree inference, draft=greedy (argmax top-k expand),
#   target=sampling verify T=1 via residual RSD (--verify-mode rsd --path-topk 4)
#
# Expectation under this protocol: Tree EAL > Chain EAL > Pure KL.
#
# Usage:
#   bash sdpo/scripts/tree_eal/run_user_fair_trio_a6000.sh all
#   bash sdpo/scripts/tree_eal/run_user_fair_trio_a6000.sh train_chain
#   bash sdpo/scripts/tree_eal/run_user_fair_trio_a6000.sh eval
#   bash sdpo/scripts/tree_eal/run_user_fair_trio_a6000.sh status
set -euo pipefail

REPO=${REPO:-/home/lls/workspace/Cerebras_SD}
ROOT=${ROOT:-/mnt/ssd_ext/lls/cerebras_sd}
PY=${PY:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/python}
DS=${DS:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/deepspeed}

BASE=${BASE:-$ROOT/models/qwen3-8b}
DRAFT=${DRAFT:-$ROOT/models/Qwen3-0.6B}
MIX=${MIX:-$ROOT/data/aligned_mix/mix_sg_gsm_he_mt_40k.jsonl}
VAL=${VAL:-$ROOT/data/mixed_val_80.jsonl}

CKPT=$ROOT/checkpoints/user_fair_trio
LOG=$ROOT/logs/user_fair_trio
# Reuse in-progress / finished Tree dense_tv (already matches Tree EAL+KL setting)
TREE_SRC=${TREE_SRC:-$ROOT/checkpoints/aligned_rsd_trio/aligned_tree_eal_dense_tv}
KL_SRC=${KL_SRC:-$ROOT/checkpoints/aligned_rsd_trio/aligned_pure_kl}

NUM_EPOCHS=${NUM_EPOCHS:-3}
MAX_LEN=${MAX_LEN:-2048}
LR=${LR:-1e-6}
SEED=${SEED:-0}
NUM_EVAL=${NUM_EVAL:-40}
# Chain KL relative weight: Tree uses 0.1*KL - 1.0*E[L].
# Chain L = KL + sigmoid_coef*(-E[L]); sigmoid_coef=10 → same 0.1:1 ratio.
CHAIN_SIGMOID=${CHAIN_SIGMOID:-10.0}
CHAIN_GPU=${CHAIN_GPU:-3}
TREE_GPUS=${TREE_GPUS:-0,1,2}
EVAL_GPUS=${EVAL_GPUS:-0,1,2}

export HF_HOME=${HF_HOME:-$ROOT/hf}
export WANDB_MODE=offline
export WANDB_DIR=$LOG/wandb
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CEREBRAS_SD_REPO=$REPO
export LR

mkdir -p "$CKPT" "$LOG" "$WANDB_DIR" "$CKPT/eval_tree_greedy_rsd"
cd "$REPO"
PHASE=${1:-all}

log() { echo "$*" | tee -a "$LOG/orchestrator.log"; }

wait_gpus_free () {
  local GPUS=$1 MAX=${2:-2500}
  IFS=',' read -ra IDS <<< "$GPUS"
  while true; do
    local busy=0 g used
    for g in "${IDS[@]}"; do
      used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
      [ "${used:-99999}" -gt "$MAX" ] && busy=1
    done
    [ "$busy" = 0 ] && break
    sleep 60
  done
}

make_ds_chain () {
  local OUT=$1 NGPU=$2 NTRAIN=$3
  "$PY" - "$OUT" "$NGPU" "$NTRAIN" "$NUM_EPOCHS" "$MAX_LEN" <<'PY'
import json, sys, math, os
out, ngpu, ntrain, nepoch, maxlen = sys.argv[1:6]
ngpu, ntrain, nepoch, maxlen = int(ngpu), int(ntrain), int(nepoch), int(maxlen)
cfg = json.load(open("sdpo/scripts/tree_eal/ds_zero2_a100_1gpu.json"))
cfg["train_micro_batch_size_per_gpu"] = 1
cfg["gradient_accumulation_steps"] = 8
cfg["gradient_clipping"] = 1.0
eff = 1 * 8 * ngpu
opt_steps = max(100, math.ceil(ntrain / eff) * nepoch)
cfg["scheduler"]["params"]["warmup_max_lr"] = float(os.environ.get("LR", "1e-6"))
cfg["scheduler"]["params"]["warmup_num_steps"] = min(200, max(50, opt_steps // 20))
cfg["scheduler"]["params"]["total_num_steps"] = opt_steps + 10
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
json.dump(cfg, open(out, "w"), indent=2)
print(f"wrote {out} eff={eff} steps={opt_steps}")
PY
}

strip_chain () {
  local RAW=$1 OUT=$2
  [ -d "$OUT" ] && [ -f "$OUT/config.json" ] && return 0
  # stdout must stay quiet: find_hf_draft is captured via $(...)
  "$PY" - <<PY 1>&2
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
print(out, flush=True)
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
    [ -d "$d" ] && { [ -f "$d/config.json" ] || [ -f "$d/pytorch_model.bin" ]; } || continue
    best=$d
  done
  if [ -n "$best" ]; then
    if [ -f "$best/model.safetensors" ] || [ -f "$best/pytorch_model.bin" ]; then
      if [ ! -f "$best/config.json" ] || grep -q 'draft_model\|module\.' "$best/config.json" 2>/dev/null; then
        :
      fi
    fi
    if [ -f "$best/pytorch_model.bin" ] && [ ! -f "$best/model.safetensors" ]; then
      strip_chain "$best" "${best}_stripped"
      echo "${best}_stripped"; return 0
    fi
    echo "$best"; return 0
  fi
  return 1
}

link_or_copy () {
  local SRC=$1 DST=$2
  if [ -L "$DST" ] || [ -d "$DST" ]; then return 0; fi
  ln -s "$SRC" "$DST"
  log "[link] $DST -> $SRC"
}

setup_reused () {
  mkdir -p "$CKPT"
  link_or_copy "$TREE_SRC" "$CKPT/tree_eal_kl"
  link_or_copy "$KL_SRC" "$CKPT/pure_kl"
  # settings note
  cat > "$CKPT/SETTINGS.md" <<EOF
# user_fair_trio settings
- draft=$DRAFT target=$BASE mix=$MIX
- Tree: sample_rsd dense_tv + anchor_kl_coef=0.1 (reuse $TREE_SRC)
- Chain: anchor=kl aux=al_tv sigmoid_coef=$CHAIN_SIGMOID (≈ Tree KL:EAL=0.1:1)
- Pure KL: anchor=kl aux=none (reuse $KL_SRC)
- Eval: --draft-mode argmax --verify-mode rsd --path-topk 4 --temperature 1.0
EOF
}

train_chain_eal_kl () {
  local TAG=chain_eal_kl
  local SAVE=$CKPT/$TAG
  local NTRAIN DS_CFG rc=0
  if [ -f "$SAVE/state_2/pytorch_model.bin" ] || [ -f "$SAVE/hf_epoch_2/config.json" ]; then
    log "[train] skip $TAG (finished)"
    return 0
  fi
  [ -f "$MIX" ] || { echo "MISSING $MIX"; exit 1; }
  wait_gpus_free "$CHAIN_GPU" 2500
  rm -rf "$SAVE"; mkdir -p "$SAVE"
  NTRAIN=$(wc -l < "$MIX")
  DS_CFG=$SAVE/ds_train.json
  make_ds_chain "$DS_CFG" 1 "$NTRAIN"
  log "[train] $TAG Chain EAL+KL sigmoid=$CHAIN_SIGMOID gpu=$CHAIN_GPU $(date -Is)"
  "$DS" --master_port 31801 --include "localhost:$CHAIN_GPU" \
    sdpo/main_small_lm.py \
    --basepath "$BASE" --draftpath "$DRAFT" \
    --trainpath "$MIX" --testpath "$VAL" \
    --deepspeed_config "$DS_CFG" --savedir "$SAVE" \
    --anchor kl --aux_loss al_tv --sigmoid_coef "$CHAIN_SIGMOID" \
    --anchor_weight none --aux_weight pow08 \
    --T_max 0.1 --T_min 0.1 --prob_T_max 1.0 --prob_T_min 0.1 \
    --gamma 7 --lr "$LR" --max_len "$MAX_LEN" --num_epochs "$NUM_EPOCHS" \
    --seed "$SEED" \
    > "$LOG/${TAG}_train.log" 2>&1 || rc=$?
  log "[train] $TAG exit=$rc $(date -Is)"
  return "$rc"
}

wait_tree_done () {
  log "[wait] tree dense_tv finish $(date -Is)"
  while true; do
    if [ -f "$TREE_SRC/hf_epoch_2/config.json" ] || \
       [ -f "$TREE_SRC/hf_epoch_$((NUM_EPOCHS-1))/config.json" ]; then
      log "[wait] tree ckpt ready $(date -Is)"
      return 0
    fi
    # failed?
    if ! pgrep -af 'main_small_lm_tree_v2.py.*dense_tv' >/dev/null; then
      if [ -f "$TREE_SRC/hf_epoch_2/config.json" ]; then return 0; fi
      # still writing epoch metrics for ep2?
      if rg -q 'Epoch 2 train: 100%' "$ROOT/logs/aligned_rsd_trio/aligned_tree_eal_dense_tv_train.log" 2>/dev/null; then
        sleep 120
        continue
      fi
      log "[wait] tree process gone without hf_epoch_2 — check log"
      return 1
    fi
    sleep 120
  done
}

wait_chain_done () {
  log "[wait] chain_eal_kl finish $(date -Is)"
  while true; do
    if [ -f "$CKPT/chain_eal_kl/state_2/pytorch_model.bin" ] || \
       [ -f "$CKPT/chain_eal_kl/hf_epoch_2/config.json" ]; then
      log "[wait] chain ckpt ready $(date -Is)"
      return 0
    fi
    if ! pgrep -af 'main_small_lm.py.*chain_eal_kl|savedir.*/chain_eal_kl' >/dev/null; then
      # deepspeed cmdline may not include tag; check log exit
      if rg -q '\[train\] chain_eal_kl exit=0' "$LOG/orchestrator.log" 2>/dev/null; then
        return 0
      fi
      if [ -f "$CKPT/chain_eal_kl/state_2/pytorch_model.bin" ]; then return 0; fi
      sleep 60
      if ! pgrep -af 'main_small_lm.py' >/dev/null && \
         [ ! -f "$CKPT/chain_eal_kl/state_2/pytorch_model.bin" ]; then
        log "[wait] chain process gone without state_2"
        return 1
      fi
    fi
    sleep 120
  done
}

eval_one () {
  local TAG=$1 SAVE=$2 GPU=$3
  local DRAFT_CKPT OUT
  DRAFT_CKPT=$(find_hf_draft "$SAVE" | tail -n1 | tr -d '\r') || {
    log "[eval] $TAG: no draft ckpt in $SAVE"; return 1
  }
  DRAFT_CKPT=${DRAFT_CKPT%%$'\n'*}
  OUT=$CKPT/eval_tree_greedy_rsd
  log "[eval] $TAG draft=$DRAFT_CKPT gpu=$GPU greedy+rsd T=1 $(date -Is)"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" sdpo/eval_small_lm_tree.py \
    --base-model-path "$BASE" --draft-model-path "$DRAFT_CKPT" \
    --bench-name mt_bench,gsm8k,humaneval \
    --gamma 7 --top-k 4,3,2,1,1,1,1 --budget 128 \
    --max-new-tokens 256 --num-samples "$NUM_EVAL" --temperature 1.0 --seed 0 \
    --draft-mode argmax --verify-mode rsd --path-topk 4 \
    --tag "${TAG}_tree_greedy_rsd" --output-dir "$OUT" \
    > "$LOG/eval_${TAG}_tree_greedy_rsd.log" 2>&1
  log "[eval] $TAG exit=$? $(date -Is)"
}

eval_all () {
  wait_gpus_free "$EVAL_GPUS" 2500
  IFS=',' read -ra GS <<< "$EVAL_GPUS"
  eval_one tree_eal_kl "$CKPT/tree_eal_kl" "${GS[0]}" &
  eval_one chain_eal_kl "$CKPT/chain_eal_kl" "${GS[1]:-${GS[0]}}" &
  eval_one pure_kl "$CKPT/pure_kl" "${GS[2]:-${GS[0]}}" &
  wait
  "$PY" - <<'PY'
import json, glob
ckpt = "/mnt/ssd_ext/lls/cerebras_sd/checkpoints/user_fair_trio"
benches = ["mt_bench", "gsm8k", "humaneval"]
tags = ["tree_eal_kl", "chain_eal_kl", "pure_kl"]
print("=== user_fair_trio  tree + greedy draft + RSD sampling T=1 ===")
rows = []
for tag in tags:
    paths = sorted(glob.glob(f"{ckpt}/eval_tree_greedy_rsd/{tag}_tree_greedy_rsd*.json"))
    if not paths:
        print(f"{tag}: NA"); continue
    res = json.load(open(paths[-1])).get("results", {})
    vals = []
    for b in benches:
        v = res.get(b, {}).get("tree", {}).get("mean_alpha")
        print(f"  {tag} {b}: {v}")
        if isinstance(v, (int, float)):
            vals.append(v)
    avg = sum(vals) / len(vals) if vals else float("nan")
    print(f"{tag} avg: {avg:.4f}")
    rows.append((tag, avg))
print("--- ranking ---")
for tag, avg in sorted(rows, key=lambda x: -x[1]):
    print(f"  {avg:.4f}  {tag}")
PY
}

status () {
  echo "=== GPU ==="
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  echo "=== tree dense_tv ==="
  if pgrep -af 'main_small_lm_tree_v2.py.*dense_tv' >/dev/null; then echo RUNNING; else echo NOT_RUNNING; fi
  ls "$TREE_SRC" 2>/dev/null | head
  echo "=== chain_eal_kl ==="
  if pgrep -af 'main_small_lm.py' >/dev/null; then pgrep -af 'main_small_lm.py' | head -3; else echo NOT_RUNNING; fi
  ls "$CKPT/chain_eal_kl" 2>/dev/null | head
  echo "=== links ==="
  ls -la "$CKPT" 2>/dev/null | head
  tail -20 "$LOG/orchestrator.log" 2>/dev/null || true
}

case "$PHASE" in
  setup)
    setup_reused
    ;;
  train_chain)
    setup_reused
    train_chain_eal_kl
    ;;
  eval)
    setup_reused
    eval_all
    ;;
  all)
    setup_reused
    # Chain on free GPU in background of this script's wait loop
    train_chain_eal_kl &
    CHAIN_PID=$!
    wait_tree_done || { log "[all] tree failed"; wait $CHAIN_PID || true; exit 1; }
    wait $CHAIN_PID || { log "[all] chain failed"; exit 1; }
    wait_chain_done || true
    eval_all
    ;;
  status)
    status
    ;;
  *)
    echo "usage: $0 {all|setup|train_chain|eval|status}"
    exit 2
    ;;
esac
