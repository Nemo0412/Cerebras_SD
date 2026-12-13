#!/bin/bash
# Large-scale Tree EAL (slide_dense+greedy, KL=0.1) vs Chain EAL on 40k mix.
#
# Tree (64-overfit gate PASS +0.073 vs Chain):
#   sample_rsd + slide_dense λ=1 + greedy + KL(0.1)
#   Sibling-Aware: a=min(1,u[x]/q[x]), reach*=(1-a), + λ·(β-α) undrafted.
#
# Chain (matched KL:EAL ratio):
#   al_tv + KL with sigmoid_coef=10  (≈ 0.1:1, same as Tree)
#   May reuse user_fair_trio/chain_eal_kl if present (same sigmoid=10).
#
# Eval (both):
#   greedy draft + RSD verify T=1, γ=7, top-k 4,3,2,1,1,1,1, budget 128, path-topk 4
#
# Gate first:
#   bash sdpo/scripts/tree_eal/run_overfit_formula_variants.sh all
#
# Usage:
#   bash sdpo/scripts/tree_eal/run_tree_slide_dense_vs_chain_a6000.sh all
#   bash sdpo/scripts/tree_eal/run_tree_slide_dense_vs_chain_a6000.sh train_tree
#   bash sdpo/scripts/tree_eal/run_tree_slide_dense_vs_chain_a6000.sh train_chain
#   bash sdpo/scripts/tree_eal/run_tree_slide_dense_vs_chain_a6000.sh eval
#   bash sdpo/scripts/tree_eal/run_tree_slide_dense_vs_chain_a6000.sh status
set -euo pipefail

REPO=${REPO:-/home/lls/workspace/Cerebras_SD}
ROOT=${ROOT:-/mnt/ssd_ext/lls/cerebras_sd}
PY=${PY:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/python}
DS=${DS:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/deepspeed}

BASE=${BASE:-$ROOT/models/qwen3-8b}
DRAFT=${DRAFT:-$ROOT/models/Qwen3-0.6B}
MIX=${MIX:-$ROOT/data/aligned_mix/mix_sg_gsm_he_mt_40k.jsonl}
VAL=${VAL:-$ROOT/data/mixed_val_80.jsonl}

CKPT=$ROOT/checkpoints/tree_slide_dense_vs_chain
LOG=$ROOT/logs/tree_slide_dense_vs_chain
CHAIN_SRC=${CHAIN_SRC:-$ROOT/checkpoints/user_fair_trio/chain_eal_kl}

NUM_EPOCHS=${NUM_EPOCHS:-3}
MAX_LEN=${MAX_LEN:-2048}
LR=${LR:-1e-6}
SEED=${SEED:-0}
NUM_EVAL=${NUM_EVAL:-40}
# Tree KL weight; Chain sigmoid ≈ 1/TREE_KL for matched KL:EAL ratio.
TREE_KL=${TREE_KL:-0.1}
EAL_AUX=${EAL_AUX:-1.0}
CHAIN_SIGMOID=${CHAIN_SIGMOID:-10.0}
# Default 4 GPUs for Tree when Chain is already linked/skipped.
TREE_GPUS=${TREE_GPUS:-0,1,2,3}
CHAIN_GPU=${CHAIN_GPU:-3}
EVAL_GPUS=${EVAL_GPUS:-0,1}
# Early-stop if train analytic AL collapses (caught RSD anti-sampling too late).
EARLY_AL_WINDOW=${EARLY_AL_WINDOW:-500}
EARLY_AL_DELTA=${EARLY_AL_DELTA:-0.15}
EARLY_AL_PATIENCE=${EARLY_AL_PATIENCE:-3}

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

make_ds_tree () {
  local OUT=$1 NGPU=$2 NTRAIN=$3
  "$PY" - "$OUT" "$NGPU" "$NTRAIN" "$NUM_EPOCHS" <<'PY'
import json, sys, math, os
out, ngpu, ntrain, nepoch = sys.argv[1:5]
ngpu, ntrain, nepoch = int(ngpu), int(ntrain), int(nepoch)
# Target effective batch ≈ 8: 4→accum2, 3→accum3, 2→accum4, 1→accum8
base = ("sdpo/scripts/tree_eal/ds_zero2_a100_4gpu.json" if ngpu >= 4
        else "sdpo/scripts/tree_eal/ds_zero2_a100_2gpu.json" if ngpu >= 2
        else "sdpo/scripts/tree_eal/ds_zero2_a100_1gpu.json")
cfg = json.load(open(base))
cfg["train_micro_batch_size_per_gpu"] = 1
accum = max(1, int(round(8 / max(ngpu, 1))))
cfg["gradient_accumulation_steps"] = accum
cfg["gradient_clipping"] = 1.0
eff = 1 * accum * ngpu
opt_steps = max(100, math.ceil(ntrain / eff) * nepoch)
cfg["scheduler"]["params"]["warmup_max_lr"] = float(os.environ.get("LR", "1e-6"))
cfg["scheduler"]["params"]["warmup_num_steps"] = min(200, max(50, opt_steps // 20))
cfg["scheduler"]["params"]["total_num_steps"] = opt_steps + 10
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
json.dump(cfg, open(out, "w"), indent=2)
print(f"wrote {out} ngpu={ngpu} accum={accum} eff={eff} steps={opt_steps}")
PY
}

make_ds_chain () {
  local OUT=$1 NGPU=$2 NTRAIN=$3
  "$PY" - "$OUT" "$NGPU" "$NTRAIN" "$NUM_EPOCHS" <<'PY'
import json, sys, math, os
out, ngpu, ntrain, nepoch = sys.argv[1:5]
ngpu, ntrain, nepoch = int(ngpu), int(ntrain), int(nepoch)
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
  local SAVE=$1 best="" d n best_n=-1
  for d in "$SAVE"/hf_epoch_*; do
    [ -d "$d" ] && [ -f "$d/config.json" ] || continue
    n=${d##*_epoch_}; n=${n%%[^0-9]*}
    [ -n "$n" ] || continue
    if [ "$n" -gt "$best_n" ]; then best_n=$n; best=$d; fi
  done
  [ -n "$best" ] && echo "$best" && return 0
  if [ -d "$SAVE/hf_best_al" ] && [ -f "$SAVE/hf_best_al/config.json" ]; then
    echo "$SAVE/hf_best_al"; return 0
  fi
  best=""; best_n=-1
  for d in "$SAVE"/state_[0-9]*; do
    case "$d" in *_stripped) continue ;; esac
    [ -d "$d" ] && { [ -f "$d/config.json" ] || [ -f "$d/pytorch_model.bin" ]; } || continue
    n=${d##*_}; n=${n%%[^0-9]*}
    [ -n "$n" ] || continue
    if [ "$n" -gt "$best_n" ]; then best_n=$n; best=$d; fi
  done
  if [ -n "$best" ] && [ -f "$best/pytorch_model.bin" ] && [ ! -f "$best/model.safetensors" ]; then
    strip_chain "$best" "${best}_stripped"
    echo "${best}_stripped"; return 0
  fi
  [ -n "$best" ] && echo "$best" && return 0
  return 1
}

setup () {
  mkdir -p "$CKPT"
  cat > "$CKPT/SETTINGS.md" <<EOF
# tree_slide_dense_vs_chain
- draft=$DRAFT target=$BASE mix=$MIX
- Tree: sample_rsd + slide_dense λ=1 + greedy
  top_k=4,3,2,1,1,1,1 path_topk=4 anchor_kl=$TREE_KL eal_aux=$EAL_AUX
  Sibling-Aware a/(1-a) + undrafted (β-α); 64-overfit gate +0.073
- Chain: al_tv + KL, sigmoid_coef=$CHAIN_SIGMOID (≈ ${TREE_KL}:1), gamma=7
- Eval: draft=argmax verify=rsd path-topk=4 budget=128 T=1
- Early-stop: window=$EARLY_AL_WINDOW delta=$EARLY_AL_DELTA patience=$EARLY_AL_PATIENCE
- Gate: run_overfit_formula_variants.sh (slide_dense PASS)
EOF
  log "[setup] CKPT=$CKPT slide_dense λ=1 TREE_KL=$TREE_KL CHAIN_SIGMOID=$CHAIN_SIGMOID"
  if [ -d "$CHAIN_SRC" ] && { [ -f "$CHAIN_SRC/state_2/pytorch_model.bin" ] ||        [ -f "$CHAIN_SRC/hf_epoch_2/config.json" ]; }; then
    if [ ! -e "$CKPT/chain_eal_kl" ]; then
      ln -s "$CHAIN_SRC" "$CKPT/chain_eal_kl"
      log "[link] chain_eal_kl -> $CHAIN_SRC"
    fi
  fi
}

train_chain () {
  local TAG=chain_eal_kl
  local SAVE=$CKPT/$TAG
  if [ -f "$SAVE/state_2/pytorch_model.bin" ] || [ -f "$SAVE/hf_epoch_2/config.json" ] || \
     [ -f "$SAVE/state_$((NUM_EPOCHS-1))/pytorch_model.bin" ]; then
    log "[train] skip $TAG (finished)"; return 0
  fi
  [ -f "$MIX" ] || { echo "MISSING $MIX"; exit 1; }
  wait_gpus_free "$CHAIN_GPU" 2500
  rm -rf "$SAVE"; mkdir -p "$SAVE"
  local NTRAIN DS_CFG
  NTRAIN=$(wc -l < "$MIX")
  DS_CFG=$SAVE/ds_train.json
  make_ds_chain "$DS_CFG" 1 "$NTRAIN"
  log "[train] $TAG Chain al_tv+KL sigmoid=$CHAIN_SIGMOID gpu=$CHAIN_GPU $(date -Is)"
  local rc=0
  "$DS" --master_port 31821 --include "localhost:$CHAIN_GPU" \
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

train_tree () {
  local TAG=tree_slide_dense
  local SAVE=$CKPT/$TAG
  if [ -f "$SAVE/hf_epoch_$((NUM_EPOCHS-1))/config.json" ] || \
     [ -f "$SAVE/hf_epoch_2/config.json" ]; then
    log "[train] skip $TAG (finished)"; return 0
  fi
  [ -f "$MIX" ] || { echo "MISSING $MIX"; exit 1; }
  wait_gpus_free "$TREE_GPUS" 2500
  rm -rf "$SAVE"; mkdir -p "$SAVE"
  local NTRAIN DS_CFG NGPU
  NTRAIN=$(wc -l < "$MIX")
  IFS=',' read -ra IDS <<< "$TREE_GPUS"
  NGPU=${#IDS[@]}
  DS_CFG=$SAVE/ds_train.json
  make_ds_tree "$DS_CFG" "$NGPU" "$NTRAIN"
  log "[train] $TAG slide_dense λ=1 +greedy KL=$TREE_KL gpus=$TREE_GPUS $(date -Is)"
  local rc=0
  "$DS" --master_port 31822 --include "localhost:$TREE_GPUS" \
    sdpo/main_small_lm_tree_v2.py \
    --basepath "$BASE" --draftpath "$DRAFT" \
    --trainpath "$MIX" --testpath "$VAL" \
    --deepspeed_config "$DS_CFG" --savedir "$SAVE" \
    --top_k_per_depth 4,3,2,1,1,1,1 --tree_budget 0 \
    --eal_mode sample_rsd --sample_rsd_objective slide_dense \
    --sample_rsd_dense_coef 1.0 \
    --tree_draft_mode greedy --path_topk 4 \
    --temperature 1.0 \
    --anchor_kl_coef "$TREE_KL" --eal_aux_coef "$EAL_AUX" \
    --n_anchors 1 --gamma 7 \
    --early_stop_al_window "$EARLY_AL_WINDOW" \
    --early_stop_al_delta "$EARLY_AL_DELTA" \
    --early_stop_al_patience "$EARLY_AL_PATIENCE" \
    --lr "$LR" --max_len "$MAX_LEN" --num_epochs "$NUM_EPOCHS" \
    --seed "$SEED" \
    > "$LOG/${TAG}_train.log" 2>&1 || rc=$?
  log "[train] $TAG exit=$rc $(date -Is)"
  return "$rc"
}

eval_one () {
  local TAG=$1 GPU=$2
  local SAVE=$CKPT/$TAG
  local DRAFT_CKPT OUT
  DRAFT_CKPT=$(find_hf_draft "$SAVE") || {
    log "[eval] no ckpt for $TAG"; return 1
  }
  OUT=$CKPT/eval_tree_greedy_rsd
  mkdir -p "$OUT"
  log "[eval] $TAG <- $DRAFT_CKPT gpu=$GPU greedy+rsd $(date -Is)"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -u sdpo/eval_small_lm_tree.py \
    --base-model-path "$BASE" --draft-model-path "$DRAFT_CKPT" \
    --bench-name mt_bench,gsm8k,humaneval \
    --gamma 7 --top-k 4,3,2,1,1,1,1 --budget 128 --path-topk 4 \
    --max-new-tokens 256 --num-samples "$NUM_EVAL" --temperature 1.0 --seed 0 \
    --draft-mode argmax --verify-mode rsd \
    --tag "${TAG}_tree_greedy_rsd" --output-dir "$OUT" \
    > "$LOG/eval_${TAG}.log" 2>&1
  log "[eval] $TAG exit=$? $(date -Is)"
}

summarize () {
  "$PY" - "$CKPT" <<'PY'
import glob, json, os, sys
ckpt = sys.argv[1]
benches = ["mt_bench", "gsm8k", "humaneval"]
tags = ["tree_slide_dense", "chain_eal_kl"]
print("=== tree_slide_dense_vs_chain | greedy draft + RSD ===")
rows = []
for tag in tags:
    paths = sorted(glob.glob(f"{ckpt}/eval_tree_greedy_rsd/{tag}_tree_greedy_rsd*.json"))
    if not paths:
        print(f"{tag}: no eval"); continue
    res = json.load(open(paths[-1])).get("results", {})
    vals = []
    for b in benches:
        v = (res.get(b) or {}).get("tree", {}).get("mean_alpha")
        print(f"  {tag} {b}: {v}")
        if isinstance(v, (int, float)):
            vals.append(float(v))
    avg = sum(vals) / len(vals) if vals else float("nan")
    print(f"{tag} avg: {avg:.4f}  ({os.path.basename(paths[-1])})")
    rows.append((tag, avg))
print("--- ranking ---")
for tag, avg in sorted(rows, key=lambda x: -x[1]):
    print(f"  {avg:.4f}  {tag}")
if len(rows) == 2:
    d = {t: a for t, a in rows}
    gap = d.get("tree_slide_dense", 0) - d.get("chain_eal_kl", 0)
    print(f"Tree - Chain = {gap:+.4f}")
PY
}

status () {
  echo "=== GPU ==="
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  echo "=== procs ==="
  ps -ef | grep -E 'main_small_lm|tree_slide_dense' | grep -v grep || true
  echo "=== ckpts ==="
  ls -la "$CKPT" 2>/dev/null || true
  for t in tree_slide_dense chain_eal_kl; do
    f="$LOG/${t}_train.log"
    [ -f "$f" ] && { echo "--- $t ---"; tr '\r' '\n' < "$f" | grep -E 'epoch [0-9]+ \| total|analytic_E|Saved HF|early-stop' | tail -n 10; }
  done
  summarize || true
}

case "$PHASE" in
  setup) setup ;;
  train_tree) setup; train_tree ;;
  train_chain) setup; train_chain ;;
  eval)
    setup
    wait_gpus_free "$EVAL_GPUS" 2500
    IFS=',' read -ra EG <<< "$EVAL_GPUS"
    eval_one tree_slide_dense "${EG[0]}" &
    eval_one chain_eal_kl "${EG[1]:-${EG[0]}}" &
    wait
    summarize
    ;;
  status) status ;;
  all)
    setup
    train_tree &
    TPID=$!
    train_chain &
    CPID=$!
    wait $TPID; TRC=$?
    wait $CPID; CRC=$?
    if [ "$TRC" != 0 ] || [ "$CRC" != 0 ]; then
      log "[all] train failed tree=$TRC chain=$CRC"; exit 1
    fi
    wait_gpus_free "$EVAL_GPUS" 2500
    IFS=',' read -ra EG <<< "$EVAL_GPUS"
    eval_one tree_slide_dense "${EG[0]}" &
    eval_one chain_eal_kl "${EG[1]:-${EG[0]}}" &
    wait
    summarize
    ;;
  *)
    echo "usage: $0 {all|setup|train_tree|train_chain|eval|status}"
    exit 2
    ;;
esac
