#!/bin/bash
# 40k Tree EAL vs Chain after the predictor-anchor fix.
# Train loss = full-tree analytic RSD E[L]. Target verifies every drafted node.
# Eval stays top-k: greedy draft, EAGLE one-hot verify.
# T=1 target sampling uses --verify-mode eagle.
# Anchors are predictor indices t with loss_mask[t+1]==1.
#
#   bash sdpo/scripts/tree_eal/run_tree_rsd_shift_vs_chain_a6000.sh all
set -euo pipefail

REPO=${REPO:-/home/lls/workspace/Cerebras_SD}
ROOT=${ROOT:-/mnt/ssd_ext/lls/cerebras_sd}
PY=${PY:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/python}
DS=${DS:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/deepspeed}

BASE=${BASE:-$ROOT/models/qwen3-8b}
DRAFT=${DRAFT:-$ROOT/models/Qwen3-0.6B}
MIX=${MIX:-$ROOT/data/aligned_mix/mix_sg_gsm_he_mt_40k.jsonl}
VAL=${VAL:-$ROOT/data/mixed_val_80.jsonl}

CKPT=${CKPT:-$ROOT/checkpoints/tree_rsd_full_vs_chain}
LOG=${LOG:-$ROOT/logs/tree_rsd_full_vs_chain}
CHAIN_SRC=${CHAIN_SRC:-$ROOT/checkpoints/tree_slide_dense_vs_chain/chain_eal_kl}
CHAIN_EVAL_SRC=${CHAIN_EVAL_SRC:-$ROOT/checkpoints/tree_slide_frac_m50_vs_chain/eval_tree_greedy_rsd/chain_eal_kl_tree_greedy_rsd.json}

NUM_EPOCHS=${NUM_EPOCHS:-3}
MAX_LEN=${MAX_LEN:-2048}
LR=${LR:-1e-6}
SEED=${SEED:-0}
NUM_EVAL=${NUM_EVAL:-40}
TREE_KL=${TREE_KL:-0.1}
EAL_AUX=${EAL_AUX:-1.0}
TREE_GPUS=${TREE_GPUS:-0,1,2,3}
EVAL_GPUS=${EVAL_GPUS:-0,1}
TREE_MASTER_PORT=${TREE_MASTER_PORT:-32150}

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

find_hf_draft () {
  local SAVE=$1 best="" d n best_n=-1
  for d in "$SAVE"/hf_epoch_*; do
    [ -d "$d" ] && [ -f "$d/config.json" ] || continue
    n=${d##*_epoch_}; n=${n%%[^0-9]*}
    [ -n "$n" ] || continue
    if [ "$n" -gt "$best_n" ]; then best_n=$n; best=$d; fi
  done
  [ -n "$best" ] && echo "$best" && return 0
  return 1
}

setup () {
  mkdir -p "$CKPT"
  cat > "$CKPT/SETTINGS.md" <<EOF
# tree_rsd_shift_vs_chain
- draft=$DRAFT target=$BASE mix=$MIX
- Anchor: predictor t with loss_mask[t+1]==1
- Tree: sample_rsd objective=rsd, greedy draft
  top_k=4,3,2,1,1,1,1 train tree=full 136 nodes
  eval path_topk=4 anchor_kl=$TREE_KL eal_aux=$EAL_AUX
  tree_budget=0, n_anchors=1, gamma=7, T=1
- Chain: reuse tree_slide_dense_vs_chain/chain_eal_kl
- Eval: draft=argmax, target sampling T=1, verify=eagle (one-hot q)
  path-topk=4 budget=128 benches=mt_bench,gsm8k,humaneval,math500,mbpp
- Early-stop: off; eval last epoch
- Train EAL is the full tree. Eval still keeps path-topk 4.
EOF
  log "[setup] CKPT=$CKPT objective=rsd anchors=loss_mask[t+1]"
  if [ -d "$CHAIN_SRC" ]; then
    ln -sfn "$CHAIN_SRC" "$CKPT/chain_eal_kl"
    log "[link] chain_eal_kl -> $CHAIN_SRC"
  fi
  if [ -f "$CHAIN_EVAL_SRC" ]; then
    cp -n "$CHAIN_EVAL_SRC" "$CKPT/eval_tree_greedy_rsd/chain_eal_kl_tree_greedy_rsd.json"
    log "[link] reused chain tree eval $CHAIN_EVAL_SRC"
  fi
}

train_tree () {
  local TAG=tree_rsd_shift
  local SAVE=$CKPT/$TAG
  if [ -f "$SAVE/hf_epoch_$((NUM_EPOCHS-1))/config.json" ]; then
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
  log "[train] $TAG full-tree RSD greedy KL=$TREE_KL gpus=$TREE_GPUS $(date -Is)"
  local rc=0
  "$DS" --master_port "$TREE_MASTER_PORT" --include "localhost:$TREE_GPUS" \
    sdpo/main_small_lm_tree_v2.py \
    --basepath "$BASE" --draftpath "$DRAFT" \
    --trainpath "$MIX" --testpath "$VAL" \
    --deepspeed_config "$DS_CFG" --savedir "$SAVE" \
    --top_k_per_depth 4,3,2,1,1,1,1 --tree_budget 0 \
    --eal_mode sample_rsd --sample_rsd_objective rsd \
    --tree_draft_mode greedy --path_topk 4 \
    --temperature 1.0 \
    --anchor_kl_coef "$TREE_KL" --eal_aux_coef "$EAL_AUX" \
    --n_anchors 1 --gamma 7 \
    --lr "$LR" --max_len "$MAX_LEN" --num_epochs "$NUM_EPOCHS" \
    --seed "$SEED" \
    > "$LOG/${TAG}_train.log" 2>&1 || rc=$?
  log "[train] $TAG exit=$rc $(date -Is)"
  return "$rc"
}

eval_one () {
  local TAG=$1
  local GPU=$2
  local SAVE=$CKPT/$TAG
  if [ -f "$CKPT/eval_tree_greedy_rsd/${TAG}_tree_greedy_rsd.json" ]; then
    log "[eval] skip $TAG (have json)"; return 0
  fi
  local DRAFT_CKPT
  DRAFT_CKPT=$(find_hf_draft "$SAVE") || {
    log "[eval] no ckpt for $TAG"; return 1
  }
  log "[eval] $TAG <- $DRAFT_CKPT gpu=$GPU greedy+rsd $(date -Is)"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -u sdpo/eval_small_lm_tree.py \
    --base-model-path "$BASE" --draft-model-path "$DRAFT_CKPT" \
    --bench-name mt_bench,gsm8k,humaneval,math500,mbpp --data-dir "$REPO/data" \
    --gamma 7 --top-k 4,3,2,1,1,1,1 --budget 128 --path-topk 4 \
    --max-new-tokens 256 --num-samples "$NUM_EVAL" --temperature 1.0 --seed 0 \
    --draft-mode argmax --verify-mode eagle \
    --tag "${TAG}_tree_greedy_rsd" --output-dir "$CKPT/eval_tree_greedy_rsd" \
    > "$LOG/eval_${TAG}.log" 2>&1
  log "[eval] $TAG exit=$? $(date -Is)"
}

summarize () {
  "$PY" - "$CKPT" <<'PY'
import glob, json, os, sys
ckpt = sys.argv[1]
benches = ["mt_bench", "gsm8k", "humaneval"]
tags = ["tree_rsd_shift", "chain_eal_kl"]
print("=== tree_rsd_shift_vs_chain | greedy draft + RSD ===")
rows = {}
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
    rows[tag] = avg
if "tree_rsd_shift" in rows and "chain_eal_kl" in rows:
    gap = rows["tree_rsd_shift"] - rows["chain_eal_kl"]
    print(f"Tree - Chain = {gap:+.4f}  [{'PASS' if gap > 0 else 'FAIL'}]")
PY
}

status () {
  echo "=== GPU ==="
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  f="$LOG/tree_rsd_shift_train.log"
  [ -f "$f" ] && tr '\r' '\n' < "$f" | grep -E 'step [0-9]+ epoch|epoch [0-9]+ \|' | tail -n 8
  summarize || true
}

case "$PHASE" in
  setup) setup ;;
  train_tree) setup; train_tree ;;
  eval)
    setup
    wait_gpus_free "$EVAL_GPUS" 2500
    IFS=',' read -ra EG <<< "$EVAL_GPUS"
    eval_one tree_rsd_shift "${EG[0]}"
    eval_one chain_eal_kl "${EG[1]:-${EG[0]}}"
    summarize
    ;;
  status) status ;;
  all)
    setup
    train_tree
    wait_gpus_free "$EVAL_GPUS" 2500
    IFS=',' read -ra EG <<< "$EVAL_GPUS"
    eval_one tree_rsd_shift "${EG[0]}"
    eval_one chain_eal_kl "${EG[1]:-${EG[0]}}"
    summarize
    ;;
  *)
    echo "usage: $0 {all|setup|train_tree|eval|status}"
    exit 2
    ;;
esac
