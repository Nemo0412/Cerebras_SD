#!/bin/bash
# Small-sample retry: raise path-EAL variance coefficient from 1 to 4
# and check whether tree AL / path AL improves.
set -euo pipefail

REPO=${REPO:-/home/lls/workspace/Cerebras_SD}
ROOT=${ROOT:-/mnt/ssd_ext/lls/cerebras_sd}
PY=${PY:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/python}
DS=${DS:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/deepspeed}

BASE=${BASE:-$ROOT/models/qwen3-8b}
DRAFT=${DRAFT:-$ROOT/models/Qwen3-0.6B}
MIX=${MIX:-$ROOT/data/aligned_mix/mix_overfit_64.jsonl}
VAL=${VAL:-$ROOT/data/mixed_val_80.jsonl}

N_TRAIN=64; MAX_LEN=1024; NUM_EPOCHS=12; LR=5e-6; SEED=0
TREE_KL=0.1; EAL_AUX=1.0
VAR_COEF=${VAR_COEF:-4.0}
GPU=${GPU:-0}
NUM_EVAL=${NUM_EVAL:-24}

CKPT=$ROOT/checkpoints/overfit_path_var_c4_g3k2
LOG=$ROOT/logs/overfit_path_var_c4_g3k2

export HF_HOME=${HF_HOME:-$ROOT/hf} WANDB_MODE=offline WANDB_DIR=$LOG/wandb
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CEREBRAS_SD_REPO=$REPO LR

mkdir -p "$CKPT" "$LOG" "$WANDB_DIR"
cd "$REPO"
PHASE=${1:-all}
log() { echo "$*" | tee -a "$LOG/orchestrator.log"; }

make_ds () {
  "$PY" - "$1" "$N_TRAIN" "$NUM_EPOCHS" <<'PY'
import json,sys,math,os
out,ntrain,nepoch=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
cfg=json.load(open("sdpo/scripts/tree_eal/ds_zero2_a100_1gpu.json"))
cfg["train_micro_batch_size_per_gpu"]=1
cfg["gradient_accumulation_steps"]=4
cfg["gradient_clipping"]=1.0
eff=4; steps=max(50,math.ceil(ntrain/eff)*nepoch)
cfg["scheduler"]["params"]["warmup_max_lr"]=float(os.environ.get("LR","5e-6"))
cfg["scheduler"]["params"]["warmup_num_steps"]=min(30,max(5,steps//10))
cfg["scheduler"]["params"]["total_num_steps"]=steps+5
os.makedirs(os.path.dirname(out) or ".",exist_ok=True)
json.dump(cfg,open(out,"w"),indent=2); print("wrote",out,"steps",steps)
PY
}

measure () {
  local TAG=$1 DRAFT_CKPT=$2
  local OUT=$CKPT/${TAG}_path_al.json
  if [ -f "$OUT" ]; then log "[measure] skip $TAG"; return 0; fi
  log "[measure] $TAG <- $DRAFT_CKPT"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -u sdpo/scripts/tree_eal/measure_path_al.py \
    --base "$BASE" --draft "$DRAFT_CKPT" --data "$MIX" \
    --out "$OUT" --tag "$TAG" \
    --max-len "$MAX_LEN" --gamma 3 --top-k 2,2,1 --path-topk 4 \
    --n-anchors 4 --seed "$SEED" --temperature 1.0 \
    > "$LOG/measure_${TAG}.log" 2>&1
  log "[measure] $TAG exit=$?"
}

train_tree () {
  local TAG=tree_rsd_var_c4
  local SAVE=$CKPT/$TAG
  if [ -f "$SAVE/hf_epoch_$((NUM_EPOCHS-1))/config.json" ]; then log "[train] skip $TAG"; return 0; fi
  rm -rf "$SAVE"; mkdir -p "$SAVE"; make_ds "$SAVE/ds_train.json"
  log "[train] $TAG var_coef=$VAR_COEF gpu=$GPU $(date -Is)"
  "$DS" --master_port 32164 --include "localhost:$GPU" \
    sdpo/main_small_lm_tree_v2.py \
    --basepath "$BASE" --draftpath "$DRAFT" \
    --trainpath "$MIX" --testpath "$VAL" \
    --deepspeed_config "$SAVE/ds_train.json" --savedir "$SAVE" \
    --top_k_per_depth 2,2,1 --tree_budget 0 \
    --eal_mode sample_rsd --sample_rsd_objective rsd \
    --path_eal_var_coef "$VAR_COEF" \
    --tree_draft_mode greedy --path_topk 4 --temperature 1.0 \
    --anchor_kl_coef "$TREE_KL" --eal_aux_coef "$EAL_AUX" \
    --n_anchors 1 --gamma 3 \
    --lr "$LR" --max_len "$MAX_LEN" --num_epochs "$NUM_EPOCHS" --seed "$SEED" \
    > "$LOG/${TAG}_train.log" 2>&1
  log "[train] $TAG exit=$?"
}

eval_tree () {
  local TAG=$1 DRAFT_CKPT=$2
  local OUTDIR=$CKPT/eval_tree_greedy_rsd
  if [ -f "$OUTDIR/${TAG}_tree_greedy_rsd.json" ]; then log "[eval] skip $TAG"; return 0; fi
  log "[eval] $TAG <- $DRAFT_CKPT"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -u sdpo/eval_small_lm_tree.py \
    --base-model-path "$BASE" --draft-model-path "$DRAFT_CKPT" \
    --bench-name mt_bench,gsm8k --gamma 3 --top-k 2,2,1 --budget 10 --path-topk 4 \
    --max-new-tokens 128 --num-samples "$NUM_EVAL" --temperature 1.0 --seed 0 \
    --draft-mode argmax --verify-mode rsd \
    --tag "${TAG}_tree_greedy_rsd" --output-dir "$OUTDIR" \
    > "$LOG/eval_${TAG}.log" 2>&1
  log "[eval] $TAG exit=$?"
}

summarize () {
  "$PY" - "$CKPT" <<'PY'
import glob, json, os, sys
ckpt = sys.argv[1]
before = json.load(open(os.path.join(ckpt, "before_path_al.json")))
after = json.load(open(os.path.join(ckpt, "after_path_al.json")))
print("=== path EAL variance coef=4 | 64-overfit | greedy RSD path_topk=4 ===")
print(f"{'':12} {'before':>8} {'after':>8} {'delta':>8}")
keys = ["tree_eal", "path_eal_var", "path_al_var", "path_eal_std"]
for i in range(1, 5):
    keys += [f"path{i}_eal", f"path{i}_al"]
for k in keys:
    if k not in before or k not in after:
        continue
    b, a = before[k], after[k]
    print(f"{k:12} {b:8.4f} {a:8.4f} {a-b:+8.4f}")

def avg_alpha(path):
    if not os.path.isfile(path):
        return None
    res = json.load(open(path)).get("results", {})
    alphas = [(b, float((v.get("tree") or {}).get("mean_alpha")))
              for b, v in res.items()
              if isinstance(v, dict) and (v.get("tree") or {}).get("mean_alpha") is not None]
    if not alphas:
        return None
    return sum(a for _, a in alphas) / len(alphas), alphas

print("--- eval mean_alpha greedy+RSD ---")
refs = [
    ("chain", "/mnt/ssd_ext/lls/cerebras_sd/checkpoints/overfit_rsd_shift_g3k2/eval_tree_greedy_rsd/chain_al_tv_tree_greedy_rsd.json"),
    ("tree_var0", "/mnt/ssd_ext/lls/cerebras_sd/checkpoints/overfit_rsd_shift_g3k2/eval_tree_greedy_rsd/tree_rsd_shift_tree_greedy_rsd.json"),
    ("tree_var1", os.path.join(ckpt, "eval_tree_greedy_rsd", "tree_rsd_var1_tree_greedy_rsd.json")),
    ("tree_var4", os.path.join(ckpt, "eval_tree_greedy_rsd", "tree_rsd_var4_tree_greedy_rsd.json")),
]
for name, path in refs:
    got = avg_alpha(path)
    if got is None:
        print(f"{name}: missing {path}")
        continue
    avg, alphas = got
    print(f"{name}: avg={avg:.3f}  " + ", ".join(f"{b}={a:.3f}" for b, a in alphas))
PY
}

case "$PHASE" in
  before) measure before "$DRAFT" ;;
  train) train_tree ;;
  after) measure after "$CKPT/tree_rsd_var_c4/hf_epoch_$((NUM_EPOCHS-1))" ;;
  eval)
    eval_tree tree_rsd_var4 "$CKPT/tree_rsd_var_c4/hf_epoch_$((NUM_EPOCHS-1))"
    eval_tree tree_rsd_var1 "$ROOT/checkpoints/overfit_path_var_g3k2/tree_rsd_var/hf_epoch_$((NUM_EPOCHS-1))"
    ;;
  summarize) summarize ;;
  all)
    log "[setup] path variance coef=$VAR_COEF"
    measure before "$DRAFT"
    train_tree
    measure after "$CKPT/tree_rsd_var_c4/hf_epoch_$((NUM_EPOCHS-1))"
    eval_tree tree_rsd_var4 "$CKPT/tree_rsd_var_c4/hf_epoch_$((NUM_EPOCHS-1))"
    eval_tree tree_rsd_var1 "$ROOT/checkpoints/overfit_path_var_g3k2/tree_rsd_var/hf_epoch_$((NUM_EPOCHS-1))"
    summarize | tee -a "$LOG/orchestrator.log"
    ;;
  *) echo "usage: $0 {all|before|train|after|eval|summarize}"; exit 2 ;;
esac
