#!/bin/bash
# 64-overfit gate after the predictor-anchor fix.
# Anchors are positions t with loss_mask[t+1]==1, the same shift as Chain
# and as decode (pending token t predicts the first drafted token).
# Train loss is analytic RSD E[L], greedy draft, path_topk=4, T=1.
# PASS if Tree greedy+RSD mean_alpha > Chain.
set -euo pipefail

REPO=${REPO:-/home/lls/workspace/Cerebras_SD}
ROOT=${ROOT:-/mnt/ssd_ext/lls/cerebras_sd}
PY=${PY:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/python}
DS=${DS:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/deepspeed}

BASE=${BASE:-$ROOT/models/qwen3-8b}
DRAFT=${DRAFT:-$ROOT/models/Qwen3-0.6B}
MIX=${MIX:-$ROOT/data/aligned_mix/mix_overfit_64.jsonl}
VAL=${VAL:-$ROOT/data/mixed_val_80.jsonl}

N_TRAIN=64; MAX_LEN=1024; NUM_EPOCHS=12; LR=5e-6; SEED=0; NUM_EVAL=24
TREE_KL=0.1; EAL_AUX=1.0
GPU_TREE=${GPU_TREE:-0}
GPU_EVAL=${GPU_EVAL:-0}

CKPT=$ROOT/checkpoints/overfit_rsd_shift_g3k2
LOG=$ROOT/logs/overfit_rsd_shift_g3k2
CHAIN_SRC=${CHAIN_SRC:-$ROOT/checkpoints/overfit_formula_variants_g3k2/chain_al_tv}
CHAIN_EVAL_SRC=${CHAIN_EVAL_SRC:-$ROOT/checkpoints/overfit_formula_variants_g3k2/eval_tree_greedy_rsd/chain_al_tv_tree_greedy_rsd.json}

export HF_HOME=${HF_HOME:-$ROOT/hf} WANDB_MODE=offline WANDB_DIR=$LOG/wandb
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CEREBRAS_SD_REPO=$REPO LR

mkdir -p "$CKPT" "$LOG" "$WANDB_DIR" "$CKPT/eval_tree_greedy_rsd"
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

find_hf_draft () {
  local SAVE=$1 best="" d n best_n=-1
  for d in "$SAVE"/hf_epoch_*; do
    [ -d "$d" ] && [ -f "$d/config.json" ] || continue
    n=${d##*_epoch_}; n=${n%%[^0-9]*}; [ -n "$n" ] || continue
    [ "$n" -gt "$best_n" ] && best_n=$n && best=$d
  done
  [ -n "$best" ] && echo "$best" && return 0
  return 1
}

setup () {
  cat > "$CKPT/SETTINGS.md" <<EOF
# overfit_rsd_shift_g3k2
- Anchor: predictor t with loss_mask[t+1]==1 (Chain / decode shift)
- Tree: sample_rsd objective=rsd, greedy draft, path_topk=4, T=1
- KL=0.1 EAL=1.0 n_anchors=1 gamma=3 k=2,2,1
- Eval: draft=argmax verify=rsd path-topk=4 budget=10 T=1
- Chain baseline reused from overfit_formula_variants_g3k2
EOF
  log "[setup] tree_rsd_shift objective=rsd anchors=loss_mask[t+1]"
}

link_chain () {
  local SAVE=$CKPT/chain_al_tv
  if [ -d "$SAVE/state_11" ] || [ -f "$SAVE/state_11_stripped/config.json" ] || [ -L "$SAVE" ]; then
    log "[train] skip chain_al_tv"; return 0
  fi
  ln -sfn "$CHAIN_SRC" "$SAVE"
  if [ -f "$CHAIN_EVAL_SRC" ]; then
    cp -n "$CHAIN_EVAL_SRC" "$CKPT/eval_tree_greedy_rsd/chain_al_tv_tree_greedy_rsd.json"
  fi
  log "[train] link chain_al_tv -> $CHAIN_SRC"
}

train_tree () {
  local TAG=tree_rsd_shift
  local SAVE=$CKPT/$TAG
  if [ -f "$SAVE/hf_epoch_$((NUM_EPOCHS-1))/config.json" ]; then log "[train] skip $TAG"; return 0; fi
  rm -rf "$SAVE"; mkdir -p "$SAVE"; make_ds "$SAVE/ds_train.json"
  log "[train] $TAG gpu=$GPU_TREE $(date -Is)"
  "$DS" --master_port 32140 --include "localhost:$GPU_TREE" \
    sdpo/main_small_lm_tree_v2.py \
    --basepath "$BASE" --draftpath "$DRAFT" \
    --trainpath "$MIX" --testpath "$VAL" \
    --deepspeed_config "$SAVE/ds_train.json" --savedir "$SAVE" \
    --top_k_per_depth 2,2,1 --tree_budget 0 \
    --eal_mode sample_rsd --sample_rsd_objective rsd \
    --tree_draft_mode greedy --path_topk 4 --temperature 1.0 \
    --anchor_kl_coef "$TREE_KL" --eal_aux_coef "$EAL_AUX" \
    --n_anchors 1 --gamma 3 \
    --lr "$LR" --max_len "$MAX_LEN" --num_epochs "$NUM_EPOCHS" --seed "$SEED" \
    > "$LOG/${TAG}_train.log" 2>&1
  log "[train] $TAG exit=$?"
}

eval_one () {
  local TAG=$1
  local SAVE=$CKPT/$TAG
  if [ -f "$CKPT/eval_tree_greedy_rsd/${TAG}_tree_greedy_rsd.json" ]; then
    log "[eval] skip $TAG (have json)"; return 0
  fi
  local DRAFT_CKPT
  DRAFT_CKPT=$(find_hf_draft "$SAVE") || { log "[eval] no ckpt $TAG"; return 1; }
  log "[eval] $TAG <- $DRAFT_CKPT gpu=$GPU_EVAL"
  CUDA_VISIBLE_DEVICES=$GPU_EVAL "$PY" -u sdpo/eval_small_lm_tree.py \
    --base-model-path "$BASE" --draft-model-path "$DRAFT_CKPT" \
    --bench-name mt_bench,gsm8k --gamma 3 --top-k 2,2,1 --budget 10 --path-topk 4 \
    --max-new-tokens 128 --num-samples "$NUM_EVAL" --temperature 1.0 --seed 0 \
    --draft-mode argmax --verify-mode rsd \
    --tag "${TAG}_tree_greedy_rsd" --output-dir "$CKPT/eval_tree_greedy_rsd" \
    > "$LOG/eval_${TAG}.log" 2>&1
  log "[eval] $TAG exit=$?"
}

summarize () {
  "$PY" - "$CKPT" <<'PY'
import glob,json,sys
ckpt=sys.argv[1]
print("=== overfit rsd shift | tree greedy+RSD ===")
rows={}
for tag in ("tree_rsd_shift","chain_al_tv"):
    paths=sorted(glob.glob(f"{ckpt}/eval_tree_greedy_rsd/{tag}_tree_greedy_rsd*.json"))
    if not paths:
        print(f"{tag}: no eval"); continue
    res=json.load(open(paths[-1])).get("results",{})
    alphas=[(b,float((v.get("tree") or {}).get("mean_alpha"))) for b,v in res.items()
            if isinstance(v,dict) and (v.get("tree") or {}).get("mean_alpha") is not None]
    if not alphas:
        print(f"{tag}: incomplete"); continue
    avg=sum(a for _,a in alphas)/len(alphas)
    print(f"{tag}: avg={avg:.3f}  "+", ".join(f"{b}={a:.3f}" for b,a in alphas))
    rows[tag]=avg
if "tree_rsd_shift" in rows and "chain_al_tv" in rows:
    gap=rows["tree_rsd_shift"]-rows["chain_al_tv"]
    print(f"  tree-Chain={gap:+.3f}  [{'PASS' if gap>0 else 'FAIL'}]")
PY
}

case "$PHASE" in
  train) setup; link_chain; train_tree ;;
  eval)
    eval_one tree_rsd_shift
    eval_one chain_al_tv
    summarize
    ;;
  all)
    setup; link_chain; train_tree
    eval_one tree_rsd_shift
    eval_one chain_al_tv
    summarize
    ;;
  summarize) summarize ;;
  *) echo "usage: $0 {all|train|eval|summarize}"; exit 2 ;;
esac
