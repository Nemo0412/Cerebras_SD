#!/bin/bash
# 64-overfit gate after slide_reach_sg 40k FAIL (−0.118, anti-sample).
# Dial live-a fraction μ; keep stopgrad reject.
#
# A slide_frac μ=0.25 λ=1
# B slide_frac μ=0.50 λ=1
# C slide_reach_sg λ=1 KL=0.4  (hyperparam: stronger KL vs anti-sample)
#
# Pass = Tree greedy+RSD mean_alpha > Chain (linked).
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
TREE_KL=${TREE_KL:-0.1}; EAL_AUX=1.0
GPU_A=${GPU_A:-0}; GPU_B=${GPU_B:-1}; GPU_C=${GPU_C:-2}; GPU_CHAIN=${GPU_CHAIN:-3}

CKPT=$ROOT/checkpoints/overfit_slide_frac_g3k2
LOG=$ROOT/logs/overfit_slide_frac_g3k2
CHAIN_SRC=${CHAIN_SRC:-$ROOT/checkpoints/overfit_formula_variants_g3k2/chain_al_tv}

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

strip_chain () {
  local RAW=$1 OUT=$2
  [ -d "$OUT" ] && [ -f "$OUT/config.json" ] && return 0
  "$PY" - <<PY 1>&2
import os,shutil,torch
from transformers import AutoConfig,AutoModelForCausalLM
ck,out,draft="$RAW","$OUT","$DRAFT"
os.makedirs(out,exist_ok=True)
sd=torch.load(os.path.join(ck,"pytorch_model.bin"),map_location="cpu")
out_sd={}
for k,v in sd.items():
    nk=k
    for p in ("module.","draft_model.","draft.base.","draft."):
        if nk.startswith(p): nk=nk[len(p):]; break
    out_sd[nk]=v
cfg=AutoConfig.from_pretrained(draft,trust_remote_code=True)
m=AutoModelForCausalLM.from_config(cfg,trust_remote_code=True)
m.load_state_dict(out_sd,strict=False); m.save_pretrained(out); cfg.save_pretrained(out)
for name in ("tokenizer.json","tokenizer_config.json","vocab.json","merges.txt","generation_config.json","chat_template.jinja"):
    s,d=os.path.join(draft,name),os.path.join(out,name)
    if os.path.isfile(s) and not os.path.isfile(d): shutil.copy2(s,d)
print(out,flush=True)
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
  if [ -d "$SAVE/hf_best_al" ] && [ -f "$SAVE/hf_best_al/config.json" ]; then
    echo "$SAVE/hf_best_al"; return 0
  fi
  best=""; best_n=-1
  for d in "$SAVE"/state_[0-9]*_stripped; do
    [ -d "$d" ] && [ -f "$d/config.json" ] || continue
    n=${d##*_state_}; n=${n%%_*}; [ -n "$n" ] || continue
    [ "$n" -gt "$best_n" ] && best_n=$n && best=$d
  done
  [ -n "$best" ] && echo "$best" && return 0
  best=""; best_n=-1
  for d in "$SAVE"/state_[0-9]*; do
    case "$d" in *_stripped) continue ;; esac
    [ -d "$d" ] && [ -f "$d/pytorch_model.bin" ] || continue
    n=${d##*_}; n=${n%%[^0-9]*}; [ -n "$n" ] || continue
    [ "$n" -gt "$best_n" ] && best_n=$n && best=$d
  done
  if [ -n "$best" ]; then strip_chain "$best" "${best}_stripped"; echo "${best}_stripped"; return 0; fi
  return 1
}

setup () {
  cat > "$CKPT/SETTINGS.md" <<EOF
# overfit_slide_frac_g3k2
- Prior: slide_reach_sg overfit +0.055 / 40k −0.118 (anti-sample, early-stop)
- A slide_frac μ=0.25: less live-a
- B slide_frac μ=0.50
- C slide_reach_sg KL=0.4 (stronger KL; same formula)
- Eval: tree mean_alpha greedy+RSD; PASS if Tree>Chain
EOF
  log "[setup] A=slide_frac μ=0.25 B=μ=0.50 C=reach_sg KL=0.4"
}

link_chain () {
  local TAG=chain_al_tv
  local SAVE=$CKPT/$TAG
  if [ -f "$SAVE/state_11/pytorch_model.bin" ] || [ -f "$SAVE/state_11_stripped/config.json" ]; then
    log "[train] skip $TAG"; return 0
  fi
  ln -sfn "$CHAIN_SRC" "$SAVE"
  log "[train] link $TAG -> $CHAIN_SRC"
}

train_tree () {
  local TAG=$1 OBJ=$2 DCOEF=$3 MCOEF=$4 KL=$5 GPU=$6 PORT=$7
  local SAVE=$CKPT/$TAG
  if [ -f "$SAVE/hf_epoch_$((NUM_EPOCHS-1))/config.json" ]; then log "[train] skip $TAG"; return 0; fi
  rm -rf "$SAVE"; mkdir -p "$SAVE"; make_ds "$SAVE/ds_train.json"
  log "[train] $TAG obj=$OBJ dense=$DCOEF mix=$MCOEF kl=$KL gpu=$GPU $(date -Is)"
  "$DS" --master_port "$PORT" --include "localhost:$GPU" \
    sdpo/main_small_lm_tree_v2.py \
    --basepath "$BASE" --draftpath "$DRAFT" \
    --trainpath "$MIX" --testpath "$VAL" \
    --deepspeed_config "$SAVE/ds_train.json" --savedir "$SAVE" \
    --top_k_per_depth 2,2,1 --tree_budget 0 \
    --eal_mode sample_rsd --sample_rsd_objective "$OBJ" \
    --sample_rsd_dense_coef "$DCOEF" --sample_rsd_mix_coef "$MCOEF" \
    --tree_draft_mode greedy --path_topk 4 --temperature 1.0 \
    --anchor_kl_coef "$KL" --eal_aux_coef "$EAL_AUX" \
    --n_anchors 1 --gamma 3 \
    --lr "$LR" --max_len "$MAX_LEN" --num_epochs "$NUM_EPOCHS" --seed "$SEED" \
    > "$LOG/${TAG}_train.log" 2>&1
  log "[train] $TAG exit=$?"
}

eval_one () {
  local TAG=$1 GPU=$2
  local SAVE=$CKPT/$TAG
  local DRAFT_CKPT
  DRAFT_CKPT=$(find_hf_draft "$SAVE") || { log "[eval] no ckpt $TAG"; return 1; }
  log "[eval] $TAG <- $DRAFT_CKPT gpu=$GPU"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -u sdpo/eval_small_lm_tree.py \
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
tags=["tree_slide_frac_m25","tree_slide_frac_m50","tree_reach_sg_kl04","chain_al_tv"]
print("=== overfit slide_frac | tree greedy+RSD ===")
rows={}
for tag in tags:
    paths=sorted(glob.glob(f"{ckpt}/eval_tree_greedy_rsd/{tag}_tree_greedy_rsd*.json"))
    if not paths: print(f"{tag}: no eval"); continue
    res=json.load(open(paths[-1])).get("results",{})
    alphas=[(b,float((v.get("tree") or {}).get("mean_alpha"))) for b,v in res.items()
            if isinstance(v,dict) and (v.get("tree") or {}).get("mean_alpha") is not None]
    if not alphas: print(f"{tag}: incomplete"); continue
    avg=sum(a for _,a in alphas)/len(alphas)
    print(f"{tag}: avg={avg:.3f}  "+", ".join(f"{b}={a:.3f}" for b,a in alphas))
    rows[tag]=avg
c=rows.get("chain_al_tv")
if c is not None:
    for tag in tags:
        if tag=="chain_al_tv" or tag not in rows: continue
        gap=rows[tag]-c
        print(f"  {tag}-Chain={gap:+.3f}  [{'PASS' if gap>0 else 'FAIL'}]")
PY
}

status () {
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  for t in tree_slide_frac_m25 tree_slide_frac_m50 tree_reach_sg_kl04; do
    f="$LOG/${t}_train.log"
    [ -f "$f" ] && echo -n "$t: " && (grep -oE 'step [0-9]+ epoch [0-9]+' "$f" | tail -1)
  done
  summarize || true
}

case "$PHASE" in
  status) status ;;
  all)
    setup; link_chain
    train_tree tree_slide_frac_m25 slide_frac 1.0 0.25 0.1 "$GPU_A" 31970 &
    PA=$!
    train_tree tree_slide_frac_m50 slide_frac 1.0 0.50 0.1 "$GPU_B" 31971 &
    PB=$!
    train_tree tree_reach_sg_kl04 slide_reach_sg 1.0 0.0 0.4 "$GPU_C" 31972 &
    PC=$!
    wait $PA; wait $PB; wait $PC
    eval_one tree_slide_frac_m25 "$GPU_A" &
    eval_one tree_slide_frac_m50 "$GPU_B" &
    eval_one tree_reach_sg_kl04 "$GPU_C" &
    eval_one chain_al_tv "$GPU_CHAIN" &
    wait
    summarize
    ;;
  *) echo "usage: $0 {all|status}"; exit 2 ;;
esac
