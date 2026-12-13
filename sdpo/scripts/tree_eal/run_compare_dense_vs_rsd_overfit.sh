#!/bin/bash
# A/B small-overfit: Sibling-Aware dense_tree vs strict slide Tree EAL.
# dense_tree = slide residual + dense β at each reject step:
#   EAL += reach*(β_t + α_t·EAL_child), reach*=(1-β_t), β=Σmin(u,q)
# slide rsd = sparse a=min(1,p'/q')+PrevSib on fixed draft tokens.
# Same data/hparams; eval=greedy+RSD.
#
# Usage:
#   bash sdpo/scripts/tree_eal/run_compare_dense_vs_rsd_overfit.sh all
#   bash sdpo/scripts/tree_eal/run_compare_dense_vs_rsd_overfit.sh status
set -euo pipefail

REPO=${REPO:-/home/lls/workspace/Cerebras_SD}
ROOT=${ROOT:-/mnt/ssd_ext/lls/cerebras_sd}
PY=${PY:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/python}
DS=${DS:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/deepspeed}

BASE=${BASE:-$ROOT/models/qwen3-8b}
DRAFT=${DRAFT:-$ROOT/models/Qwen3-0.6B}
MIX_FULL=${MIX_FULL:-$ROOT/data/aligned_mix/mix_sg_gsm_he_mt_40k.jsonl}
VAL=${VAL:-$ROOT/data/mixed_val_80.jsonl}

N_TRAIN=${N_TRAIN:-64}
MAX_LEN=${MAX_LEN:-1024}
NUM_EPOCHS=${NUM_EPOCHS:-12}
LR=${LR:-5e-6}
SEED=${SEED:-0}
NUM_EVAL=${NUM_EVAL:-24}
TREE_KL=${TREE_KL:-0.1}
EAL_AUX=${EAL_AUX:-1.0}
CHAIN_SIGMOID=${CHAIN_SIGMOID:-10.0}
# GPUs: shared Chain once, then Tree A then Tree B (or parallel trees on 1+2, chain on 3)
CHAIN_GPU=${CHAIN_GPU:-3}
TREE_A_GPU=${TREE_A_GPU:-1}   # dense_tree
TREE_B_GPU=${TREE_B_GPU:-2}   # strict rsd (slide)
EVAL_GPUS=${EVAL_GPUS:-1,2}

CKPT=$ROOT/checkpoints/compare_dense_tree_vs_rsd_g3k2
LOG=$ROOT/logs/compare_dense_tree_vs_rsd_g3k2
MIX=$ROOT/data/aligned_mix/mix_overfit_${N_TRAIN}.jsonl
# Same-setting Chain from prior RSD overfit (sigmoid=10, γ=3, 12ep, 64)
CHAIN_SRC=${CHAIN_SRC:-$ROOT/checkpoints/small_overfit_rsd_g3k2/chain_al_tv}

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

make_mix () {
  if [ -f "$MIX" ] && [ "$(wc -l < "$MIX")" -ge "$N_TRAIN" ]; then
    log "[data] reuse $MIX"; return 0
  fi
  "$PY" - "$MIX_FULL" "$MIX" "$N_TRAIN" "$SEED" <<'PY'
import json, sys, random
src, dst, n, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
rows = [json.loads(l) for l in open(src) if l.strip()]
rng = random.Random(seed); rng.shuffle(rows); rows = rows[:n]
with open(dst, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"wrote {dst} n={len(rows)}")
PY
}

make_ds () {
  local OUT=$1
  "$PY" - "$OUT" "$N_TRAIN" "$NUM_EPOCHS" <<'PY'
import json, sys, math, os
out, ntrain, nepoch = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
cfg = json.load(open("sdpo/scripts/tree_eal/ds_zero2_a100_1gpu.json"))
cfg["train_micro_batch_size_per_gpu"] = 1
cfg["gradient_accumulation_steps"] = 4
cfg["gradient_clipping"] = 1.0
eff = 4
opt_steps = max(50, math.ceil(ntrain / eff) * nepoch)
cfg["scheduler"]["params"]["warmup_max_lr"] = float(os.environ.get("LR", "5e-6"))
cfg["scheduler"]["params"]["warmup_num_steps"] = min(30, max(5, opt_steps // 10))
cfg["scheduler"]["params"]["total_num_steps"] = opt_steps + 5
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
json.dump(cfg, open(out, "w"), indent=2)
print(f"wrote {out} steps={opt_steps}")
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
  cat > "$CKPT/SETTINGS.md" <<EOF
# compare_dense_tree_vs_rsd_g3k2
- A: dense_tree = Sibling-Aware dense (residual β_t=Σmin, reach*(β+α·EAL_child))
- B: rsd = slide Sibling-Aware Tree EAL  a=min(1,p'/q')·PrevSib  (sparse / fixed draft)
- Shared Chain: al_tv sigmoid=$CHAIN_SIGMOID
- n=$N_TRAIN epochs=$NUM_EPOCHS lr=$LR γ=3 k=2,2,1 path_topk=4 KL=$TREE_KL greedy
- Eval: draft=argmax verify=rsd budget=10
EOF
  log "[setup] A=dense_tree B=rsd(slide) KL=$TREE_KL"
}

train_chain () {
  local TAG=chain_al_tv
  local SAVE=$CKPT/$TAG
  if [ -f "$SAVE/state_$((NUM_EPOCHS-1))/pytorch_model.bin" ] || \
     [ -f "$SAVE/state_11_stripped/config.json" ]; then
    log "[train] skip $TAG"; return 0
  fi
  # Prefer linking a finished same-setting Chain (sigmoid=10, γ=3, 64-overfit).
  if [ -n "${CHAIN_SRC:-}" ] && { [ -f "$CHAIN_SRC/state_11/pytorch_model.bin" ] || \
       [ -f "$CHAIN_SRC/state_11_stripped/config.json" ]; }; then
    ln -sfn "$CHAIN_SRC" "$SAVE"
    log "[train] link $TAG -> $CHAIN_SRC"; return 0
  fi
  rm -rf "$SAVE"; mkdir -p "$SAVE"
  make_ds "$SAVE/ds_train.json"
  log "[train] $TAG gpu=$CHAIN_GPU $(date -Is)"
  "$DS" --master_port 31931 --include "localhost:$CHAIN_GPU" \
    sdpo/main_small_lm.py \
    --basepath "$BASE" --draftpath "$DRAFT" \
    --trainpath "$MIX" --testpath "$VAL" \
    --deepspeed_config "$SAVE/ds_train.json" --savedir "$SAVE" \
    --anchor kl --aux_loss al_tv --sigmoid_coef "$CHAIN_SIGMOID" \
    --anchor_weight none --aux_weight pow08 \
    --T_max 0.1 --T_min 0.1 --prob_T_max 1.0 --prob_T_min 0.1 \
    --gamma 3 --lr "$LR" --max_len "$MAX_LEN" --num_epochs "$NUM_EPOCHS" \
    --seed "$SEED" \
    > "$LOG/${TAG}_train.log" 2>&1
  log "[train] $TAG exit=$?"
}

train_tree () {
  local TAG=$1
  local OBJ=$2
  local GPU=$3
  local PORT=$4
  local SAVE=$CKPT/$TAG
  if [ -f "$SAVE/hf_epoch_$((NUM_EPOCHS-1))/config.json" ]; then
    log "[train] skip $TAG"; return 0
  fi
  rm -rf "$SAVE"; mkdir -p "$SAVE"
  make_ds "$SAVE/ds_train.json"
  log "[train] $TAG obj=$OBJ gpu=$GPU $(date -Is)"
  "$DS" --master_port "$PORT" --include "localhost:$GPU" \
    sdpo/main_small_lm_tree_v2.py \
    --basepath "$BASE" --draftpath "$DRAFT" \
    --trainpath "$MIX" --testpath "$VAL" \
    --deepspeed_config "$SAVE/ds_train.json" --savedir "$SAVE" \
    --top_k_per_depth 2,2,1 --tree_budget 0 \
    --eal_mode sample_rsd --sample_rsd_objective "$OBJ" \
    --tree_draft_mode greedy --path_topk 4 \
    --temperature 1.0 \
    --anchor_kl_coef "$TREE_KL" --eal_aux_coef "$EAL_AUX" \
    --n_anchors 1 --gamma 3 \
    --lr "$LR" --max_len "$MAX_LEN" --num_epochs "$NUM_EPOCHS" \
    --seed "$SEED" \
    > "$LOG/${TAG}_train.log" 2>&1
  log "[train] $TAG exit=$?"
}

eval_one () {
  local TAG=$1 GPU=$2
  local SAVE=$CKPT/$TAG DRAFT_CKPT
  DRAFT_CKPT=$(find_hf_draft "$SAVE") || { log "[eval] no ckpt $TAG"; return 1; }
  log "[eval] $TAG <- $DRAFT_CKPT gpu=$GPU"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -u sdpo/eval_small_lm_tree.py \
    --base-model-path "$BASE" --draft-model-path "$DRAFT_CKPT" \
    --bench-name mt_bench,gsm8k \
    --gamma 3 --top-k 2,2,1 --budget 10 --path-topk 4 \
    --max-new-tokens 128 --num-samples "$NUM_EVAL" --temperature 1.0 --seed 0 \
    --draft-mode argmax --verify-mode rsd \
    --tag "${TAG}_tree_greedy_rsd" --output-dir "$CKPT/eval_tree_greedy_rsd" \
    > "$LOG/eval_${TAG}.log" 2>&1
  log "[eval] $TAG exit=$?"
}

health () {
  local TAG=$1
  local f="$LOG/${TAG}_train.log"
  [ -f "$f" ] || { echo "$TAG: no log"; return; }
  "$PY" - "$f" "$TAG" <<'PY'
import re, sys, statistics as st
text = open(sys.argv[1], errors="replace").read().replace("\r", "\n")
tag = sys.argv[2]
eals = [float(x) for x in re.findall(r"analytic_accepted_length=([0-9.eE+-]+)", text)]
ep = re.findall(r"epoch (\d+) \| total=.*?analytic_E\[L\]=([0-9.eE+-]+)", text)
z = (sum(1 for v in eals if v <= 1e-6) / len(eals)) if eals else float("nan")
mean = st.mean(eals) if eals else float("nan")
print(f"{tag} health: n={len(eals)} mean_E={mean:.3f} zero%={100*z:.1f}")
if ep:
    print(f"  epoch E[L]: {float(ep[0][1]):.3f} -> {float(ep[-1][1]):.3f}")
PY
}

summarize () {
  "$PY" - "$CKPT" <<'PY'
import glob, json, os, sys
ckpt = sys.argv[1]
tags = ["tree_dense_tree", "tree_rsd_slide", "chain_al_tv"]
print("=== compare dense_tree vs slide-rsd | eval=greedy+RSD ===")
rows = {}
for tag in tags:
    paths = sorted(glob.glob(f"{ckpt}/eval_tree_greedy_rsd/{tag}_tree_greedy_rsd*.json"))
    if not paths:
        print(f"{tag}: no eval"); continue
    res = json.load(open(paths[-1])).get("results", {})
    alphas = []
    for b, v in res.items():
        if isinstance(v, dict):
            a = (v.get("tree") or {}).get("mean_alpha")
            if a is not None:
                alphas.append((b, float(a)))
    if not alphas:
        print(f"{tag}: no alpha"); continue
    avg = sum(a for _, a in alphas) / len(alphas)
    detail = ", ".join(f"{b}={a:.3f}" for b, a in alphas)
    print(f"{tag}: avg={avg:.3f}  ({detail})")
    rows[tag] = avg
print("--- vs Chain ---")
c = rows.get("chain_al_tv")
for tag in ("tree_dense_tree", "tree_rsd_slide"):
    if tag in rows and c is not None:
        gap = rows[tag] - c
        print(f"  {tag} - Chain = {gap:+.3f}")
if "tree_dense_tree" in rows and "tree_rsd_slide" in rows:
    print(f"  dense_tree - slide_rsd = {rows['tree_dense_tree']-rows['tree_rsd_slide']:+.3f}")
PY
  health tree_dense_tree
  health tree_rsd_slide
  health chain_al_tv || true
}

status () {
  echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  echo "=== procs ==="; ps -ef | grep -E 'compare_dense_tree_vs_rsd|tree_dense_tree|tree_rsd_slide' | grep -v grep || true
  summarize || true
}

case "$PHASE" in
  setup) make_mix; setup ;;
  status) status ;;
  all)
    make_mix; setup
    # Chain + both trees in parallel (3 GPUs)
    train_chain &
    CPID=$!
    train_tree tree_dense_tree dense_tree "$TREE_A_GPU" 31932 &
    APID=$!
    train_tree tree_rsd_slide rsd "$TREE_B_GPU" 31933 &
    BPID=$!
    wait $CPID; wait $APID; wait $BPID
    IFS=',' read -ra EG <<< "$EVAL_GPUS"
    eval_one tree_dense_tree "${EG[0]}" &
    eval_one tree_rsd_slide "${EG[1]:-${EG[0]}}" &
    eval_one chain_al_tv "${CHAIN_GPU}" &
    wait
    summarize
    ;;
  *) echo "usage: $0 {all|setup|status}"; exit 2 ;;
esac
