#!/bin/bash
# Small-sample overfit: finite-k Tree EAL (drafted minpq + greedy expand)
# vs Chain al_tv. Expect Tree tree-RSD accept to beat Chain under the same
# eval protocol (greedy draft + RSD verify), on a tiny tree γ=3, k=2,2,1.
#
# Usage:
#   bash sdpo/scripts/tree_eal/run_small_overfit_tree_vs_chain.sh all
#   bash sdpo/scripts/tree_eal/run_small_overfit_tree_vs_chain.sh train
#   bash sdpo/scripts/tree_eal/run_small_overfit_tree_vs_chain.sh eval
#   bash sdpo/scripts/tree_eal/run_small_overfit_tree_vs_chain.sh status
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
CHAIN_SIGMOID=${CHAIN_SIGMOID:-10.0}
CHAIN_GPU=${CHAIN_GPU:-0}
TREE_GPU=${TREE_GPU:-1}
EVAL_GPUS=${EVAL_GPUS:-0,1}

CKPT=$ROOT/checkpoints/small_overfit_g3k2
LOG=$ROOT/logs/small_overfit_g3k2
MIX=$ROOT/data/aligned_mix/mix_overfit_${N_TRAIN}.jsonl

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
    log "[data] reuse $MIX ($(wc -l < "$MIX") lines)"
    return 0
  fi
  [ -f "$MIX_FULL" ] || { echo "MISSING $MIX_FULL"; exit 1; }
  "$PY" - "$MIX_FULL" "$MIX" "$N_TRAIN" "$SEED" <<'PY'
import json, sys, random
src, dst, n, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
rows = [json.loads(l) for l in open(src) if l.strip()]
rng = random.Random(seed)
rng.shuffle(rows)
rows = rows[:n]
with open(dst, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"wrote {dst} n={len(rows)}")
PY
  log "[data] wrote $MIX"
}

make_ds () {
  local OUT=$1 NGPU=$2 NTRAIN=$3
  "$PY" - "$OUT" "$NGPU" "$NTRAIN" "$NUM_EPOCHS" "$MAX_LEN" <<'PY'
import json, sys, math, os
out, ngpu, ntrain, nepoch, maxlen = sys.argv[1:6]
ngpu, ntrain, nepoch, maxlen = int(ngpu), int(ntrain), int(nepoch), int(maxlen)
cfg = json.load(open("sdpo/scripts/tree_eal/ds_zero2_a100_1gpu.json"))
cfg["train_micro_batch_size_per_gpu"] = 1
cfg["gradient_accumulation_steps"] = 4
cfg["gradient_clipping"] = 1.0
eff = 1 * 4 * ngpu
opt_steps = max(50, math.ceil(ntrain / eff) * nepoch)
cfg["scheduler"]["params"]["warmup_max_lr"] = float(os.environ.get("LR", "5e-6"))
cfg["scheduler"]["params"]["warmup_num_steps"] = min(30, max(5, opt_steps // 10))
cfg["scheduler"]["params"]["total_num_steps"] = opt_steps + 5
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
    n=${d##*_epoch_}
    n=${n%%[^0-9]*}
    [ -n "$n" ] || continue
    if [ "$n" -gt "$best_n" ]; then best_n=$n; best=$d; fi
  done
  [ -n "$best" ] && echo "$best" && return 0
  best=""; best_n=-1
  for d in "$SAVE"/state_[0-9]*; do
    case "$d" in *_stripped) continue ;; esac
    [ -d "$d" ] && { [ -f "$d/config.json" ] || [ -f "$d/pytorch_model.bin" ]; } || continue
    n=${d##*_}
    n=${n%%[^0-9]*}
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

train_chain () {
  local TAG=chain_al_tv
  local SAVE=$CKPT/$TAG
  if [ -f "$SAVE/hf_epoch_$((NUM_EPOCHS-1))/config.json" ] || \
     [ -f "$SAVE/state_$((NUM_EPOCHS-1))/pytorch_model.bin" ]; then
    log "[train] skip $TAG (finished)"; return 0
  fi
  rm -rf "$SAVE"; mkdir -p "$SAVE"
  make_ds "$SAVE/ds_train.json" 1 "$N_TRAIN"
  log "[train] $TAG gpu=$CHAIN_GPU $(date -Is)"
  "$DS" --master_port 31901 --include "localhost:$CHAIN_GPU" \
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
  local TAG=tree_minpq_greedy
  local SAVE=$CKPT/$TAG
  if [ -f "$SAVE/hf_epoch_$((NUM_EPOCHS-1))/config.json" ] || \
     [ -f "$SAVE/state_$((NUM_EPOCHS-1))/pytorch_model.bin" ]; then
    log "[train] skip $TAG (finished)"; return 0
  fi
  rm -rf "$SAVE"; mkdir -p "$SAVE"
  make_ds "$SAVE/ds_train.json" 1 "$N_TRAIN"
  log "[train] $TAG gpu=$TREE_GPU $(date -Is)"
  "$DS" --master_port 31902 --include "localhost:$TREE_GPU" \
    sdpo/main_small_lm_tree_v2.py \
    --basepath "$BASE" --draftpath "$DRAFT" \
    --trainpath "$MIX" --testpath "$VAL" \
    --deepspeed_config "$SAVE/ds_train.json" --savedir "$SAVE" \
    --top_k_per_depth 2,2,1 --tree_budget 0 \
    --eal_mode sample_rsd --sample_rsd_objective minpq \
    --tree_draft_mode greedy --path_topk 4 \
    --temperature 1.0 \
    --anchor_kl_coef 0.1 --eal_aux_coef 1.0 \
    --n_anchors 1 --gamma 3 \
    --lr "$LR" --max_len "$MAX_LEN" --num_epochs "$NUM_EPOCHS" \
    --seed "$SEED" \
    > "$LOG/${TAG}_train.log" 2>&1
  log "[train] $TAG exit=$?"
}

eval_one () {
  local TAG=$1 GPU=$2
  local SAVE=$CKPT/$TAG
  local DRAFT_CKPT
  DRAFT_CKPT=$(find_hf_draft "$SAVE") || {
    log "[eval] no ckpt for $TAG"; return 1
  }
  local OUT=$CKPT/eval_tree_greedy_rsd
  mkdir -p "$OUT"
  log "[eval] $TAG <- $DRAFT_CKPT gpu=$GPU"
  CUDA_VISIBLE_DEVICES=$GPU "$PY" -u sdpo/eval_small_lm_tree.py \
    --base-model-path "$BASE" --draft-model-path "$DRAFT_CKPT" \
    --bench-name mt_bench,gsm8k \
    --gamma 3 --top-k 2,2,1 --budget 10 --path-topk 4 \
    --max-new-tokens 128 --num-samples "$NUM_EVAL" --temperature 1.0 --seed 0 \
    --draft-mode argmax --verify-mode rsd \
    --tag "${TAG}_tree_greedy_rsd" --output-dir "$OUT" \
    > "$LOG/eval_${TAG}.log" 2>&1
  log "[eval] $TAG exit=$?"
}

summarize () {
  "$PY" - "$CKPT" <<'PY'
import glob, json, os, sys
ckpt = sys.argv[1]
print("=== small overfit γ=3 k=2,2,1  eval=greedy+RSD ===")
for tag in ("chain_al_tv", "tree_minpq_greedy"):
    paths = sorted(glob.glob(f"{ckpt}/eval_tree_greedy_rsd/{tag}_tree_greedy_rsd*.json"))
    if not paths:
        print(f"{tag}: no eval"); continue
    d = json.load(open(paths[-1]))
    res = d.get("results", d)
    alphas = []
    for bench, v in res.items():
        if not isinstance(v, dict):
            continue
        tree = v.get("tree") or {}
        a = tree.get("mean_alpha") or tree.get("avg_accept_length")
        if a is None and isinstance(v.get("mean_alpha"), (int, float)):
            a = v["mean_alpha"]
        if a is not None:
            alphas.append((bench, float(a)))
    if alphas:
        avg = sum(a for _, a in alphas) / len(alphas)
        detail = ", ".join(f"{b}={a:.3f}" for b, a in alphas)
        print(f"{tag}: avg_alpha={avg:.3f}  ({detail})  file={os.path.basename(paths[-1])}")
    else:
        print(f"{tag}: parsed no alpha from {paths[-1]}")
PY
}

status () {
  echo "=== processes ==="
  ps -ef | grep -E 'main_small_lm|eval_small_lm_tree|small_overfit' | grep -v grep || true
  echo "=== latest train log tails ==="
  for t in chain_al_tv tree_minpq_greedy; do
    f="$LOG/${t}_train.log"
    if [ -f "$f" ]; then
      echo "--- $t ---"
      tail -n 8 "$f"
    fi
  done
  summarize || true
}

case "$PHASE" in
  data) make_mix ;;
  train)
    make_mix
    train_chain &
    train_tree &
    wait
    ;;
  eval)
    IFS=',' read -ra EG <<< "$EVAL_GPUS"
    eval_one chain_al_tv "${EG[0]}" &
    eval_one tree_minpq_greedy "${EG[1]:-${EG[0]}}" &
    wait
    summarize
    ;;
  status) status ;;
  all)
    make_mix
    cat > "$CKPT/SETTINGS.md" <<EOF
# small_overfit_g3k2
- n_train=$N_TRAIN max_len=$MAX_LEN epochs=$NUM_EPOCHS lr=$LR
- tree: sample_rsd + minpq + greedy expand, top_k=2,2,1, path_topk=4, KL=0.1
- chain: al_tv + KL, sigmoid_coef=$CHAIN_SIGMOID, gamma=3
- eval: draft=argmax verify=rsd gamma=3 top-k=2,2,1 path-topk=4
EOF
    train_chain &
    train_tree &
    wait
    IFS=',' read -ra EG <<< "$EVAL_GPUS"
    eval_one chain_al_tv "${EG[0]}" &
    eval_one tree_minpq_greedy "${EG[1]:-${EG[0]}}" &
    wait
    summarize
    ;;
  *) echo "usage: $0 {all|data|train|eval|status}"; exit 1 ;;
esac
