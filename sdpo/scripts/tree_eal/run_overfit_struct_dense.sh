#!/bin/bash
# 64-overfit gate: struct_dense vs Chain.
# struct_dense = Sibling-Aware reach from stopgrad(a) + live dense β/α
#   (no ratio anti-sample; β does not replace a in reach).
# Pass = Tree greedy+RSD avg α > Chain.
#
# Usage:
#   bash sdpo/scripts/tree_eal/run_overfit_struct_dense.sh all
#   bash sdpo/scripts/tree_eal/run_overfit_struct_dense.sh status
set -euo pipefail

REPO=${REPO:-/home/lls/workspace/Cerebras_SD}
ROOT=${ROOT:-/mnt/ssd_ext/lls/cerebras_sd}
PY=${PY:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/python}
DS=${DS:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/deepspeed}

BASE=${BASE:-$ROOT/models/qwen3-8b}
DRAFT=${DRAFT:-$ROOT/models/Qwen3-0.6B}
MIX=${MIX:-$ROOT/data/aligned_mix/mix_overfit_64.jsonl}
VAL=${VAL:-$ROOT/data/mixed_val_80.jsonl}

N_TRAIN=${N_TRAIN:-64}
MAX_LEN=${MAX_LEN:-1024}
NUM_EPOCHS=${NUM_EPOCHS:-12}
LR=${LR:-5e-6}
SEED=${SEED:-0}
NUM_EVAL=${NUM_EVAL:-24}
TREE_KL=${TREE_KL:-0.1}
EAL_AUX=${EAL_AUX:-1.0}
TREE_GPU=${TREE_GPU:-0}
CHAIN_GPU=${CHAIN_GPU:-1}

CKPT=$ROOT/checkpoints/overfit_struct_dense_g3k2
LOG=$ROOT/logs/overfit_struct_dense_g3k2
# Prefer freshly trained overfit Chain; fall back to formula-variants run.
CHAIN_SRC=${CHAIN_SRC:-$ROOT/checkpoints/overfit_formula_variants_g3k2/chain_al_tv}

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
  for d in "$SAVE"/state_[0-9]*_stripped; do
    [ -d "$d" ] && [ -f "$d/config.json" ] || continue
    n=${d##*_state_}; n=${n%%_*}
    [ -n "$n" ] || continue
    if [ "$n" -gt "$best_n" ]; then best_n=$n; best=$d; fi
  done
  [ -n "$best" ] && echo "$best" && return 0
  best=""; best_n=-1
  for d in "$SAVE"/state_[0-9]*; do
    case "$d" in *_stripped) continue ;; esac
    [ -d "$d" ] && [ -f "$d/pytorch_model.bin" ] || continue
    n=${d##*_}; n=${n%%[^0-9]*}
    [ -n "$n" ] || continue
    if [ "$n" -gt "$best_n" ]; then best_n=$n; best=$d; fi
  done
  if [ -n "$best" ]; then
    strip_chain "$best" "${best}_stripped"
    echo "${best}_stripped"; return 0
  fi
  return 1
}

setup () {
  cat > "$CKPT/SETTINGS.md" <<EOF
# overfit_struct_dense_g3k2
- Tree: struct_dense = reach*(β+α·EAL_child), reach*=(1-a.detach())
  Sibling-Aware structure without ratio anti-sample; dense β/α value.
- Chain: al_tv from $CHAIN_SRC
- n=$N_TRAIN ep=$NUM_EPOCHS lr=$LR γ=3 k=2,2,1 KL=$TREE_KL greedy
- Eval: greedy+RSD; PASS if Tree avg α > Chain
EOF
  log "[setup] struct_dense vs Chain KL=$TREE_KL"
}

link_chain () {
  local TAG=chain_al_tv
  local SAVE=$CKPT/$TAG
  if [ -f "$SAVE/state_11/pytorch_model.bin" ] || [ -f "$SAVE/state_11_stripped/config.json" ]; then
    log "[train] skip $TAG"; return 0
  fi
  if [ -f "$CHAIN_SRC/state_11/pytorch_model.bin" ] || [ -f "$CHAIN_SRC/state_11_stripped/config.json" ]; then
    ln -sfn "$CHAIN_SRC" "$SAVE"
    log "[train] link $TAG -> $CHAIN_SRC"; return 0
  fi
  log "[train] ERROR missing Chain at $CHAIN_SRC"; return 1
}

train_tree () {
  local TAG=tree_struct_dense
  local SAVE=$CKPT/$TAG
  if [ -f "$SAVE/hf_epoch_$((NUM_EPOCHS-1))/config.json" ]; then
    log "[train] skip $TAG"; return 0
  fi
  rm -rf "$SAVE"; mkdir -p "$SAVE"
  make_ds "$SAVE/ds_train.json"
  log "[train] $TAG struct_dense gpu=$TREE_GPU $(date -Is)"
  "$DS" --master_port 31950 --include "localhost:$TREE_GPU" \
    sdpo/main_small_lm_tree_v2.py \
    --basepath "$BASE" --draftpath "$DRAFT" \
    --trainpath "$MIX" --testpath "$VAL" \
    --deepspeed_config "$SAVE/ds_train.json" --savedir "$SAVE" \
    --top_k_per_depth 2,2,1 --tree_budget 0 \
    --eal_mode sample_rsd --sample_rsd_objective struct_dense \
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

summarize () {
  "$PY" - "$CKPT" <<'PY'
import glob, json, sys
ckpt = sys.argv[1]
print("=== overfit struct_dense vs Chain | eval=greedy+RSD ===")
rows = {}
for tag in ("tree_struct_dense", "chain_al_tv"):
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
    print(f"{tag}: avg={avg:.3f}  (" + ", ".join(f"{b}={a:.3f}" for b, a in alphas) + ")")
    rows[tag] = avg
if "tree_struct_dense" in rows and "chain_al_tv" in rows:
    gap = rows["tree_struct_dense"] - rows["chain_al_tv"]
    flag = "PASS" if gap > 0 else "FAIL"
    print(f"Tree - Chain = {gap:+.3f}  [{flag}]")
PY
}

status () {
  echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  echo "=== procs ==="; ps -ef | grep -E 'struct_dense|overfit_struct' | grep -v grep || true
  f="$LOG/tree_struct_dense_train.log"
  if [ -f "$f" ]; then
    grep -oE 'step [0-9]+ epoch [0-9]+' "$f" | tail -1 || true
    grep -E 'epoch [0-9]+ \| total' "$f" | tail -3 || true
  fi
  summarize || true
}

case "$PHASE" in
  setup) setup ;;
  status) status ;;
  all)
    setup; link_chain
    train_tree
    eval_one tree_struct_dense "$TREE_GPU" &
    eval_one chain_al_tv "$CHAIN_GPU" &
    wait
    summarize
    ;;
  *) echo "usage: $0 {all|setup|status}"; exit 2 ;;
esac
