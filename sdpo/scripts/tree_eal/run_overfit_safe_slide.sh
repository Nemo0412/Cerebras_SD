#!/bin/bash
# 64-overfit formula gate: Tree variants vs Chain. Pass = Tree avg α > Chain.
#
# Variants (formula-level):
#   A safe_slide λ=1.0 : â=α/q.detach() slide + (β-α)  [TV-safe slide_dense]
#   B struct_beta_ad   : β + a.detach()·EAL, reach*=(1-a.detach())
#   C safe_slide λ=0.5 : same as A with smaller undrafted bonus
# Shared Chain: link prior al_tv overfit ckpt.
# Eval: greedy draft + RSD verify (tree accepted length).
#
# Usage:
#   bash sdpo/scripts/tree_eal/run_overfit_formula_variants.sh all
#   bash sdpo/scripts/tree_eal/run_overfit_formula_variants.sh status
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

GPU_A=${GPU_A:-0}   # safe_slide
GPU_B=${GPU_B:-1}   # struct_beta_ad
GPU_C=${GPU_C:-2}   # safe_slide
GPU_CHAIN=${GPU_CHAIN:-3}

CKPT=$ROOT/checkpoints/overfit_safe_slide_g3k2
LOG=$ROOT/logs/overfit_safe_slide_g3k2
MIX=$ROOT/data/aligned_mix/mix_overfit_${N_TRAIN}.jsonl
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
# overfit_safe_slide_g3k2
Gate: Tree greedy+RSD avg α > Chain.
- A safe_slide λ=1.0: â=α/q.detach()+(β-α)
- B struct_beta_ad: β + a.detach()·EAL
- C safe_slide λ=0.5
- Chain: al_tv linked
- Eval: tree mean_alpha greedy+RSD; PASS if Tree>Chain
EOF
  log "[setup] A=safe_slideλ1 B=struct_beta_ad C=safe_slideλ0.5 KL=$TREE_KL"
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

link_or_train_chain () {
  local TAG=chain_al_tv
  local SAVE=$CKPT/$TAG
  if [ -f "$SAVE/state_$((NUM_EPOCHS-1))/pytorch_model.bin" ] || \
     [ -f "$SAVE/state_11_stripped/config.json" ]; then
    log "[train] skip $TAG"; return 0
  fi
  # Prefer an intact prior same-setting Chain if still on disk.
  if [ -n "${CHAIN_SRC:-}" ] && [ -f "$CHAIN_SRC/state_11/pytorch_model.bin" ]; then
    ln -sfn "$CHAIN_SRC" "$SAVE"
    log "[train] link $TAG -> $CHAIN_SRC"; return 0
  fi
  if [ -L "$SAVE" ] || [ -e "$SAVE" ]; then rm -rf "$SAVE"; fi
  mkdir -p "$SAVE"
  make_ds "$SAVE/ds_train.json"
  log "[train] $TAG gpu=$GPU_CHAIN $(date -Is)  (retrain; prior link broken)"
  "$DS" --master_port 31939 --include "localhost:$GPU_CHAIN" \
    sdpo/main_small_lm.py \
    --basepath "$BASE" --draftpath "$DRAFT" \
    --trainpath "$MIX" --testpath "$VAL" \
    --deepspeed_config "$SAVE/ds_train.json" --savedir "$SAVE" \
    --anchor kl --aux_loss al_tv --sigmoid_coef 10.0 \
    --anchor_weight none --aux_weight pow08 \
    --T_max 0.1 --T_min 0.1 --prob_T_max 1.0 --prob_T_min 0.1 \
    --gamma 3 --lr "$LR" --max_len "$MAX_LEN" --num_epochs "$NUM_EPOCHS" \
    --seed "$SEED" \
    > "$LOG/${TAG}_train.log" 2>&1
  log "[train] $TAG exit=$?"
  if [ -f "$SAVE/state_$((NUM_EPOCHS-1))/pytorch_model.bin" ]; then
    strip_chain "$SAVE/state_$((NUM_EPOCHS-1))" "$SAVE/state_$((NUM_EPOCHS-1))_stripped" || true
  fi
}

train_tree () {
  local TAG=$1 OBJ=$2 COEF=$3 GPU=$4 PORT=$5
  local SAVE=$CKPT/$TAG
  if [ -f "$SAVE/hf_epoch_$((NUM_EPOCHS-1))/config.json" ]; then
    log "[train] skip $TAG"; return 0
  fi
  rm -rf "$SAVE"; mkdir -p "$SAVE"
  make_ds "$SAVE/ds_train.json"
  log "[train] $TAG obj=$OBJ coef=$COEF gpu=$GPU $(date -Is)"
  "$DS" --master_port "$PORT" --include "localhost:$GPU" \
    sdpo/main_small_lm_tree_v2.py \
    --basepath "$BASE" --draftpath "$DRAFT" \
    --trainpath "$MIX" --testpath "$VAL" \
    --deepspeed_config "$SAVE/ds_train.json" --savedir "$SAVE" \
    --top_k_per_depth 2,2,1 --tree_budget 0 \
    --eal_mode sample_rsd --sample_rsd_objective "$OBJ" \
    --sample_rsd_dense_coef "$COEF" \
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
tags = ["tree_safe_slide", "tree_struct_beta_ad", "tree_safe_slide_l0", "chain_al_tv"]
print("=== overfit formula variants | eval=greedy+RSD ===")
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
c = rows.get("chain_al_tv")
print("--- vs Chain (PASS if Tree-Chain > 0) ---")
best = None
for tag in ("tree_safe_slide", "tree_struct_beta_ad", "tree_safe_slide_l0"):
    if tag in rows and c is not None:
        gap = rows[tag] - c
        flag = "PASS" if gap > 0 else "FAIL"
        print(f"  {tag} - Chain = {gap:+.3f}  [{flag}]")
        if best is None or rows[tag] > rows[best]:
            best = tag
if best and c is not None:
    print(f"best={best} gap={rows[best]-c:+.3f}")
PY
}

status () {
  echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  echo "=== procs ==="; ps -ef | grep -E 'overfit_formula_variants|safe_slide|struct_beta_ad|safe_slide' | grep -v grep || true
  for t in tree_safe_slide tree_struct_beta_ad tree_safe_slide_l0; do
    f="$LOG/${t}_train.log"
    if [ -f "$f" ]; then
      echo -n "$t: "
      grep -oE 'step [0-9]+ epoch [0-9]+' "$f" | tail -1 || echo "(starting)"
      grep -E 'epoch [0-9]+ \| total' "$f" | tail -1 || true
    fi
  done
  summarize || true
}

case "$PHASE" in
  setup) make_mix; setup ;;
  status) status ;;
  all)
    make_mix; setup
    link_or_train_chain &
    PCH=$!
    train_tree tree_safe_slide safe_slide 1.0 "$GPU_A" 31940 &
    PA=$!
    train_tree tree_struct_beta_ad struct_beta_ad 1.0 "$GPU_B" 31941 &
    PB=$!
    train_tree tree_safe_slide_l0 safe_slide 0.5 "$GPU_C" 31942 &
    PC=$!
    wait $PCH; wait $PA; wait $PB; wait $PC
    eval_one tree_safe_slide "$GPU_A" &
    eval_one tree_struct_beta_ad "$GPU_B" &
    eval_one tree_safe_slide_l0 "$GPU_C" &
    eval_one chain_al_tv "$GPU_CHAIN" &
    wait
    summarize
    ;;
  *) echo "usage: $0 {all|setup|status}"; exit 2 ;;
esac
