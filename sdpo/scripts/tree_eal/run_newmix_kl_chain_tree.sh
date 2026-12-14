#!/bin/bash
# After the current old-mix Tree job releases the GPUs:
#   1. regenerate MATH-500 and MBPP answers and build the new mix
#   2. train Pure KL, Chain EAL+KL, and Tree_EAL_More_dense on that mix
#   3. eval all three with greedy draft, T=1, EAGLE one-hot verify
# Does not stop the currently running old-mix Tree training.
set -euo pipefail

REPO=${REPO:-/home/lls/workspace/Cerebras_SD}
ROOT=${ROOT:-/mnt/ssd_ext/lls/cerebras_sd}
PY=${PY:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/python}
DS=${DS:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/deepspeed}
BASE=${BASE:-$ROOT/models/qwen3-8b}
DRAFT=${DRAFT:-$ROOT/models/Qwen3-0.6B}
VAL=${VAL:-$ROOT/data/mixed_val_80.jsonl}
MIX=$ROOT/data/aligned_mix/mix_sg_gsm_he_mt_math_mbpp.jsonl
CKPT=$ROOT/checkpoints/newmix_kl_chain_tree
LOG=$ROOT/logs/newmix_kl_chain_tree
GPUS=${GPUS:-0,1,2,3}
NUM_EPOCHS=${NUM_EPOCHS:-3}
MAX_LEN=${MAX_LEN:-2048}
LR=${LR:-1e-6}
SEED=${SEED:-0}
NUM_EVAL=${NUM_EVAL:-40}
BENCH=mt_bench,gsm8k,humaneval,math500,mbpp

export HF_HOME=${HF_HOME:-$ROOT/hf}
export WANDB_MODE=offline
export WANDB_DIR=$LOG/wandb
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LR

mkdir -p "$CKPT" "$LOG" "$WANDB_DIR"
cd "$REPO"

log() { echo "$*" | tee -a "$LOG/orchestrator.log"; }

wait_gpus_free() {
  while true; do
    local busy=0 used
    while IFS=',' read -r idx used; do
      used=${used// /}
      used=${used%% *}
      if [ "${used:-0}" -gt 2500 ]; then busy=1; fi
    done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
    if [ "$busy" -eq 0 ]; then
      log "[wait] GPUs free $(date -Is)"
      return 0
    fi
    log "[wait] GPUs busy, sleep 120s $(date -Is)"
    sleep 120
  done
}

make_ds() {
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
eff = accum * ngpu
opt_steps = max(100, math.ceil(ntrain / eff) * nepoch)
cfg["scheduler"]["params"]["warmup_max_lr"] = float(os.environ.get("LR", "1e-6"))
cfg["scheduler"]["params"]["warmup_num_steps"] = min(200, max(50, opt_steps // 20))
cfg["scheduler"]["params"]["total_num_steps"] = opt_steps + 10
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
json.dump(cfg, open(out, "w"), indent=2)
print(f"wrote {out} ngpu={ngpu} accum={accum} eff={eff} steps={opt_steps}")
PY
}

regen_and_mix() {
  local math_out=$ROOT/data/aligned_mix/math500_qwen3_8b_regen.jsonl
  local mbpp_out=$ROOT/data/aligned_mix/mbpp_qwen3_8b_regen.jsonl
  if [ ! -f "$MIX" ]; then
    log "[regen] MATH-500 $(date -Is)"
    CUDA_VISIBLE_DEVICES=0 "$PY" -u sdpo/scripts/tree_eal/regen_math_mbpp.py \
      --model "$BASE" \
      --prompts "$ROOT/data/aligned_mix/math500_prompts.jsonl" \
      --out "$math_out" \
      > "$LOG/regen_math500.log" 2>&1
    log "[regen] MBPP $(date -Is)"
    CUDA_VISIBLE_DEVICES=0 "$PY" -u sdpo/scripts/tree_eal/regen_math_mbpp.py \
      --model "$BASE" \
      --prompts "$ROOT/data/aligned_mix/mbpp_prompts.jsonl" \
      --out "$mbpp_out" \
      > "$LOG/regen_mbpp.log" 2>&1
    "$PY" sdpo/scripts/tree_eal/build_mix_math_mbpp.py \
      --base-mix "$ROOT/data/aligned_mix/mix_sg_gsm_he_mt_40k.jsonl" \
      --math-regen "$math_out" \
      --mbpp-regen "$mbpp_out" \
      --out "$MIX" | tee -a "$LOG/orchestrator.log"
  else
    log "[mix] reuse $MIX"
  fi
}

train_chainlike() {
  local TAG=$1 ANCHOR=$2 AUX=$3 SIG=$4 PORT=$5
  local SAVE=$CKPT/$TAG
  if [ -f "$SAVE/state_2/pytorch_model.bin" ] || [ -f "$SAVE/hf_epoch_2/config.json" ]; then
    log "[train] skip $TAG"
    return 0
  fi
  local NTRAIN DS_CFG rc=0 NGPU
  NTRAIN=$(wc -l < "$MIX")
  IFS=',' read -ra IDS <<< "$GPUS"
  NGPU=${#IDS[@]}
  rm -rf "$SAVE"; mkdir -p "$SAVE"
  DS_CFG=$SAVE/ds_train.json
  make_ds "$DS_CFG" "$NGPU" "$NTRAIN"
  log "[train] $TAG anchor=$ANCHOR aux=$AUX sigmoid=$SIG gpus=$GPUS $(date -Is)"
  "$DS" --master_port "$PORT" --include "localhost:$GPUS" \
    sdpo/main_small_lm.py \
    --basepath "$BASE" --draftpath "$DRAFT" \
    --trainpath "$MIX" --testpath "$VAL" \
    --deepspeed_config "$DS_CFG" --savedir "$SAVE" \
    --anchor "$ANCHOR" --aux_loss "$AUX" --sigmoid_coef "$SIG" \
    --anchor_weight none --aux_weight pow08 \
    --T_max 0.1 --T_min 0.1 --prob_T_max 1.0 --prob_T_min 0.1 \
    --gamma 7 --lr "$LR" --max_len "$MAX_LEN" --num_epochs "$NUM_EPOCHS" \
    --seed "$SEED" \
    > "$LOG/${TAG}_train.log" 2>&1 || rc=$?
  log "[train] $TAG exit=$rc $(date -Is)"
  return "$rc"
}

train_tree() {
  local TAG=tree_eal_more_dense
  local SAVE=$CKPT/$TAG
  # Dense residual Tree EAL is trained by the chain trainer: every position,
  # prefill logits only, no tree rollout and no target tree forward.
  if [ -f "$SAVE/state_2/pytorch_model.bin" ] || [ -f "$SAVE/hf_epoch_2/config.json" ]; then
    log "[train] skip $TAG"
    return 0
  fi
  local NTRAIN DS_CFG rc=0 NGPU
  NTRAIN=$(wc -l < "$MIX")
  IFS=',' read -ra IDS <<< "$GPUS"
  NGPU=${#IDS[@]}
  rm -rf "$SAVE"; mkdir -p "$SAVE"
  DS_CFG=$SAVE/ds_train.json
  make_ds "$DS_CFG" "$NGPU" "$NTRAIN"
  log "[train] $TAG Tree_EAL_More_dense KL+dense residual EAL sigmoid=10 gpus=$GPUS $(date -Is)"
  "$DS" --master_port 32161 --include "localhost:$GPUS" \
    sdpo/main_small_lm.py \
    --basepath "$BASE" --draftpath "$DRAFT" \
    --trainpath "$MIX" --testpath "$VAL" \
    --deepspeed_config "$DS_CFG" --savedir "$SAVE" \
    --anchor kl --aux_loss tree_eal_more_dense --sigmoid_coef 10.0 \
    --anchor_weight none --aux_weight pow08 \
    --altree_topk 4,3,2,1,1,1,1 \
    --T_max 0.1 --T_min 0.1 --prob_T_max 1.0 --prob_T_min 0.1 \
    --gamma 7 --lr "$LR" --max_len "$MAX_LEN" --num_epochs "$NUM_EPOCHS" \
    --seed "$SEED" \
    > "$LOG/${TAG}_train.log" 2>&1 || rc=$?
  log "[train] $TAG exit=$rc $(date -Is)"
  return "$rc"
}

strip_chain() {
  local RAW=$1 OUT=$2
  [ -f "$OUT/config.json" ] && return 0
  "$PY" - "$RAW" "$OUT" "$DRAFT" <<'PY'
import os, shutil, sys, torch
from transformers import AutoConfig, AutoModelForCausalLM
ck, out, draft = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
sd = torch.load(os.path.join(ck, "pytorch_model.bin"), map_location="cpu")
out_sd = {}
for k, v in sd.items():
    nk = k
    for p in ("module.", "draft_model.", "draft.base.", "draft."):
        if nk.startswith(p):
            nk = nk[len(p):]
            break
    out_sd[nk] = v
cfg = AutoConfig.from_pretrained(draft, trust_remote_code=True)
m = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
m.load_state_dict(out_sd, strict=False)
m.save_pretrained(out)
for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
             "generation_config.json", "chat_template.jinja"):
    src, dst = os.path.join(draft, name), os.path.join(out, name)
    if os.path.isfile(src) and not os.path.isfile(dst):
        shutil.copy2(src, dst)
print(out)
PY
}

draft_of() {
  local SAVE=$1
  if [ -f "$SAVE/hf_epoch_2/config.json" ]; then
    echo "$SAVE/hf_epoch_2"; return 0
  fi
  if [ -f "$SAVE/state_2/pytorch_model.bin" ]; then
    strip_chain "$SAVE/state_2" "$SAVE/state_2_stripped" >/dev/null
    echo "$SAVE/state_2_stripped"; return 0
  fi
  return 1
}

eval_one() {
  local tag=$1 draft=$2 gpu=$3
  local outdir=$CKPT/eval_t1_eagle
  local out=$outdir/${tag}_tree_greedy_eagle_t1.0.json
  if [ -f "$out" ]; then
    log "[eval] skip $tag"; return 0
  fi
  mkdir -p "$outdir"
  log "[eval] $tag draft=$draft gpu=$gpu $(date -Is)"
  CUDA_VISIBLE_DEVICES=$gpu "$PY" -u sdpo/eval_small_lm_tree.py \
    --base-model-path "$BASE" --draft-model-path "$draft" \
    --bench-name "$BENCH" --data-dir "$REPO/data" \
    --gamma 7 --top-k 4,3,2,1,1,1,1 --budget 128 --path-topk 4 \
    --max-new-tokens 256 --num-samples "$NUM_EVAL" --temperature 1.0 --seed 0 \
    --draft-mode argmax --verify-mode eagle \
    --tag "${tag}_tree_greedy_eagle_t1.0" --output-dir "$outdir" \
    > "$LOG/eval_${tag}.log" 2>&1
  log "[eval] $tag exit=$? $(date -Is)"
}

summarize() {
  "$PY" - "$CKPT" <<'PY' | tee -a "$LOG/orchestrator.log"
import json, os, sys
ckpt = sys.argv[1]
benches = ["mt_bench", "gsm8k", "humaneval", "math500", "mbpp"]
print("=== new mix | greedy draft | T=1 EAGLE one-hot ===")
rows = []
for tag in ("pure_kl", "chain_eal_kl", "tree_eal_more_dense"):
    path = os.path.join(ckpt, "eval_t1_eagle", f"{tag}_tree_greedy_eagle_t1.0.json")
    if not os.path.isfile(path):
        print(f"{tag}: NA"); continue
    res = json.load(open(path)).get("results", {})
    vals = []
    bits = []
    for b in benches:
        v = (res.get(b) or {}).get("tree", {}).get("mean_alpha")
        bits.append(f"{b}={None if v is None else round(v, 3)}")
        if isinstance(v, (int, float)):
            vals.append(v)
    avg = sum(vals) / len(vals) if vals else float("nan")
    rows.append((avg, tag))
    print(f"{tag} avg={avg:.3f} " + " ".join(bits))
print("--- ranking ---")
for avg, tag in sorted(rows, reverse=True):
    print(f"  {avg:.3f}  {tag}")
PY
}

log "[start] $(date -Is)"
wait_gpus_free
regen_and_mix
train_chainlike pure_kl kl none 0.0 32171
train_chainlike chain_eal_kl kl al_tv 10.0 32172
train_tree

wait_gpus_free
KL_DRAFT=$(draft_of "$CKPT/pure_kl")
CH_DRAFT=$(draft_of "$CKPT/chain_eal_kl")
TR_DRAFT=$(draft_of "$CKPT/tree_eal_more_dense")
eval_one pure_kl "$KL_DRAFT" 0 &
eval_one chain_eal_kl "$CH_DRAFT" 1 &
eval_one tree_eal_more_dense "$TR_DRAFT" 2 &
wait
summarize
log "[done] $(date -Is)"
