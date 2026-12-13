#!/bin/bash
# Small overfit gate: Tree = dense_tree + greedy + KL=0.1 vs Chain al_tv.
# dense_tree: EAL=Σ_v min(p,q)(1+EAL_child(v))  (Chain identity through tree).
# Pass before 40k (run_tree_dense_tree_vs_chain_a6000.sh):
#   1) Tree avg greedy+RSD α > Chain by ~0.05+
#   2) train analytic E[L] does not collapse; zero-rate stays low
#
# Usage:
#   bash sdpo/scripts/tree_eal/run_small_overfit_dense_branch_vs_chain.sh all
#   bash sdpo/scripts/tree_eal/run_small_overfit_dense_branch_vs_chain.sh status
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
# Matched KL:EAL ≈ TREE_KL:1  → sigmoid ≈ 1/TREE_KL
CHAIN_SIGMOID=${CHAIN_SIGMOID:-10.0}
CHAIN_GPU=${CHAIN_GPU:-2}
TREE_GPU=${TREE_GPU:-1}
EVAL_GPUS=${EVAL_GPUS:-1,2}

CKPT=$ROOT/checkpoints/small_overfit_dense_branch_g3k2
LOG=$ROOT/logs/small_overfit_dense_branch_g3k2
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
    log "[data] reuse $MIX ($(wc -l < "$MIX") lines)"; return 0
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
  log "[data] wrote $MIX"
}

make_ds () {
  local OUT=$1 NGPU=$2 NTRAIN=$3
  "$PY" - "$OUT" "$NGPU" "$NTRAIN" "$NUM_EPOCHS" <<'PY'
import json, sys, math, os
out, ngpu, ntrain, nepoch = sys.argv[1:5]
ngpu, ntrain, nepoch = int(ngpu), int(ntrain), int(nepoch)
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
# small_overfit_dense_branch_g3k2
- Tree: sample_rsd + objective=dense_tree + greedy expand, KL=$TREE_KL
- Chain: al_tv + KL sigmoid=$CHAIN_SIGMOID (≈ ${TREE_KL}:1)
- n=$N_TRAIN max_len=$MAX_LEN epochs=$NUM_EPOCHS lr=$LR γ=3 k=2,2,1 path_topk=4
- Eval: draft=argmax verify=rsd budget=10
- Gate: Tree-Chain α > +0.05 AND train E[L] stable (no collapse / low zero%)
EOF
  log "[setup] TREE_KL=$TREE_KL CHAIN_SIGMOID=$CHAIN_SIGMOID CKPT=$CKPT"
}

train_chain () {
  local TAG=chain_al_tv
  local SAVE=$CKPT/$TAG
  if [ -f "$SAVE/state_$((NUM_EPOCHS-1))/pytorch_model.bin" ] || \
     [ -f "$SAVE/state_11_stripped/config.json" ] || \
     [ -f "$SAVE/hf_epoch_$((NUM_EPOCHS-1))/config.json" ]; then
    log "[train] skip $TAG (finished)"; return 0
  fi
  rm -rf "$SAVE"; mkdir -p "$SAVE"
  make_ds "$SAVE/ds_train.json" 1 "$N_TRAIN"
  log "[train] $TAG sigmoid=$CHAIN_SIGMOID gpu=$CHAIN_GPU $(date -Is)"
  "$DS" --master_port 31921 --include "localhost:$CHAIN_GPU" \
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
  local TAG=tree_dense_tree
  local SAVE=$CKPT/$TAG
  if [ -f "$SAVE/hf_epoch_$((NUM_EPOCHS-1))/config.json" ]; then
    log "[train] skip $TAG (finished)"; return 0
  fi
  rm -rf "$SAVE"; mkdir -p "$SAVE"
  make_ds "$SAVE/ds_train.json" 1 "$N_TRAIN"
  log "[train] $TAG dense_tree+greedy KL=$TREE_KL gpu=$TREE_GPU $(date -Is)"
  "$DS" --master_port 31922 --include "localhost:$TREE_GPU" \
    sdpo/main_small_lm_tree_v2.py \
    --basepath "$BASE" --draftpath "$DRAFT" \
    --trainpath "$MIX" --testpath "$VAL" \
    --deepspeed_config "$SAVE/ds_train.json" --savedir "$SAVE" \
    --top_k_per_depth 2,2,1 --tree_budget 0 \
    --eal_mode sample_rsd --sample_rsd_objective dense_tree \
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
  local SAVE=$CKPT/$TAG DRAFT_CKPT OUT
  DRAFT_CKPT=$(find_hf_draft "$SAVE") || { log "[eval] no ckpt $TAG"; return 1; }
  OUT=$CKPT/eval_tree_greedy_rsd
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
  "$PY" - "$CKPT" "$LOG" <<'PY'
import glob, json, os, re, sys, statistics as st
ckpt, logdir = sys.argv[1], sys.argv[2]
print("=== small_overfit_dense_branch γ=3 k=2,2,1 | train=dense_tree+greedy | eval=greedy+RSD ===")
# Train health from tree log
tlog = os.path.join(logdir, "tree_dense_tree_train.log")
if os.path.isfile(tlog):
    text = open(tlog, errors="replace").read().replace("\r", "\n")
    eals = [float(x) for x in re.findall(
        r"analytic_accepted_length=([0-9.eE+-]+)", text)]
    ep = re.findall(r"epoch (\d+) \| total=.*?analytic_E\[L\]=([0-9.eE+-]+)", text)
    if eals:
        z = sum(1 for v in eals if v <= 1e-6) / len(eals)
        print(f"train health: n={len(eals)} mean_E={st.mean(eals):.3f} "
              f"zero%={100*z:.1f} lastE={eals[-1]:.3f}")
        if z > 0.15:
            print("  WARN: zero-rate high (>15%) — do not scale to 40k")
        if ep:
            e0 = float(ep[0][1]); eN = float(ep[-1][1])
            print(f"  epoch E[L]: first={e0:.3f} last={eN:.3f} delta={eN-e0:+.3f}")
            if eN < e0 - 0.3:
                print("  WARN: train E[L] dropped >0.3 — do not scale to 40k")
rows = []
for tag in ("tree_dense_tree", "chain_al_tv"):
    paths = sorted(glob.glob(f"{ckpt}/eval_tree_greedy_rsd/{tag}_tree_greedy_rsd*.json"))
    if not paths:
        print(f"{tag}: no eval"); continue
    res = json.load(open(paths[-1])).get("results", {})
    alphas = []
    for bench, v in res.items():
        if not isinstance(v, dict):
            continue
        a = (v.get("tree") or {}).get("mean_alpha")
        if a is not None:
            alphas.append((bench, float(a)))
    if not alphas:
        print(f"{tag}: no tree alpha"); continue
    avg = sum(a for _, a in alphas) / len(alphas)
    detail = ", ".join(f"{b}={a:.3f}" for b, a in alphas)
    print(f"{tag}: avg={avg:.3f}  ({detail})")
    rows.append((tag, avg))
print("--- ranking ---")
for tag, avg in sorted(rows, key=lambda x: -x[1]):
    print(f"  {avg:.3f}  {tag}")
if len(rows) == 2:
    d = {t: a for t, a in rows}
    gap = d.get("tree_dense_tree", 0) - d.get("chain_al_tv", 0)
    print(f"Tree - Chain = {gap:+.3f}  ({'PASS' if gap > 0.05 else 'FAIL / weak' if gap > 0 else 'FAIL'})")
PY
}

status () {
  echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  echo "=== procs ==="; ps -ef | grep -E 'tree_dense_tree|small_overfit_dense_branch' | grep -v grep || true
  for t in tree_dense_tree chain_al_tv; do
    f="$LOG/${t}_train.log"
    [ -f "$f" ] && { echo "--- $t ---"; tr '\r' '\n' < "$f" | grep -E 'epoch [0-9]+ \| total|analytic_E|Saved HF' | tail -n 8; }
  done
  summarize || true
}

case "$PHASE" in
  setup) make_mix; setup ;;
  train)
    make_mix; setup
    train_chain &
    train_tree &
    wait
    ;;
  eval)
    IFS=',' read -ra EG <<< "$EVAL_GPUS"
    eval_one tree_dense_tree "${EG[0]}" &
    eval_one chain_al_tv "${EG[1]:-${EG[0]}}" &
    wait
    summarize
    ;;
  status) status ;;
  all)
    make_mix; setup
    train_chain &
    train_tree &
    wait
    IFS=',' read -ra EG <<< "$EVAL_GPUS"
    eval_one tree_dense_tree "${EG[0]}" &
    eval_one chain_al_tv "${EG[1]:-${EG[0]}}" &
    wait
    summarize
    ;;
  *) echo "usage: $0 {all|setup|train|eval|status}"; exit 2 ;;
esac
