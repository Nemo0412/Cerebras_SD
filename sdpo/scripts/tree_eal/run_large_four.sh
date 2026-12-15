#!/bin/bash
# Full new mix (gsm8k / humaneval / mt_bench + MATH-500 + MBPP regen):
# Pure KL, Chain EAL+KL, sample_Tree_EAL_More_dense+KL,
# greedy_Tree_EAL_More_dense_T1+KL. Then greedy draft / T=1 EAGLE eval of all
# four on the 5 test benches and on train prompts.
# Waits for WAIT_PID (the small greedy run) so GPUs are free.
set -euo pipefail

REPO=${REPO:-/home/lls/workspace/Cerebras_SD}
ROOT=${ROOT:-/mnt/ssd_ext/lls/cerebras_sd}
PY=${PY:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/python}
DS=${DS:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/deepspeed}
BASE=${BASE:-$ROOT/models/qwen3-8b}
DRAFT=${DRAFT:-$ROOT/models/Qwen3-0.6B}
VAL=${VAL:-$ROOT/data/mixed_val_80.jsonl}
GPUS=${GPUS:-0,1,2,3}
SEED=${SEED:-0}
EPOCHS=${EPOCHS:-3}
LR=${LR:-1e-6}
MAX_LEN=${MAX_LEN:-2048}
NUM_EVAL=${NUM_EVAL:-40}
WAIT_PID=${WAIT_PID:-}
BENCH=mt_bench,gsm8k,humaneval,math500,mbpp

CKPT=$ROOT/checkpoints/newmix_kl_chain_sample_greedy
LOGDIR=$ROOT/logs/newmix_kl_chain_sample_greedy
MIX=$ROOT/data/aligned_mix/mix_sg_gsm_he_mt_math_mbpp.jsonl
OUT=$CKPT/eval_t1_eagle

# tag  aux_loss  sigmoid_coef  master_port
RUNS=(
  "pure_kl none 0.0 32301"
  "chain_eal_kl al_tv 10.0 32302"
  "sample_tree_eal_more_dense sample_tree_eal_more_dense 10.0 32303"
  "greedy_tree_eal_more_dense greedy_tree_eal_more_dense_t1 25.0 32304"
)

export HF_HOME=${HF_HOME:-$ROOT/hf}
export WANDB_MODE=offline
export WANDB_DIR=$LOGDIR/wandb
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$CKPT" "$LOGDIR" "$WANDB_DIR" "$OUT"
cd "$REPO"
ORCH=$LOGDIR/orchestrator.log
note() { echo "$* $(date -Is)" | tee -a "$ORCH"; }

if [ -n "$WAIT_PID" ]; then
  note "[wait] pid $WAIT_PID"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi
"$PY" -c 'import ast; ast.parse(open("sdpo/small_lm_model.py").read()); ast.parse(open("sdpo/main_small_lm.py").read())'

if [ ! -f "$MIX" ]; then
  "$PY" sdpo/scripts/tree_eal/build_mix_math_mbpp.py \
    --base-mix "$ROOT/data/aligned_mix/mix_sg_gsm_he_mt_40k.jsonl" \
    --math-regen "$ROOT/data/aligned_mix/math500_qwen3_8b_regen.jsonl" \
    --mbpp-regen "$ROOT/data/aligned_mix/mbpp_qwen3_8b_regen.jsonl" \
    --out "$MIX" | tee -a "$ORCH"
fi
NTRAIN=$(wc -l < "$MIX")
note "[mix] $MIX rows=$NTRAIN"

"$PY" - "$MIX" "$CKPT/train_questions" "$NUM_EVAL" <<'PY' | tee -a "$ORCH"
import json, os, sys
mix, outdir, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
buckets = {k: [] for k in ["mt_bench", "gsm8k", "humaneval", "math500", "mbpp"]}
for line in open(mix):
    row = json.loads(line)
    src = row.get("source")
    if src in buckets and len(buckets[src]) < n:
        buckets[src].append({"question_id": row["id"], "category": src,
                             "turns": [row["conversations"][0]["value"]]})
for src, rows in buckets.items():
    path = os.path.join(outdir, src, "question.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("[train_questions]", src, len(rows))
PY

IFS=',' read -ra gpu_ids <<< "$GPUS"
NGPU=${#gpu_ids[@]}
ACCUM=$(( 8 / NGPU ))

for spec in "${RUNS[@]}"; do
  read -r tag aux sig port <<< "$spec"
  save=$CKPT/$tag
  if [ -f "$save/state_$((EPOCHS-1))/pytorch_model.bin" ]; then
    note "[train] skip $tag"; continue
  fi
  rm -rf "$save"; mkdir -p "$save"
  "$PY" - "$save/ds_train.json" "$NGPU" "$ACCUM" "$NTRAIN" "$EPOCHS" "$LR" <<'PY'
import json, math, sys
out, ngpu, accum, ntrain, nepoch, lr = sys.argv[1:7]
ngpu, accum, ntrain, nepoch = int(ngpu), int(accum), int(ntrain), int(nepoch)
base = ("sdpo/scripts/tree_eal/ds_zero2_a100_4gpu.json" if ngpu >= 4
        else "sdpo/scripts/tree_eal/ds_zero2_a100_2gpu.json" if ngpu >= 2
        else "sdpo/scripts/tree_eal/ds_zero2_a100_1gpu.json")
cfg = json.load(open(base))
cfg["train_micro_batch_size_per_gpu"] = 1
cfg["gradient_accumulation_steps"] = accum
cfg["gradient_clipping"] = 1.0
opt_steps = max(20, math.ceil(ntrain / (accum * ngpu)) * nepoch)
cfg["scheduler"]["params"]["warmup_max_lr"] = float(lr)
cfg["scheduler"]["params"]["warmup_num_steps"] = min(20, max(2, opt_steps // 10))
cfg["scheduler"]["params"]["total_num_steps"] = opt_steps + 5
json.dump(cfg, open(out, "w"), indent=2)
PY
  note "[train] $tag aux=$aux sigmoid=$sig lr=$LR epochs=$EPOCHS"
  rc=0
  LR="$LR" "$DS" --master_port "$port" --include "localhost:$GPUS" \
    sdpo/main_small_lm.py \
    --basepath "$BASE" --draftpath "$DRAFT" \
    --trainpath "$MIX" --testpath "$VAL" \
    --deepspeed_config "$save/ds_train.json" --savedir "$save" \
    --anchor kl --aux_loss "$aux" --sigmoid_coef "$sig" \
    --anchor_weight none --aux_weight pow08 \
    --altree_topk 4,3,2,1,1,1,1 \
    --T_max 0.1 --T_min 0.1 --prob_T_max 1.0 --prob_T_min 0.1 \
    --gamma 7 --lr "$LR" --max_len "$MAX_LEN" --num_epochs "$EPOCHS" \
    --seed "$SEED" > "$LOGDIR/${tag}_train.log" 2>&1 || rc=$?
  note "[train] $tag exit=$rc"
done

strip() {
  local ck=$1 out=$2
  [ -f "$out/config.json" ] && return 0
  "$PY" - "$ck" "$out" "$DRAFT" <<'PY'
import os, shutil, sys, torch
from transformers import AutoConfig, AutoModelForCausalLM
ck, out, draft = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
sd = torch.load(os.path.join(ck, "pytorch_model.bin"), map_location="cpu")
out_sd = {}
for k, v in sd.items():
    for p in ("module.", "draft_model.", "draft.base.", "draft."):
        if k.startswith(p):
            k = k[len(p):]
            break
    out_sd[k] = v
m = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(draft, trust_remote_code=True))
m.load_state_dict(out_sd, strict=False)
m.save_pretrained(out)
for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
             "generation_config.json", "chat_template.jinja"):
    src = os.path.join(draft, name)
    if os.path.isfile(src):
        shutil.copy2(src, os.path.join(out, name))
PY
}

run_eval() {
  local tag=$1 draft=$2 split=$3 data_dir=$4 gpu=$5
  local name=${tag}_${split}_tree_greedy_eagle_t1.0
  [ -f "$OUT/$name.json" ] && return 0
  note "[eval] $tag $split gpu=$gpu"
  CUDA_VISIBLE_DEVICES=$gpu "$PY" -u sdpo/eval_small_lm_tree.py \
    --base-model-path "$BASE" --draft-model-path "$draft" \
    --bench-name "$BENCH" --data-dir "$data_dir" \
    --gamma 7 --top-k 4,3,2,1,1,1,1 --budget 128 --path-topk 4 \
    --max-new-tokens 256 --num-samples "$NUM_EVAL" --temperature 1.0 --seed 0 \
    --draft-mode argmax --verify-mode eagle \
    --tag "$name" --output-dir "$OUT" > "$LOGDIR/eval_${tag}_${split}.log" 2>&1 || true
}

for split in test train; do
  data_dir=$REPO/data
  [ "$split" = train ] && data_dir=$CKPT/train_questions
  i=0
  for spec in "${RUNS[@]}"; do
    read -r tag _ _ _ <<< "$spec"
    last=$CKPT/$tag/state_$((EPOCHS-1))
    if [ -f "$last/pytorch_model.bin" ]; then
      strip "$last" "${last}_stripped"
      run_eval "$tag" "${last}_stripped" "$split" "$data_dir" "${gpu_ids[$((i % NGPU))]}" &
    fi
    i=$((i + 1))
  done
  wait
done

"$PY" - "$CKPT" "$LOGDIR" "$EPOCHS" <<'PY' | tee -a "$ORCH"
import json, os, sys
ckpt, logdir, epochs = sys.argv[1], sys.argv[2], int(sys.argv[3])
coef = {"pure_kl": 0.0, "chain_eal_kl": 10.0,
        "sample_tree_eal_more_dense": 10.0, "greedy_tree_eal_more_dense": 25.0}
print("=== large: KL / EAL ===")
for tag, c in coef.items():
    path = os.path.join(logdir, f"{tag}_train.log")
    if not os.path.isfile(path):
        continue
    kl = aux = None
    for line in open(path, errors="replace").read().replace("\r", "\n").splitlines():
        if line.startswith(f"  epoch {epochs-1} | eagle_loss:"):
            kl = float(line.split(":")[-1])
        if line.startswith(f"  epoch {epochs-1} | aux_loss:"):
            aux = float(line.split(":")[-1])
    if kl is not None and aux is not None:
        print(f"{tag}: KL={kl:.4f} E[L]={-aux:.3f} coef={c:g} weighted_EAL/KL={c*abs(aux)/kl:.1f}")
benches = ["mt_bench", "gsm8k", "humaneval", "math500", "mbpp"]
print("=== greedy draft | T=1 EAGLE one-hot | tree mean alpha ===")
for split in ("train", "test"):
    print(f"-- {split} --")
    for tag in coef:
        path = os.path.join(ckpt, "eval_t1_eagle", f"{tag}_{split}_tree_greedy_eagle_t1.0.json")
        if not os.path.isfile(path):
            print(f"{tag}: NA"); continue
        res = json.load(open(path)).get("results", {})
        vals = [(res.get(b) or {}).get("tree", {}).get("mean_alpha") for b in benches]
        ok = [v for v in vals if isinstance(v, (int, float))]
        print(f"{tag:28s} avg={sum(ok)/max(len(ok),1):.3f} " +
              " ".join(f"{b}={v:.3f}" for b, v in zip(benches, vals) if v is not None))
PY
note "[done]"
