#!/bin/bash
# Small-sample Tree_EAL_More_dense with the greedy one-hot group advance.
# Same mix, schedule and eval as the small Pure KL / Chain EAL+KL runs in
# checkpoints/small5_kl_chain_dense, so the three are directly comparable.
# EAL coefficient is raised to match Chain's draft-gradient level
# (see signal_check_greedy_tree.py).
set -euo pipefail

REPO=${REPO:-/home/lls/workspace/Cerebras_SD}
ROOT=${ROOT:-/mnt/ssd_ext/lls/cerebras_sd}
PY=${PY:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/python}
DS=${DS:-/mnt/ssd_ext/xth/conda_envs/longreason/bin/deepspeed}
BASE=${BASE:-$ROOT/models/qwen3-8b}
DRAFT=${DRAFT:-$ROOT/models/Qwen3-0.6B}
VAL=${VAL:-$ROOT/data/mixed_val_80.jsonl}
GPUS=${GPUS:-1,2}
EVAL_GPUS=${EVAL_GPUS:-1 2}
SEED=${SEED:-0}
EPOCHS=${EPOCHS:-8}
LR=${LR:-5e-6}
MAX_LEN=${MAX_LEN:-2048}
NUM_EVAL=${NUM_EVAL:-40}
SMALL_N=${SMALL_N:-16}
SIGMOID=${SIGMOID:-25.0}
TAG=${TAG:-tree_eal_greedy}
BENCH=mt_bench,gsm8k,humaneval,math500,mbpp

CKPT=$ROOT/checkpoints/small5_kl_chain_dense
LOGDIR=$ROOT/logs/small5_kl_chain_dense
MIX=$ROOT/data/aligned_mix/mix_small5_${SMALL_N}.jsonl
SAVE=$CKPT/$TAG
OUT=$CKPT/eval_t1_eagle

export HF_HOME=${HF_HOME:-$ROOT/hf}
export WANDB_MODE=offline
export WANDB_DIR=$LOGDIR/wandb
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$REPO"
"$PY" -c 'import ast; ast.parse(open("sdpo/small_lm_model.py").read())'

IFS=',' read -ra ids <<< "$GPUS"
NGPU=${#ids[@]}
ACCUM=$(( 8 / NGPU ))
NTRAIN=$(wc -l < "$MIX")

if [ ! -f "$SAVE/state_$((EPOCHS-1))/pytorch_model.bin" ]; then
  rm -rf "$SAVE"; mkdir -p "$SAVE"
  "$PY" - "$SAVE/ds_train.json" "$NGPU" "$ACCUM" "$NTRAIN" "$EPOCHS" "$LR" <<'PY'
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
print(f"ngpu={ngpu} accum={accum} eff={accum*ngpu} steps={opt_steps} lr={lr}")
PY
  echo "[train] $TAG sigmoid=$SIGMOID $(date -Is)" | tee -a "$LOGDIR/orchestrator.log"
  LR="$LR" "$DS" --master_port 32211 --include "localhost:$GPUS" \
    sdpo/main_small_lm.py \
    --basepath "$BASE" --draftpath "$DRAFT" \
    --trainpath "$MIX" --testpath "$VAL" \
    --deepspeed_config "$SAVE/ds_train.json" --savedir "$SAVE" \
    --anchor kl --aux_loss greedy_tree_eal_more_dense_t1 --sigmoid_coef "$SIGMOID" \
    --anchor_weight none --aux_weight pow08 \
    --altree_topk 4,3,2,1,1,1,1 \
    --T_max 0.1 --T_min 0.1 --prob_T_max 1.0 --prob_T_min 0.1 \
    --gamma 7 --lr "$LR" --max_len "$MAX_LEN" --num_epochs "$EPOCHS" \
    --seed "$SEED" > "$LOGDIR/${TAG}_train.log" 2>&1
  echo "[train] $TAG done $(date -Is)" | tee -a "$LOGDIR/orchestrator.log"
fi

LAST=$SAVE/state_$((EPOCHS-1))
STRIPPED=${LAST}_stripped
if [ ! -f "$STRIPPED/config.json" ]; then
  "$PY" - "$LAST" "$STRIPPED" "$DRAFT" <<'PY'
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
fi

read -ra eg <<< "$EVAL_GPUS"
run_eval() {
  local split=$1 data_dir=$2 n=$3 gpu=$4
  local tag=${TAG}_${split}_tree_greedy_eagle_t1.0
  [ -f "$OUT/$tag.json" ] && return 0
  CUDA_VISIBLE_DEVICES=$gpu "$PY" -u sdpo/eval_small_lm_tree.py \
    --base-model-path "$BASE" --draft-model-path "$STRIPPED" \
    --bench-name "$BENCH" --data-dir "$data_dir" \
    --gamma 7 --top-k 4,3,2,1,1,1,1 --budget 128 --path-topk 4 \
    --max-new-tokens 256 --num-samples "$n" --temperature 1.0 --seed 0 \
    --draft-mode argmax --verify-mode eagle \
    --tag "$tag" --output-dir "$OUT" > "$LOGDIR/eval_${TAG}_${split}.log" 2>&1
}
run_eval test "$REPO/data" "$NUM_EVAL" "${eg[0]}" &
run_eval train "$CKPT/train_questions" "$SMALL_N" "${eg[1]:-${eg[0]}}" &
wait

"$PY" - "$CKPT" "$LOGDIR" "$EPOCHS" "$TAG" "$SIGMOID" <<'PY' | tee -a "$LOGDIR/orchestrator.log"
import json, os, sys
ckpt, logdir, epochs, newtag, sig = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], float(sys.argv[5])
coef = {"pure_kl": 0.0, "chain_eal_kl": 10.0, "tree_eal_more_dense": 10.0, newtag: sig}
print("=== small: greedy draft | T=1 EAGLE one-hot | tree mean alpha ===")
for tag, c in coef.items():
    text = open(os.path.join(logdir, f"{tag}_train.log"), errors="replace").read().replace("\r", "\n")
    kl = aux = None
    for line in text.splitlines():
        if line.startswith(f"  epoch {epochs-1} | eagle_loss:"):
            kl = float(line.split(":")[-1])
        if line.startswith(f"  epoch {epochs-1} | aux_loss:"):
            aux = float(line.split(":")[-1])
    if kl is not None and aux is not None:
        print(f"{tag}: KL={kl:.4f} E[L]={-aux:.3f} coef={c:g} weighted_EAL/KL={c*abs(aux)/kl:.1f}")
benches = ["mt_bench", "gsm8k", "humaneval", "math500", "mbpp"]
for split in ("train", "test"):
    print(f"-- {split} --")
    for tag in coef:
        path = os.path.join(ckpt, "eval_t1_eagle", f"{tag}_{split}_tree_greedy_eagle_t1.0.json")
        if not os.path.isfile(path):
            print(f"{tag}: NA"); continue
        res = json.load(open(path)).get("results", {})
        vals = [(res.get(b) or {}).get("tree", {}).get("mean_alpha") for b in benches]
        ok = [v for v in vals if isinstance(v, (int, float))]
        print(f"{tag:22s} avg={sum(ok)/len(ok):.3f} " +
              " ".join(f"{b}={v:.3f}" for b, v in zip(benches, vals) if v is not None))
PY
