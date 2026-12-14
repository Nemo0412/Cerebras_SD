#!/bin/bash
# Small sample first: Pure KL, Chain EAL+KL, Tree_EAL_More_dense+KL.
# Confirm the KL : EAL coefficient and the realized loss ratio.
# If the three small trains and the greedy T=1 eval finish, do the same
# three on the full new mix.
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
SMALL_N=${SMALL_N:-16}
SMALL_EPOCHS=${SMALL_EPOCHS:-8}
SMALL_LR=${SMALL_LR:-5e-6}
LARGE_EPOCHS=${LARGE_EPOCHS:-3}
LARGE_LR=${LARGE_LR:-1e-6}
MAX_LEN=${MAX_LEN:-2048}
NUM_EVAL=${NUM_EVAL:-40}
SIGMOID=${SIGMOID:-10.0}
BENCH=mt_bench,gsm8k,humaneval,math500,mbpp

SMALL_CKPT=$ROOT/checkpoints/small5_kl_chain_dense
SMALL_LOG=$ROOT/logs/small5_kl_chain_dense
LARGE_CKPT=$ROOT/checkpoints/newmix_kl_chain_dense
LARGE_LOG=$ROOT/logs/newmix_kl_chain_dense
SMALL_MIX=$ROOT/data/aligned_mix/mix_small5_${SMALL_N}.jsonl
LARGE_MIX=$ROOT/data/aligned_mix/mix_sg_gsm_he_mt_math_mbpp.jsonl

export HF_HOME=${HF_HOME:-$ROOT/hf}
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$SMALL_CKPT" "$SMALL_LOG" "$LARGE_CKPT" "$LARGE_LOG"
cd "$REPO"

log() { echo "$*" | tee -a "$1"; }

make_ds() {
  local OUT=$1 NGPU=$2 NTRAIN=$3 NEPOCH=$4 LR=$5
  "$PY" - "$OUT" "$NGPU" "$NTRAIN" "$NEPOCH" "$LR" <<'PY'
import json, sys, math, os
out, ngpu, ntrain, nepoch, lr = sys.argv[1:6]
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
opt_steps = max(20, math.ceil(ntrain / eff) * nepoch)
cfg["scheduler"]["params"]["warmup_max_lr"] = float(lr)
cfg["scheduler"]["params"]["warmup_num_steps"] = min(20, max(2, opt_steps // 10))
cfg["scheduler"]["params"]["total_num_steps"] = opt_steps + 5
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
json.dump(cfg, open(out, "w"), indent=2)
print(f"wrote {out} ngpu={ngpu} accum={accum} eff={eff} steps={opt_steps} lr={lr}")
PY
}

regen_subset() {
  local n=$1 outdir=$2
  mkdir -p "$outdir"
  "$PY" - "$ROOT/data/aligned_mix/math500_prompts.jsonl" "$outdir/math_prompts.jsonl" "$n" <<'PY'
import json, sys
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = [json.loads(l) for l in open(src) if l.strip()][:n]
with open(dst, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(dst, len(rows))
PY
  "$PY" - "$ROOT/data/aligned_mix/mbpp_prompts.jsonl" "$outdir/mbpp_prompts.jsonl" "$n" <<'PY'
import json, sys
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = [json.loads(l) for l in open(src) if l.strip()][:n]
with open(dst, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(dst, len(rows))
PY
  if [ ! -f "$outdir/math_regen.jsonl" ] || [ "$(wc -l < "$outdir/math_regen.jsonl")" -lt "$n" ]; then
    CUDA_VISIBLE_DEVICES=0 "$PY" -u sdpo/scripts/tree_eal/regen_math_mbpp.py \
      --model "$BASE" --prompts "$outdir/math_prompts.jsonl" --out "$outdir/math_regen.jsonl"
  fi
  if [ ! -f "$outdir/mbpp_regen.jsonl" ] || [ "$(wc -l < "$outdir/mbpp_regen.jsonl")" -lt "$n" ]; then
    CUDA_VISIBLE_DEVICES=0 "$PY" -u sdpo/scripts/tree_eal/regen_math_mbpp.py \
      --model "$BASE" --prompts "$outdir/mbpp_prompts.jsonl" --out "$outdir/mbpp_regen.jsonl"
  fi
}

build_small_mix() {
  "$PY" - "$ROOT/data/aligned_mix/mix_sg_gsm_he_mt_40k.jsonl" \
    "$SMALL_LOG/regen/math_regen.jsonl" "$SMALL_LOG/regen/mbpp_regen.jsonl" \
    "$SMALL_MIX" "$SMALL_N" "$SEED" <<'PY'
import json, sys, random
base, math_p, mbpp_p, out, n, seed = sys.argv[1:7]
n, seed = int(n), int(seed)
by = {}
with open(base) as f:
    for line in f:
        row = json.loads(line)
        by.setdefault(row["source"], []).append(row)
rng = random.Random(seed)
picked = []
for source in ("gsm8k", "humaneval", "mt_bench"):
    rows = list(by[source])
    rng.shuffle(rows)
    picked.extend(rows[:n])
for path, source in ((math_p, "math500"), (mbpp_p, "mbpp")):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    for row in rows:
        picked.append({
            "id": row["id"],
            "conversations": row["conversations"],
            "source": row.get("source") or source,
        })
with open(out, "w") as f:
    for row in picked:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(out, len(picked))
PY
}

write_train_questions() {
  local mix=$1 outdir=$2 n=$3
  "$PY" - "$mix" "$outdir" "$n" <<'PY'
import json, os, sys
mix, outdir, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
want = ["mt_bench", "gsm8k", "humaneval", "math500", "mbpp"]
buckets = {k: [] for k in want}
with open(mix) as f:
    for line in f:
        row = json.loads(line)
        src = row.get("source")
        if src not in buckets or len(buckets[src]) >= n:
            continue
        prompt = row["conversations"][0]["value"]
        buckets[src].append({
            "question_id": row["id"],
            "category": src,
            "turns": [prompt],
        })
for src, rows in buckets.items():
    path = os.path.join(outdir, src, "question.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(src, len(rows), path)
PY
}

train_one() {
  local ckpt=$1 logdir=$2 tag=$3 anchor=$4 aux=$5 sig=$6 lr=$7 epochs=$8 port=$9
  local save=$ckpt/$tag
  if [ -f "$save/state_$((epochs-1))/pytorch_model.bin" ]; then
    log "$logdir/orchestrator.log" "[train] skip $tag"
    return 0
  fi
  local ntrain ds_cfg rc=0 ngpu
  ntrain=$(wc -l < "$TRAIN_MIX")
  IFS=',' read -ra ids <<< "$GPUS"
  ngpu=${#ids[@]}
  rm -rf "$save"
  mkdir -p "$save"
  ds_cfg=$save/ds_train.json
  make_ds "$ds_cfg" "$ngpu" "$ntrain" "$epochs" "$lr"
  log "$logdir/orchestrator.log" "[train] $tag anchor=$anchor aux=$aux sigmoid=$sig lr=$lr epochs=$epochs $(date -Is)"
  LR="$lr" "$DS" --master_port "$port" --include "localhost:$GPUS" \
    sdpo/main_small_lm.py \
    --basepath "$BASE" --draftpath "$DRAFT" \
    --trainpath "$TRAIN_MIX" --testpath "$VAL" \
    --deepspeed_config "$ds_cfg" --savedir "$save" \
    --anchor "$anchor" --aux_loss "$aux" --sigmoid_coef "$sig" \
    --anchor_weight none --aux_weight pow08 \
    --altree_topk 4,3,2,1,1,1,1 \
    --T_max 0.1 --T_min 0.1 --prob_T_max 1.0 --prob_T_min 0.1 \
    --gamma 7 --lr "$lr" --max_len "$MAX_LEN" --num_epochs "$epochs" \
    --seed "$SEED" \
    > "$logdir/${tag}_train.log" 2>&1 || rc=$?
  log "$logdir/orchestrator.log" "[train] $tag exit=$rc $(date -Is)"
  return "$rc"
}

strip_chain() {
  local raw=$1 out=$2
  [ -f "$out/config.json" ] && return 0
  "$PY" - "$raw" "$out" "$DRAFT" <<'PY'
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
  local save=$1 epochs=$2
  local last=$((epochs-1))
  if [ -f "$save/state_${last}/pytorch_model.bin" ]; then
    strip_chain "$save/state_${last}" "$save/state_${last}_stripped" >/dev/null
    echo "$save/state_${last}_stripped"
    return 0
  fi
  return 1
}

ratio_report() {
  local logdir=$1 epochs=$2
  "$PY" - "$logdir" "$epochs" "$SIGMOID" <<'PY' | tee -a "$logdir/orchestrator.log"
import json, os, sys
logdir, epochs, sig = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
print("=== KL / EAL ratio ===")
print(f"configured coefficient: total = KL + {sig:g} * aux, aux = -E[L]")
ok = True
for tag in ("pure_kl", "chain_eal_kl", "tree_eal_more_dense"):
    path = os.path.join(logdir, f"{tag}_train.log")
    text = open(path, errors="replace").read().replace("\r", "\n")
    eagle = aux = None
    for line in text.splitlines():
        if line.startswith(f"  epoch {epochs-1} | eagle_loss:"):
            eagle = float(line.split(":")[-1])
        if line.startswith(f"  epoch {epochs-1} | aux_loss:"):
            aux = float(line.split(":")[-1])
    if eagle is None or aux is None or not (eagle == eagle and aux == aux):
        print(f"{tag}: missing finite epoch losses")
        ok = False
        continue
    weighted = sig * abs(aux)
    ratio = weighted / eagle if eagle else float("inf")
    print(f"{tag}: KL={eagle:.4f} aux={aux:.4f} |{sig:g}*aux|={weighted:.4f} weighted_EAL/KL={ratio:.3f}")
    if tag == "pure_kl" and abs(aux) > 1e-6:
        print(f"{tag}: expected aux 0")
        ok = False
    if tag != "pure_kl" and (abs(aux) < 1e-4 or eagle <= 0):
        print(f"{tag}: EAL or KL term vanished")
        ok = False
print("ratio_ok" if ok else "ratio_bad")
PY
}

eval_one() {
  local logdir=$1 outdir=$2 tag=$3 draft=$4 gpu=$5 data_dir=$6 split=$7 n=$8
  local out=$outdir/${tag}_${split}_tree_greedy_eagle_t1.0.json
  if [ -f "$out" ]; then
    log "$logdir/orchestrator.log" "[eval] skip $tag $split"
    return 0
  fi
  mkdir -p "$outdir"
  log "$logdir/orchestrator.log" "[eval] $tag $split draft=$draft gpu=$gpu $(date -Is)"
  CUDA_VISIBLE_DEVICES=$gpu "$PY" -u sdpo/eval_small_lm_tree.py \
    --base-model-path "$BASE" --draft-model-path "$draft" \
    --bench-name "$BENCH" --data-dir "$data_dir" \
    --gamma 7 --top-k 4,3,2,1,1,1,1 --budget 128 --path-topk 4 \
    --max-new-tokens 256 --num-samples "$n" --temperature 1.0 --seed 0 \
    --draft-mode argmax --verify-mode eagle \
    --tag "${tag}_${split}_tree_greedy_eagle_t1.0" --output-dir "$outdir" \
    > "$logdir/eval_${tag}_${split}.log" 2>&1
  # eval writes tag.json, not the split name we check. Copy to the split path.
  if [ -f "$outdir/${tag}_${split}_tree_greedy_eagle_t1.0.json" ]; then
    :
  elif [ -f "$outdir/${tag}_${split}_tree_greedy_eagle_t1.0.json" ]; then
    :
  fi
  local produced=$outdir/${tag}_${split}_tree_greedy_eagle_t1.0.json
  if [ -f "$produced" ] && [ "$produced" != "$out" ]; then
    mv "$produced" "$out"
  fi
  log "$logdir/orchestrator.log" "[eval] $tag $split exit=$? $(date -Is)"
}

summarize() {
  local ckpt=$1 logdir=$2
  "$PY" - "$ckpt" <<'PY' | tee -a "$logdir/orchestrator.log"
import json, os, sys
ckpt = sys.argv[1]
benches = ["mt_bench", "gsm8k", "humaneval", "math500", "mbpp"]
print("=== greedy draft | T=1 EAGLE one-hot | tree mean alpha ===")
for split in ("train", "test"):
    print(f"-- {split} --")
    rows = []
    for tag in ("pure_kl", "chain_eal_kl", "tree_eal_more_dense"):
        path = os.path.join(ckpt, "eval_t1_eagle", f"{tag}_{split}_tree_greedy_eagle_t1.0.json")
        if not os.path.isfile(path):
            print(f"{tag}: NA")
            continue
        res = json.load(open(path)).get("results", {})
        vals, bits = [], []
        for b in benches:
            v = (res.get(b) or {}).get("tree", {}).get("mean_alpha")
            bits.append(f"{b}={None if v is None else round(v, 3)}")
            if isinstance(v, (int, float)):
                vals.append(v)
        avg = sum(vals) / len(vals) if vals else float("nan")
        rows.append((avg, tag))
        print(f"{tag} avg={avg:.3f} " + " ".join(bits))
    for avg, tag in sorted(rows, reverse=True):
        print(f"  {avg:.3f}  {tag}")
PY
}

run_phase() {
  local phase=$1 ckpt=$2 logdir=$3 mix=$4 epochs=$5 lr=$6 train_dir=$7 train_n=$8
  TRAIN_MIX=$mix
  export WANDB_DIR=$logdir/wandb
  mkdir -p "$WANDB_DIR"
  log "$logdir/orchestrator.log" "[phase] $phase mix=$mix n=$(wc -l < "$mix") $(date -Is)"
  train_one "$ckpt" "$logdir" pure_kl kl none 0.0 "$lr" "$epochs" 32201
  train_one "$ckpt" "$logdir" chain_eal_kl kl al_tv "$SIGMOID" "$lr" "$epochs" 32202
  train_one "$ckpt" "$logdir" tree_eal_more_dense kl tree_eal_more_dense "$SIGMOID" "$lr" "$epochs" 32203
  ratio_report "$logdir" "$epochs"
  local kl ch tr
  kl=$(draft_of "$ckpt/pure_kl" "$epochs")
  ch=$(draft_of "$ckpt/chain_eal_kl" "$epochs")
  tr=$(draft_of "$ckpt/tree_eal_more_dense" "$epochs")
  eval_one "$logdir" "$ckpt/eval_t1_eagle" pure_kl "$kl" 0 "$REPO/data" test "$NUM_EVAL" &
  eval_one "$logdir" "$ckpt/eval_t1_eagle" chain_eal_kl "$ch" 1 "$REPO/data" test "$NUM_EVAL" &
  eval_one "$logdir" "$ckpt/eval_t1_eagle" tree_eal_more_dense "$tr" 2 "$REPO/data" test "$NUM_EVAL" &
  wait
  eval_one "$logdir" "$ckpt/eval_t1_eagle" pure_kl "$kl" 0 "$train_dir" train "$train_n" &
  eval_one "$logdir" "$ckpt/eval_t1_eagle" chain_eal_kl "$ch" 1 "$train_dir" train "$train_n" &
  eval_one "$logdir" "$ckpt/eval_t1_eagle" tree_eal_more_dense "$tr" 2 "$train_dir" train "$train_n" &
  wait
  summarize "$ckpt" "$logdir"
}

# eval_small_lm_tree writes <tag>.json. The tag already includes the split,
# so the produced file name matches the path eval_one checks.
log "$SMALL_LOG/orchestrator.log" "[start] small then large $(date -Is)"
"$PY" -c 'import ast; ast.parse(open("sdpo/small_lm_model.py").read())'
regen_subset "$SMALL_N" "$SMALL_LOG/regen"
build_small_mix
write_train_questions "$SMALL_MIX" "$SMALL_CKPT/train_questions" "$SMALL_N"
run_phase small "$SMALL_CKPT" "$SMALL_LOG" "$SMALL_MIX" "$SMALL_EPOCHS" "$SMALL_LR" \
  "$SMALL_CKPT/train_questions" "$SMALL_N"

if ! grep -q "ratio_ok" "$SMALL_LOG/orchestrator.log"; then
  log "$SMALL_LOG/orchestrator.log" "[stop] small ratio check failed; large scale not started"
  exit 1
fi
for tag in pure_kl chain_eal_kl tree_eal_more_dense; do
  for split in train test; do
    f=$SMALL_CKPT/eval_t1_eagle/${tag}_${split}_tree_greedy_eagle_t1.0.json
    if [ ! -f "$f" ]; then
      log "$SMALL_LOG/orchestrator.log" "[stop] missing $f; large scale not started"
      exit 1
    fi
  done
done

log "$LARGE_LOG/orchestrator.log" "[start] large $(date -Is)"
if [ ! -f "$LARGE_MIX" ]; then
  log "$LARGE_LOG/orchestrator.log" "[regen] MATH-500 $(date -Is)"
  CUDA_VISIBLE_DEVICES=0 "$PY" -u sdpo/scripts/tree_eal/regen_math_mbpp.py \
    --model "$BASE" \
    --prompts "$ROOT/data/aligned_mix/math500_prompts.jsonl" \
    --out "$ROOT/data/aligned_mix/math500_qwen3_8b_regen.jsonl" \
    > "$LARGE_LOG/regen_math500.log" 2>&1
  log "$LARGE_LOG/orchestrator.log" "[regen] MBPP $(date -Is)"
  CUDA_VISIBLE_DEVICES=0 "$PY" -u sdpo/scripts/tree_eal/regen_math_mbpp.py \
    --model "$BASE" \
    --prompts "$ROOT/data/aligned_mix/mbpp_prompts.jsonl" \
    --out "$ROOT/data/aligned_mix/mbpp_qwen3_8b_regen.jsonl" \
    > "$LARGE_LOG/regen_mbpp.log" 2>&1
  "$PY" sdpo/scripts/tree_eal/build_mix_math_mbpp.py \
    --base-mix "$ROOT/data/aligned_mix/mix_sg_gsm_he_mt_40k.jsonl" \
    --math-regen "$ROOT/data/aligned_mix/math500_qwen3_8b_regen.jsonl" \
    --mbpp-regen "$ROOT/data/aligned_mix/mbpp_qwen3_8b_regen.jsonl" \
    --out "$LARGE_MIX" | tee -a "$LARGE_LOG/orchestrator.log"
fi
write_train_questions "$LARGE_MIX" "$LARGE_CKPT/train_questions" "$NUM_EVAL"
run_phase large "$LARGE_CKPT" "$LARGE_LOG" "$LARGE_MIX" "$LARGE_EPOCHS" "$LARGE_LR" \
  "$LARGE_CKPT/train_questions" "$NUM_EVAL"
log "$LARGE_LOG/orchestrator.log" "[done] $(date -Is)"
log "$SMALL_LOG/orchestrator.log" "[done] large phase finished $(date -Is)"
