#!/bin/bash
#SBATCH --job-name=q06_match
#SBATCH --nodes=1 --ntasks=1 --gres=gpu:2 --cpus-per-task=16 --mem=200G
#SBATCH --time=08:00:00
#SBATCH --partition=a100_tandon
#SBATCH --account=torch_pr_111_tandon_advanced
#SBATCH --output=/scratch/ll5914/logs/tree_eal/q06_match_%j.out
#SBATCH --error=/scratch/ll5914/logs/tree_eal/q06_match_%j.err
#
# Train Tree losses that MATCH eval: draft greedy + target simple T=1.
#   METHOD=soft_topk  -> greedy tree, α=p with STE, -E[L] on path union + KL
#   METHOD=wsoft      -> greedy tree, soft top-k membership simple-verify E[L] + KL
set -euo pipefail
source /share/apps/anaconda3/2025.06/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-/scratch/ll5914/conda_envs/SVD}"
cd /home/ll5914/Cerebras_SD/SDPO_dense_tv

METHOD=${METHOD:?soft_topk|wsoft}
KL_COEF=${KL_COEF:-0.2}
TAG=${TAG:-q06_${METHOD}_kl${KL_COEF}_mix4k5}
TRAIN=${TRAIN:-/scratch/ll5914/loss_train_q8_q06/data/mix_sg_gsm_he_mt_4k5.jsonl}
TEST=${TEST:-/scratch/ll5914/repro_sdld/mixed_val_80.jsonl}
ROOT=/scratch/ll5914/loss_train_q8_q06/${TAG}
NUM_EPOCHS=${NUM_EPOCHS:-3}; LR=${LR:-1e-6}; SEED=${SEED:-42}
NTRAIN=$(wc -l < "$TRAIN")
echo "HOST=$(hostname) JOB=${SLURM_JOB_ID} PART=${SLURM_JOB_PARTITION:-?} METHOD=$METHOD TAG=$TAG"
nvidia-smi -L

export HF_HOME=/scratch/ll5914/huggingface WANDB_MODE=offline
export WANDB_DIR=/scratch/ll5914/logs/tree_eal/wandb TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_HOME=${FAKE_CUDA:-/scratch/ll5914/logs/tree_eal/fake_cuda}
export TRITON_CACHE_DIR=/scratch/ll5914/logs/tree_eal/triton SDPO_DATALOADER_WORKERS=4
mkdir -p "$TRITON_CACHE_DIR" "$WANDB_DIR" "$ROOT"

LOCK=/scratch/ll5914/loss_train_q8_q06/.train_lock_${TAG}
if mkdir "$LOCK" 2>/dev/null; then
  echo "winner job=${SLURM_JOB_ID} part=${SLURM_JOB_PARTITION:-?} $(date -Is)" | tee "$LOCK/winner.txt"
  for jid in $(squeue -u "$USER" -h -n "${SLURM_JOB_NAME}" -o '%i' 2>/dev/null || true); do
    [ "$jid" = "${SLURM_JOB_ID}" ] && continue; scancel "$jid" 2>/dev/null || true
  done
else echo "sibling claimed; exit"; exit 0; fi

rm -rf "${ROOT}/state_"* "${ROOT}/hf_epoch_"* "${ROOT}/hf_mid" "${ROOT}/mid" \
       "${ROOT}/train_steps.jsonl" "${ROOT}/epoch_metrics.jsonl" 2>/dev/null || true
mkdir -p "$ROOT"

PART=${SLURM_JOB_PARTITION:-a100}
DS="$ROOT/ds_train.json"
python3 - "$DS" "$PART" "$NTRAIN" "$NUM_EPOCHS" "$LR" <<'PY'
import json,sys,math,os
out,part,ntrain,nepoch,lr=sys.argv[1:6]
ntrain,nepoch,lr=int(ntrain),int(nepoch),float(lr)
for p in ["sdpo/sdpo_config_qwen3_bf16_zero2_h200.json","sdpo/sdpo_config_qwen3_bf16_zero2_h100.json","sdpo/scripts/tree_eal/ds_zero2_a100_2gpu.json"]:
  if os.path.isfile(p): cfg=json.load(open(p)); break
else: raise SystemExit('no ds')
micro,accum,clip=1,8,5.0
cfg['train_micro_batch_size_per_gpu']=micro
cfg['gradient_accumulation_steps']=accum
cfg['gradient_clipping']=clip
opt=max(100, math.ceil(ntrain/(micro*accum*2))*nepoch)
cfg['scheduler']['params'].update(warmup_max_lr=lr, warmup_num_steps=min(100,max(20,opt//20)), total_num_steps=opt+10)
json.dump(cfg, open(out,'w'), indent=2)
print('wrote', out, 'opt', opt)
PY

PORT=$((29500+SLURM_JOB_ID%1000))
BASE=/scratch/ll5914/models/qwen3-8b
DRAFT=/scratch/ll5914/models/Qwen3-0.6B
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 \
  > /scratch/ll5914/logs/tree_eal/gpuutil_${TAG}_${SLURM_JOB_ID}.csv &
UP=$!; trap 'kill $UP 2>/dev/null || true' EXIT

set +e
deepspeed --num_gpus=2 --master_port=$PORT sdpo/main_small_lm_tree_v2.py \
  --basepath "$BASE" --draftpath "$DRAFT" \
  --trainpath "$TRAIN" --testpath "$TEST" \
  --deepspeed_config "$DS" --savedir "$ROOT" \
  --top_k_per_depth 4,3,2,1,1,1,1 --tree_budget 136 \
  --eal_mode "$METHOD" --path_topk 4 --temperature 1.0 \
  --anchor_kl_coef "$KL_COEF" --eal_aux_coef 1.0 \
  --n_anchors 8 --anchor_chunk 8 \
  --greedy_tau 1.0 --soft_target_m 4 \
  --lr "$LR" --max_len 2048 --num_epochs "$NUM_EPOCHS" \
  --save_every_steps 500 --seed "$SEED"
rc=$?
set -e
echo "METHOD=$METHOD exit=$rc end=$(date -Is)"
exit $rc
