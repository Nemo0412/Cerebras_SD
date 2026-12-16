#!/bin/bash
# Baseline draft training for the GLA pair with sdpo/main_small_lm.py (standalone draft LM, frozen target):
# draft fla-hub/gla-340M-15B, target fla-hub/gla-2.7B-100B, data = target regen (gla_regen.slurm).
# Default = Pure KL baseline (--anchor kl --aux_loss none --sigmoid_coef 0), LR 1e-6, 3 epochs, max_len 2048.
# Other losses: LOSS_ARGS="--anchor none --aux_loss al_tv" etc. An eval (gla_eval.slurm) is queued per epoch.
#   sbatch -J gla_kl --export=ALL,TAG=gla340m_kl_s0 sdpo/slurm/gla_train.slurm
#   smoke: sbatch -J gla_kl_smoke -p l40s_public -t 00:40:00 --export=ALL,TAG=smoke_kl,MAX_TRAIN_SAMPLES=64,EPOCHS=1,NO_EVAL=1 sdpo/slurm/gla_train.slurm
#SBATCH --account=torch_pr_111_tandon_advanced
#SBATCH --partition=a100_tandon,l40s_public
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yf3005/sdpo_gla/logs/train_%x_%j.log

set -uo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "$REPO"
source sdpo/slurm/gla_common.sh
TAG=${TAG:?set TAG}
DRAFT=${DRAFT:-$DRAFT0}
LR=${LR:-1e-6}
EPOCHS=${EPOCHS:-3}
TRAIN=${TRAIN:-$GLA_DATA/split/train.jsonl}
VAL=${VAL:-$GLA_DATA/split/val80.jsonl}
DS=${DS:-sdpo/scripts/gla/ds_gla_1gpu.json}
LOSS_ARGS=${LOSS_ARGS:---anchor kl --aux_loss none --sigmoid_coef 0.0}
export SAVE=$SAVEROOT/$TAG TAG
mkdir -p "$SAVE"
[ -s "$TRAIN" ] || { echo "missing $TRAIN"; exit 1; }
if [ "${NO_EVAL:-0}" != 1 ]; then export EVAL_SBATCH=${EVAL_SBATCH:-$REPO/sdpo/slurm/gla_eval.slurm}; fi
export WANDB_MODE=${WANDB_MODE:-offline} WANDB_DIR=$SAVEROOT/logs
nvidia-smi dmon -s u -d 60 > "$SAVEROOT/logs/dmon_${TAG}_${SLURM_JOB_ID:-x}.txt" 2>&1 &
DMON=$!
python -m deepspeed.launcher.runner --num_gpus 1 --master_port $((29500 + ${SLURM_JOB_ID:-0} % 1000)) sdpo/main_small_lm.py \
  --deepspeed_config "$DS" --basepath "$BASE" --draftpath "$DRAFT" \
  --trainpath "$TRAIN" --testpath "$VAL" --savedir "$SAVE" \
  --lr "$LR" --num_epochs "$EPOCHS" --seed "${SEED:-0}" --max_len "${MAX_LEN:-2048}" --gamma 7 \
  --T_max 0.1 --T_min 0.1 ${MAX_TRAIN_SAMPLES:+--max_train_samples $MAX_TRAIN_SAMPLES} \
  --save_every_steps "${SAVE_EVERY:-1000}" $LOSS_ARGS ${EXTRA_ARGS:-}
rc=$?
kill $DMON 2>/dev/null
echo "rc=$rc"
exit $rc
