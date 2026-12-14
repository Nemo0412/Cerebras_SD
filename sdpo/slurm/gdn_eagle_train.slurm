#!/bin/bash
# Train the GDN EAGLE draft on GDN-1.3B (sdpo/main_gdn_eagle.py). One GPU, effective batch 8.
# Warm start (random draft, teacher-forced KL, LR 1e-4):
#   sbatch -J gdn_warm --export=ALL,TAG=gdn13b_warm_tfkl,MODE=tf_kl,DRAFT=scratch,LR=1e-4 sdpo/slurm/gdn_eagle_train.slurm
#   (add MAKE_SPLIT=1 and --dependency=afterok:<regen> to split the regen shards first)
# Baseline rows from the warm head (LR 1e-5, 2 epochs, eval queued per epoch):
#   KL     : MODE=tf_kl
#   D-PACE : MODE=dpace   (DPACE_ALPHA=0.5)
#   D-PAL  : MODE=dpal    (DPAL_RHO=0.3, DPAL_LOCAL=kl)
#   GTO    : MODE=gto     (GTO_COEF=1.0; reference = DRAFT)
#   sbatch -J gdn_kl --export=ALL,TAG=gdn13b_kl_s0,MODE=tf_kl,DRAFT=$SAVEROOT/gdn13b_warm_tfkl/hf_epoch_1 sdpo/slurm/gdn_eagle_train.slurm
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
#SBATCH --output=/scratch/yf3005/sdpo_gdn_eagle/logs/train_%x_%j.log

set -uo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "$REPO"
source sdpo/slurm/gdn_common.sh
TAG=${TAG:?set TAG}
MODE=${MODE:?set MODE (tf_kl|dpace|dpal|gto)}
DRAFT=${DRAFT:?set DRAFT (scratch or a hf_epoch_N dir)}
LR=${LR:-1e-5}
EPOCHS=${EPOCHS:-2}
TRAIN=${TRAIN:-$GDN_DATA/split/train.jsonl}
VAL=${VAL:-$GDN_DATA/split/val80.jsonl}
DS=${DS:-sdpo/scripts/gdn/ds_gdn_1gpu.json}
SAVE=$SAVEROOT/$TAG
mkdir -p "$SAVE"
# MAKE_SPLIT=1: build the train/val split from the regen shards first (warm-start job queued afterok regen)
if [ "${MAKE_SPLIT:-0}" = 1 ] && [ ! -s "$TRAIN" ]; then
  python sdpo/scripts/gdn/make_split.py || { echo "make_split failed"; exit 1; }
fi
[ -s "$TRAIN" ] || { echo "missing $TRAIN"; exit 1; }
if [ "${NO_EVAL:-0}" != 1 ]; then export EVAL_SBATCH=${EVAL_SBATCH:-$REPO/sdpo/slurm/gdn_eagle_eval.slurm}; fi
nvidia-smi dmon -s u -d 60 > "$SAVEROOT/logs/dmon_${TAG}_${SLURM_JOB_ID:-x}.txt" 2>&1 &
DMON=$!
python -m deepspeed.launcher.runner --num_gpus 1 --master_port $((29500 + ${SLURM_JOB_ID:-0} % 1000)) sdpo/main_gdn_eagle.py \
  --deepspeed_config "$DS" --basepath "$BASE" --draftpath "$DRAFT" \
  --trainpath "$TRAIN" --testpath "$VAL" --savedir "$SAVE" --mode "$MODE" \
  --lr "$LR" --num_epochs "$EPOCHS" --seed "${SEED:-0}" --max_len "${MAX_LEN:-2048}" \
  ${MAX_TRAIN_SAMPLES:+--max_train_samples $MAX_TRAIN_SAMPLES} \
  --dpace_alpha "${DPACE_ALPHA:-0.5}" --dpal_rho "${DPAL_RHO:-0.3}" --dpal_local "${DPAL_LOCAL:-kl}" \
  --gto_coef "${GTO_COEF:-1.0}" --save_every_steps "${SAVE_EVERY:-1000}" ${EXTRA_ARGS:-}
rc=$?
kill $DMON 2>/dev/null
echo "rc=$rc"
exit $rc
