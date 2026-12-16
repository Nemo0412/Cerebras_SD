#!/bin/bash
# Chain-baseline training for the GLA pair with sdpo/main_gdn_eagle.py (GLA target -> gla_pair_model.GlaPairModel):
# standalone draft LM fla-hub/gla-340M-15B, frozen target fla-hub/gla-2.7B-100B, data = target regen (gla_regen.slurm).
# Same trainer, modes and per-epoch eval hook as the GDN-1.3B baseline rows (gdn_eagle_train.slurm):
#   KL     : MODE=tf_kl
#   D-PACE : MODE=dpace   (DPACE_ALPHA=0.5)
#   D-PAL  : MODE=dpal    (DPAL_RHO=0.3, DPAL_LOCAL=kl)
#   GTO    : MODE=gto     (GTO_COEF=1.0; reference = DRAFT)
# Training hyperparameters of the Qwen3-0.6B+8B runs: from the pretrained draft, LR 1e-6, 3 epochs, max_len 2048,
# seed 0, effective batch 8 (micro 1 x accum 8), warmup min(200, max(50, steps/20)). gla_eval.slurm is queued per epoch.
#   sbatch -J gla_kl --export=ALL,TAG=gla340m_kl_s0,MODE=tf_kl sdpo/slurm/gla_train.slurm
#   smoke: sbatch -J gla_smoke -p l40s_public -t 00:40:00 --export=ALL,TAG=smoke_gto,MODE=gto,MAX_TRAIN_SAMPLES=64,EPOCHS=1,NO_EVAL=1 sdpo/slurm/gla_train.slurm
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
MODE=${MODE:?set MODE (tf_kl|dpace|dpal|gto)}
DRAFT=${DRAFT:-$DRAFT0}
LR=${LR:-1e-6}
EPOCHS=${EPOCHS:-3}
TRAIN=${TRAIN:-$GLA_DATA/split/train.jsonl}
VAL=${VAL:-$GLA_DATA/split/val80.jsonl}
DS=${DS:-sdpo/scripts/gla/ds_gla_1gpu.json}
SAVE=$SAVEROOT/$TAG
mkdir -p "$SAVE"
[ -s "$TRAIN" ] || { echo "missing $TRAIN"; exit 1; }
if [ "${NO_EVAL:-0}" != 1 ]; then export EVAL_SBATCH=${EVAL_SBATCH:-$REPO/sdpo/slurm/gla_eval.slurm}; fi
nvidia-smi dmon -s u -d 60 > "$SAVEROOT/logs/dmon_${TAG}_${SLURM_JOB_ID:-x}.txt" 2>&1 &
DMON=$!
python -m deepspeed.launcher.runner --num_gpus 1 --master_port $((29500 + ${SLURM_JOB_ID:-0} % 1000)) sdpo/main_gdn_eagle.py \
  --deepspeed_config "$DS" --basepath "$BASE" --draftpath "$DRAFT" \
  --trainpath "$TRAIN" --testpath "$VAL" --savedir "$SAVE" --mode "$MODE" \
  --lr "$LR" --warmup_rule qwen --num_epochs "$EPOCHS" --seed "${SEED:-0}" --max_len "${MAX_LEN:-2048}" \
  ${MAX_TRAIN_SAMPLES:+--max_train_samples $MAX_TRAIN_SAMPLES} \
  --dpace_alpha "${DPACE_ALPHA:-0.5}" --dpal_rho "${DPAL_RHO:-0.3}" --dpal_local "${DPAL_LOCAL:-kl}" \
  --gto_coef "${GTO_COEF:-1.0}" --save_every_steps "${SAVE_EVERY:-1000}" ${EXTRA_ARGS:-}
rc=$?
kill $DMON 2>/dev/null
echo "rc=$rc"
exit $rc
