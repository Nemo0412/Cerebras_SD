#!/bin/bash
# Accept-length eval of a GLA draft on gla-2.7B with SpecLA tree verification (sdpo/eval_gla_tree.py).
# Same protocol as gdn_eagle_eval.slurm: argmax top-k tree 4,3,2,1,1,1,1, budget 128, path_topk 4,
# EAGLE verify (lossless), T=1.0, 256 new tokens, 80 prompts per bench, plus a gamma-7 chain baseline.
#   untrained draft: sbatch -J gla_ev --export=ALL,NAME=gla340m_base,CKPT=fla-hub/gla-340M-15B,OUT=/scratch/yf3005/sdpo_gla/base/eval sdpo/slurm/gla_eval.slurm
#   queued by gla_train.slurm per epoch with EPOCH (+ SAVE, TAG): CKPT=$SAVE/state_$EPOCH
#SBATCH --account=torch_pr_111_tandon_advanced
#SBATCH --partition=a100_tandon,l40s_public
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yf3005/sdpo_gla/logs/eval_%x_%j.log

set -uo pipefail
REPO=${REPO:-/scratch/yf3005/Cerebras_SD_gla}
cd "$REPO"
source sdpo/slurm/gla_common.sh
if [ -n "${EPOCH:-}" ]; then
  CKPT=${CKPT:-$SAVE/state_$EPOCH}
  NAME=${NAME:-${TAG}_e$EPOCH}
fi
CKPT=${CKPT:?set CKPT to a draft dir (state_N) or fla-hub/gla-340M-15B}
NAME=${NAME:?set NAME}
OUT=${OUT:-$(dirname "$CKPT")/eval}
BENCH=${EVAL_BENCH:-mt_bench,gsm8k,humaneval,sharegpt_gla_val80,math500,mbpp}
python -u sdpo/eval_gla_tree.py --base-model-path "$BASE" --draft-model-path "$CKPT" \
  --bench-name "$BENCH" --data-dir "$EVAL_DATA" --num-samples "${NUM_SAMPLES:-80}" \
  --max-new-tokens "${MAX_NEW:-256}" --temperature "${TEMP:-1.0}" \
  --draft-mode "${DRAFT_MODE:-argmax}" --verify-mode "${VERIFY:-eagle}" --top-k "${TOP_K:-4,3,2,1,1,1,1}" \
  --budget "${BUDGET:-128}" --path-topk "${PATH_TOPK:-4}" --batch-size "${BATCH:-8}" \
  --chain-baseline --tag "${NAME}_tree_${VERIFY:-eagle}_t${TEMP:-1.0}" --output-dir "$OUT"
rc=$?
echo "rc=$rc"
exit $rc
