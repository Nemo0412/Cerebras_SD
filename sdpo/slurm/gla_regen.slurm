#!/bin/bash
# Target self-regeneration of ShareGPT for gla-2.7B (sdpo/data/regen_gdn.py dispatches to GLALM),
# one shard per array task; each task appends to $GLA_DATA/raw/shard<i>.jsonl and resumes after a requeue.
#   smoke: sbatch -J gla_regen_smoke --array=0 --time=00:30:00 --export=ALL,NUM_SHARDS=1,MAX_SAMPLES=256 sdpo/slurm/gla_regen.slurm
#   full:  sbatch -J gla_regen --array=0-3 sdpo/slurm/gla_regen.slurm
# Then: python sdpo/scripts/gdn/make_split.py --raw $GLA_DATA/raw --out $GLA_DATA/split --eval-data $EVAL_DATA --sg-name sharegpt_gla_val80
#SBATCH --account=torch_pr_111_tandon_advanced
#SBATCH --partition=a100_tandon,l40s_public
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yf3005/sdpo_gla/logs/regen_%x_%A_%a.log

set -uo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "$REPO"
source sdpo/slurm/gla_common.sh
NUM_SHARDS=${NUM_SHARDS:-4}
SHARD=${SLURM_ARRAY_TASK_ID:-0}
MAX_SAMPLES=${MAX_SAMPLES:-0}
OUT_DIR=${OUT_DIR:-$GLA_DATA/raw$([ "$MAX_SAMPLES" != 0 ] && echo _smoke)}
mkdir -p "$OUT_DIR"
python -u sdpo/data/regen_gdn.py --model "$BASE" --data "$SHAREGPT" \
  --output "$OUT_DIR/shard${SHARD}.jsonl" --shard "$SHARD" --num-shards "$NUM_SHARDS" \
  --max-samples "$MAX_SAMPLES" --batch-size "${BATCH:-128}" --max-new-tokens "${MAX_NEW:-1024}" \
  --temperature "${TEMP:-0.7}" --top-p "${TOP_P:-0.9}"
rc=$?
echo "rc=$rc"
exit $rc
