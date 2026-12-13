#!/bin/bash
# Accept-length eval of a GDN EAGLE draft on GDN-1.3B (sdpo/eval_gdn_eagle_tree.py). Default = upstream
# 5test's greedy-draft EAGLE eval: top-k tree 4,3,2,1,1,1,1, budget 128, path_topk 4, EAGLE one-hot-q
# verify (lossless with pruning), T=1.0, 256 new tokens, 80 prompts per bench, plus a gamma-7 chain
# baseline. Writes <run>/eval/<NAME>_tree_<VERIFY>_t<TEMP>.json; skips finished benches on requeue.
# Old Llama/gpt-oss protocol: DRAFT_MODE=sample VERIFY=rsd TEMP=0.5 (not lossless with path_topk>0).
#   sbatch -J gdn_ev --export=ALL,NAME=gdn13b_kl_s0_e1,CKPT=$R/gdn13b_kl_s0/hf_epoch_1 sdpo/slurm/gdn_eagle_eval.slurm
# SpecLA's greedy setting: TEMP=0 MAX_NEW=128 NAME=..._greedy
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
#SBATCH --output=/scratch/yf3005/sdpo_gdn_eagle/logs/eval_%x_%j.log

set -uo pipefail
REPO=${REPO:-/scratch/yf3005/Cerebras_SD_gdn}
cd "$REPO"
source sdpo/slurm/gdn_common.sh
CKPT=${CKPT:?set CKPT to a draft dir (hf_epoch_N)}
NAME=${NAME:?set NAME}
OUT=${OUT:-$(dirname "$CKPT")/eval}
BENCH=${EVAL_BENCH:-mt_bench,gsm8k,humaneval,sharegpt_gdn_val80,math500,mbpp}
python -u sdpo/eval_gdn_eagle_tree.py --base-model-path "$BASE" --draft-model-path "$CKPT" \
  --bench-name "$BENCH" --data-dir "$EVAL_DATA" --num-samples "${NUM_SAMPLES:-80}" \
  --max-new-tokens "${MAX_NEW:-256}" --temperature "${TEMP:-1.0}" \
  --draft-mode "${DRAFT_MODE:-argmax}" --verify-mode "${VERIFY:-eagle}" --top-k "${TOP_K:-4,3,2,1,1,1,1}" \
  --budget "${BUDGET:-128}" --path-topk "${PATH_TOPK:-4}" --batch-size "${BATCH:-8}" \
  --chain-baseline --tag "${NAME}_tree_${VERIFY:-eagle}_t${TEMP:-1.0}" --output-dir "$OUT"
rc=$?
echo "rc=$rc"
exit $rc
