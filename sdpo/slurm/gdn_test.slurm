#!/bin/bash
# GPU checks for the GDN pair (sdpo/scripts/gdn/test_gdn_gpu.py): fla vs naive vs fla's own model,
# bf16 state carry, target NLL, tokenization, one step per training mode, regen + eval smoke.
#   sbatch -J gdn_test sdpo/slurm/gdn_test.slurm
#SBATCH --account=torch_pr_111_tandon_advanced
#SBATCH --partition=a100_tandon,l40s_public
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/yf3005/sdpo_gdn_eagle/logs/test_%x_%j.log

set -uo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "$REPO"
source sdpo/slurm/gdn_common.sh
python -u sdpo/scripts/gdn/test_gdn_gpu.py --target "$BASE" --sharegpt "$SHAREGPT"
rc=$?
echo "rc=$rc"
exit $rc
