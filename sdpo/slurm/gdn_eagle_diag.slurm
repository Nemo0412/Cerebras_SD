#!/bin/bash
# Diagnose decode alpha vs teacher-forced agreement for one GDN EAGLE draft (~45 min on 1 GPU).
#  1. sdpo/scripts/gdn/diag_gdn_eagle.py: eval path == training path check, per-depth draft quality
#     (depth 1 real / depth 2 own vs real / depth 3 own) on val80, T=1 and greedy target continuations.
#  2. eval on 20 prompts x (mt_bench, gsm8k, sharegpt_gdn_val80): T=1 vs greedy, depth 2 own vs real feature.
#   sbatch --export=ALL,CKPT=$R/gdn13b_warm_tfkl/hf_epoch_1 sdpo/slurm/gdn_eagle_diag.slurm
#SBATCH --job-name=gdn_diag
#SBATCH --account=torch_pr_111_tandon_advanced
#SBATCH --partition=a100_tandon,l40s_public
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/yf3005/sdpo_gdn_eagle/logs/diag_%x_%j.log

set -uo pipefail
REPO=${REPO:-/scratch/yf3005/Cerebras_SD_gdn}
cd "$REPO"
source sdpo/slurm/gdn_common.sh
CKPT=${CKPT:?set CKPT to a draft dir (hf_epoch_N)}
OUT=${OUT:-$SAVEROOT/diag/$(basename "$(dirname "$CKPT")")_$(basename "$CKPT")}
N=${NUM_SAMPLES:-20}
BENCH=${EVAL_BENCH:-mt_bench,gsm8k,sharegpt_gdn_val80}
mkdir -p "$OUT"
fail=0

python -u sdpo/scripts/gdn/diag_gdn_eagle.py --base-model-path "$BASE" --draft-model-path "$CKPT" \
  --val "$GDN_DATA/split/val80.jsonl" --data-dir "$EVAL_DATA" --output "$OUT/diag.json" || fail=1

ev() {  # tag, extra args...
  local tag=$1; shift
  python -u sdpo/eval_gdn_eagle_tree.py --base-model-path "$BASE" --draft-model-path "$CKPT" \
    --bench-name "$BENCH" --data-dir "$EVAL_DATA" --num-samples "$N" --max-new-tokens 256 \
    --draft-mode argmax --verify-mode eagle --top-k 4,3,2,1,1,1,1 --budget 128 --path-topk 4 \
    --batch-size 8 --tag "$tag" --output-dir "$OUT" "$@" || fail=1
}
ev t1_own  --temperature 1.0 --chain-baseline
ev t1_real --temperature 1.0 --depth2-real
ev t0_own  --temperature 0   --chain-baseline
ev t0_real --temperature 0   --depth2-real

python - "$OUT" <<'EOF'
import json, os, sys
out = sys.argv[1]
for tag in ("t1_own", "t1_real", "t0_own", "t0_real"):
    p = os.path.join(out, tag + ".json")
    if not os.path.exists(p):
        print(f"{tag:8s} missing"); continue
    r = json.load(open(p))["results"]
    line = "  ".join(f"{b}: tree {m['tree']['mean_alpha']:.3f}"
                     + (f" chain {m['baseline_chain']['mean_alpha']:.3f}" if "baseline_chain" in m else "")
                     for b, m in r.items())
    print(f"{tag:8s} {line}")
EOF
echo "rc=$fail"
exit $fail
