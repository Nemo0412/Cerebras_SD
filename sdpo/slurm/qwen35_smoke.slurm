#!/bin/bash
# Zero-shot smoke test of the Qwen3.5-0.8B draft / Qwen3.5-9B target pair (1 GPU, ~1-2 h).
#  1. sdpo/scripts/qwen35/gpu_check.py: HybridLM vs HF forward, incremental vs full, SpecLA tree
#     verify + commit_tree vs full on GPU
#     (bf16, fla kernels); draft depth-1 agreement on target greedy text.
#  2. eval_qwen35_tree.py, 20 prompts x (mt_bench, gsm8k, humaneval), thinking off:
#     T=1 and greedy, tree (4,3,2,1,1,1,1, budget 128, path_topk 4, EAGLE verify) + chain.
#   sbatch sdpo/slurm/qwen35_smoke.slurm
#SBATCH --job-name=q35_smoke
#SBATCH --account=torch_pr_111_tandon_advanced
#SBATCH --partition=a100_tandon,l40s_public
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --output=/scratch/yf3005/sdpo_qwen35/logs/%x_%j.log

set -uo pipefail
REPO=${REPO:-/scratch/yf3005/Cerebras_SD_gdn}
cd "$REPO"
SAVEROOT=/scratch/yf3005/sdpo_qwen35
source sdpo/slurm/gdn_common.sh
TARGET=${TARGET:-Qwen/Qwen3.5-9B}
DRAFT=${DRAFT:-Qwen/Qwen3.5-0.8B}
OUT=${OUT:-$SAVEROOT/smoke/zeroshot_0.8b_9b}
N=${NUM_SAMPLES:-20}
BENCH=${EVAL_BENCH:-mt_bench,gsm8k,humaneval}
mkdir -p "$OUT"
fail=0

python -u sdpo/scripts/qwen35/gpu_check.py --base-model-path "$TARGET" --draft-model-path "$DRAFT" \
  --output "$OUT/gpu_check.json" || fail=1

ev() {  # tag, extra args...
  local tag=$1; shift
  python -u sdpo/eval_qwen35_tree.py --base-model-path "$TARGET" --draft-model-path "$DRAFT" \
    --bench-name "$BENCH" --data-dir "$EVAL_DATA" --num-samples "$N" --max-new-tokens 256 \
    --draft-mode argmax --verify-mode eagle --top-k 4,3,2,1,1,1,1 --budget 128 --path-topk 4 \
    --batch-size 8 --chain-baseline --tag "$tag" --output-dir "$OUT" "$@" || fail=1
}
ev t1 --temperature 1.0
ev t0 --temperature 0

python - "$OUT" <<'EOF'
import json, os, sys
out = sys.argv[1]
for tag in ("t1", "t0"):
    p = os.path.join(out, tag + ".json")
    if not os.path.exists(p):
        print(f"{tag:4s} missing"); continue
    r = json.load(open(p))["results"]
    line = "  ".join(f"{b}: tree {m['tree']['mean_alpha']:.3f}"
                     + (f" chain {m['baseline_chain']['mean_alpha']:.3f}" if "baseline_chain" in m else "")
                     for b, m in r.items())
    print(f"{tag:4s} {line}")
EOF
echo "rc=$fail"
exit $fail
