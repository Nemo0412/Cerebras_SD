#!/bin/bash
#SBATCH --job-name=kl0_tree_eagle
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --partition=h200_tandon
#SBATCH --account=torch_pr_111_tandon_advanced
#SBATCH --output=/scratch/ll5914/logs/tree_eal/kl0_tree_eagle_%j.out
#SBATCH --error=/scratch/ll5914/logs/tree_eal/kl0_tree_eagle_%j.err
#
# EAGLE-aligned lossless tree eval: top-k children (draft-mode argmax) + eagle verify.
# Env: TAG DRAFT  (optional: PATH_TOPK BENCHES NUM_SAMPLES TEMP)
set -euo pipefail
source /share/apps/anaconda3/2025.06/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-/scratch/ll5914/conda_envs/SVD}"
cd /home/ll5914/Cerebras_SD/SDPO_dense_tv

TAG=${TAG:?}
DRAFT=${DRAFT:?}
BENCHES=${BENCHES:-mt_bench,gsm8k,humaneval}
NUM_SAMPLES=${NUM_SAMPLES:-80}
TEMP=${TEMP:-1.0}
PATH_TOPK=${PATH_TOPK:-4}
SUF=eagle_p${PATH_TOPK}
OUTDIR=${OUTDIR:-$(dirname "$DRAFT")/eval_tree_eagle}
mkdir -p "$OUTDIR"
export TAG DRAFT OUTDIR BENCHES PATH_TOPK SUF

# Sibling lock: only one of H200/A100 copies runs this TAG.
LOCK=${EVAL_LOCK:-$(dirname "$DRAFT")/.eval_lock_${TAG}_${SUF}}
if mkdir "$LOCK" 2>/dev/null; then
  echo "winner job=${SLURM_JOB_ID} part=${SLURM_JOB_PARTITION:-?} $(date -Is)" | tee "$LOCK/winner.txt"
  # Cancel other pending/running siblings with same job name if possible
  for jid in $(squeue -u "$USER" -h -n "${SLURM_JOB_NAME}" -o '%i' 2>/dev/null || true); do
    [ "$jid" = "${SLURM_JOB_ID}" ] && continue
    echo "cancelling sibling $jid"
    scancel "$jid" 2>/dev/null || true
  done
else
  if [ -f "$LOCK/winner.txt" ] && grep -q "job=${SLURM_JOB_ID}" "$LOCK/winner.txt"; then
    echo "resuming winner $(cat "$LOCK/winner.txt")"
  else
    echo "sibling already claimed ($(cat "$LOCK/winner.txt" 2>/dev/null || echo ?)); exiting"
    exit 0
  fi
fi

export HF_HOME=/scratch/ll5914/huggingface
export TOKENIZERS_PARALLELISM=false

echo "HOST=$(hostname) JOB=${SLURM_JOB_ID} TAG=$TAG DRAFT=$DRAFT BENCHES=$BENCHES"
nvidia-smi -L
ls -la "$DRAFT"

# Skip if result already present
EXISTING=$(ls -1 "$OUTDIR"/${TAG}_${SUF}*.json 2>/dev/null | tail -1 || true)
if [ -n "$EXISTING" ]; then
  echo "already have $EXISTING — skip"
  exit 0
fi

python -u sdpo/eval_small_lm_tree.py \
  --base-model-path /scratch/ll5914/models/qwen3-8b \
  --draft-model-path "$DRAFT" \
  --bench-name "$BENCHES" --gamma 7 \
  --top-k 4,3,2,1,1,1,1 --budget 136 --path-topk "$PATH_TOPK" \
  --max-new-tokens 256 --num-samples "$NUM_SAMPLES" \
  --temperature "$TEMP" --seed 0 \
  --draft-mode argmax --verify-mode eagle \
  --tag "${TAG}_${SUF}" --output-dir "$OUTDIR"

python - <<'PY'
import json, os, glob
tag = os.environ["TAG"] + "_" + os.environ["SUF"]
outdir = os.environ.get("OUTDIR") or ""
# find latest json for this tag
cands = sorted(glob.glob(os.path.join(outdir, f"{tag}*.json")))
if not cands:
    # default outdir from draft parent
    draft = os.environ["DRAFT"]
    outdir = os.path.join(os.path.dirname(draft), "eval_tree_eagle")
    cands = sorted(glob.glob(os.path.join(outdir, f"{tag}*.json")))
path = cands[-1]
res = json.load(open(path))["results"]
benches = ["mt_bench", "gsm8k", "humaneval"]
row = {"tag": tag, "eval_json": path, "protocol": f"topk+eagle path_topk={os.environ['PATH_TOPK']}"}
print(f"\n===== {tag} tree-EAGLE =====")
for b in benches:
    t = res.get(b, {}).get("tree", {})
    a = t.get("mean_alpha")
    tp = t.get("tokens_per_sec")
    row[f"{b}_alpha"] = a
    row[f"{b}_tok_s"] = tp
    print(f"  {b}: α={a:.4f} tok/s={tp:.2f}" if a is not None else f"  {b}: MISSING")
alphas = [row[f"{b}_alpha"] for b in benches if isinstance(row.get(f"{b}_alpha"), (int, float))]
row["avg_alpha"] = sum(alphas) / len(alphas) if alphas else None
print(f"  avg α={row['avg_alpha']:.4f}" if row["avg_alpha"] is not None else "")
root = os.path.dirname(outdir.rstrip("/")) if outdir.endswith("eval_tree_eagle") else os.path.dirname(os.environ["DRAFT"])
with open(os.path.join(os.path.dirname(os.environ["DRAFT"]), "eval_tree_eagle_summary.jsonl"), "a") as f:
    f.write(json.dumps(row) + "\n")
print(json.dumps(row, indent=2))
PY
