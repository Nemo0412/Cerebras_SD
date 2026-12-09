#!/bin/bash
#SBATCH --job-name=q06_gs_ev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --partition=h200_tandon
#SBATCH --account=torch_pr_111_tandon_advanced
#SBATCH --output=/scratch/ll5914/logs/tree_eal/q06_gs_ev_%j.out
#SBATCH --error=/scratch/ll5914/logs/tree_eal/q06_gs_ev_%j.err
#
# Inference protocol (shared by Tree/Chain trained drafts):
#   draft: greedy top-k tree expand (--draft-mode argmax)
#   target: sampling T=1 (--verify-mode simple --temperature 1.0)
#   NO eagle.
# Env: TAG DRAFT  optional PATH_TOPK (default 0 = full tree)
set -euo pipefail
source /share/apps/anaconda3/2025.06/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-/scratch/ll5914/conda_envs/SVD}"
cd /home/ll5914/Cerebras_SD/SDPO_dense_tv

TAG=${TAG:?}; DRAFT=${DRAFT:?}
BENCHES=${BENCHES:-mt_bench,gsm8k,humaneval}
NUM_SAMPLES=${NUM_SAMPLES:-80}
TEMP=${TEMP:-1.0}
PATH_TOPK=${PATH_TOPK:-0}
SUF=greedy_simple_p${PATH_TOPK}
OUTDIR=${OUTDIR:-$(dirname "$DRAFT")/eval_greedy_simple}
mkdir -p "$OUTDIR"
export TAG DRAFT OUTDIR BENCHES PATH_TOPK SUF

LOCK=${EVAL_LOCK:-$(dirname "$DRAFT")/.eval_lock_${TAG}_${SUF}}
if mkdir "$LOCK" 2>/dev/null; then
  echo "winner job=${SLURM_JOB_ID} part=${SLURM_JOB_PARTITION:-?} $(date -Is)" | tee "$LOCK/winner.txt"
  for jid in $(squeue -u "$USER" -h -n "${SLURM_JOB_NAME}" -o '%i' 2>/dev/null || true); do
    [ "$jid" = "${SLURM_JOB_ID}" ] && continue
    scancel "$jid" 2>/dev/null || true
  done
else
  echo "sibling claimed; exit"; exit 0
fi

export HF_HOME=/scratch/ll5914/huggingface TOKENIZERS_PARALLELISM=false
EXISTING=$(ls -1 "$OUTDIR"/${TAG}_${SUF}*.json 2>/dev/null | tail -1 || true)
[ -n "$EXISTING" ] && { echo "already $EXISTING"; exit 0; }

python -u sdpo/eval_small_lm_tree.py \
  --base-model-path /scratch/ll5914/models/qwen3-8b \
  --draft-model-path "$DRAFT" \
  --bench-name "$BENCHES" --gamma 7 \
  --top-k 4,3,2,1,1,1,1 --budget 136 --path-topk "$PATH_TOPK" \
  --max-new-tokens 256 --num-samples "$NUM_SAMPLES" \
  --temperature "$TEMP" --seed 0 \
  --draft-mode argmax --verify-mode simple \
  --tag "${TAG}_${SUF}" --output-dir "$OUTDIR"

python - <<'PY'
import json,os,glob
tag=os.environ['TAG']; suf=os.environ['SUF']; outdir=os.environ['OUTDIR']
cands=sorted(glob.glob(os.path.join(outdir, f'{tag}_{suf}*.json')))
path=cands[-1]
res=json.load(open(path))['results']
row={'tag':f'{tag}_{suf}','eval_json':path,'protocol':f'argmax+simple T=1 path_topk={os.environ["PATH_TOPK"]}'}
print(f'===== {tag}_{suf} =====')
for b in ['mt_bench','gsm8k','humaneval']:
  t=res.get(b,{}).get('tree',{})
  a,tp=t.get('mean_alpha'),t.get('tokens_per_sec')
  row[f'{b}_alpha']=a; row[f'{b}_tok_s']=tp
  print(f'  {b}: α={a:.4f} tok/s={tp:.2f}' if a is not None else f'  {b}: MISSING')
alphas=[row[f'{b}_alpha'] for b in ['mt_bench','gsm8k','humaneval'] if isinstance(row.get(f'{b}_alpha'),(int,float))]
row['avg_alpha']=sum(alphas)/len(alphas) if alphas else None
print(f'  avg α={row["avg_alpha"]:.4f}' if row['avg_alpha'] is not None else '')
with open(os.path.join(os.path.dirname(os.environ['DRAFT']),'eval_greedy_simple_summary.jsonl'),'a') as f:
  f.write(json.dumps(row)+'\n')
print(json.dumps(row,indent=2))
PY
