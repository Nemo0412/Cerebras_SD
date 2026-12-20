# Sourced by the gdn_*.slurm scripts: env, paths and defaults shared by them.
ENV=${ENV:-/scratch/yf3005/envs/cerebras-sd}
FLA_PKGS=${FLA_PKGS:-/scratch/yf3005/envs/fla_pkgs}   # fla 0.6.1, kept out of the shared venv
BASE=${BASE:-/scratch/yf3005/.huggingface/hub/models--m-a-p--1.3B-100B-GatedDeltaNet-pure/snapshots/930ed6ae4ac629c86cb9855bb3dcb0a0974a29aa}
GDN_DATA=${GDN_DATA:-/scratch/yf3005/gto_data/gdn13b}
SAVEROOT=${SAVEROOT:-/scratch/yf3005/sdpo_gdn_eagle}
EVAL_DATA=${EVAL_DATA:-/scratch/yf3005/tmp/gdn/eval_data}
SHAREGPT=${SHAREGPT:-/scratch/yf3005/.huggingface/hub/datasets--Aeala--ShareGPT_Vicuna_unfiltered/snapshots/8b0048ad6ae8c22f46a78c15559dec98feef5539/ShareGPT_V4.3_unfiltered_cleaned_split.json}

source "$ENV/bin/activate"
export PYTHONPATH="$FLA_PKGS${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=/scratch/yf3005/.huggingface
export HF_HUB_OFFLINE=1
export TRITON_CACHE_DIR=/scratch/yf3005/.cache/triton
export TOKENIZERS_PARALLELISM=false
mkdir -p "$SAVEROOT/logs" "$TRITON_CACHE_DIR"
echo "[gdn] host=$(hostname) job=${SLURM_JOB_ID:-none} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
