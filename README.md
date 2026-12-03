# Lossless check: GPT-OSS-20B + EAGLE3 (EAGLE `qx=1` vs RSD)

**Branch**: `repro/eagle-rsd-lossless` (this branch).

**What it proves**: at each next-token position, the emitted token's distribution
equals the target `p` (TV → 0 in Monte Carlo) for both EAGLE-style verify and
ours (RSD). EAGLE is only "lossless" if you treat every draft token as one-hot
(`qx=1`); RSD is the true soft-`q` rule.

| Method | Draft | Accept | Reject resample |
|---|---|---|---|
| **EAGLE SD** (issue #329) | sample from soft `q` | `r ≤ p(x)` (because `qx=1`) | `p` with `p(x)=0`, renormalised |
| **RSD (ours)** | sample from soft `q` | `r ≤ min(1, p(x)/q(x))` | `norm(max(0, p-q))` |

**Reproduced results** (`sdpo/diagnose/results/eagle_rsd_vs_target/eagle_rsd_vs_target_distributions.png`, 30k MC, top-256):

| Context | TV EAGLE | TV RSD | TV RSD-k4 |
|---|---|---|---|
| sample0 pos149 | 0.0118 | 0.0131 | 0.0142 |
| sample1 pos171 | 0.0000 | 0.0000 | 0.0000 |
| sample2 pos167 | 0.0034 | 0.0014 | 0.0028 |

![Target vs EAGLE SD vs RSD](sdpo/diagnose/results/eagle_rsd_vs_target/eagle_rsd_vs_target_distributions.png)

**How to run**

```bash
git checkout repro/eagle-rsd-lossless
ROOT=/mnt/ssd_ext/lls/cerebras_sd
export HF_HOME=$ROOT/hf TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 1) Collect real (p,q) pairs + Monte Carlo
CUDA_VISIBLE_DEVICES=1 /mnt/ssd_ext/xth/conda_envs/longreason/bin/python -u \
  sdpo/diagnose/eagle_sd_vs_target_dist.py \
  --basepath /mnt/ssd_ext/yf/hf-hub/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee \
  --draftpath $ROOT/models/EAGLE3-gpt-oss-20b \
  --datapath $ROOT/data/gptoss_demo/quick_val_16.jsonl \
  --out $ROOT/logs/gptoss_eagle/eagle_sd_vs_target \
  --max_samples 8 --max_len 256 --n_positions 48 --mc_per_pair 2000 --top_m 64 --device cuda:0

# 2) Plot (uses cache; does not reload the model)
/mnt/ssd_ext/xth/conda_envs/longreason/bin/python sdpo/diagnose/plot_eagle_rsd_vs_target.py \
  --cache $ROOT/logs/gptoss_eagle/eagle_sd_vs_target/pq_pairs_cache.pt \
  --out $ROOT/logs/gptoss_eagle/eagle_sd_vs_target/eagle_rsd_vs_target_distributions
```

Outputs: `eagle_sd_vs_target.{png,json}` (step 1) and
`eagle_rsd_vs_target_distributions.{png,json}` (step 2). The committed copies live
under `sdpo/diagnose/results/eagle_rsd_vs_target/`.

**What changed to make it run**
- `traineagle3/configs.py`: accept yarn `rope_scaling` (`rope_type=yarn`), explicit `rope_theta`, optional `head_dim`.
- `traineagle3/cnets.py`: yarn-rope branch, `head_dim=64` support, removed duplicate `head_dim*num_heads == hidden_size` check (GPT-OSS EAGLE3 has `64*64=4096 ≠ 2880`).
