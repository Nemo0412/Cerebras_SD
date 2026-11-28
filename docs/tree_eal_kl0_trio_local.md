# KL=0 trio on local A6000s (Tree-EAL-upload)

Compare three drafts under **KL weight = 0** (isolate EAL):

| Method | Script loss | Train entry |
|--------|-------------|-------------|
| Pure Chain KL | position KL | `main_small_lm.py --anchor kl --aux_loss none` |
| Chain Sample EAL | `al_tv` | `main_small_lm.py --anchor none --aux_loss al_tv` |
| Sample Tree EAL | `sample_rsd` dense residual TV | `main_small_lm_tree_v2.py --eal_mode sample_rsd --anchor_kl_coef 0` |

## Data generation

Upstream recipe: `sdpo/scripts/tree_eal/build_mix_sg_gsm_he_mt.py` + `prep_mix_sg_gsm_he_mt.sbatch`.

Local runner (this box has Alpaca Qwen3-8B regen instead of full ShareGPT regen):

```bash
bash sdpo/scripts/tree_eal/run_kl0_trio_local_a6000.sh prep
```

Produces under `/mnt/ssd_ext/lls/cerebras_sd/data/kl0_mix/`:

- `gsm8k_qwen3_8b_regen.jsonl` (600)
- `humaneval_qwen3_8b_regen.jsonl`
- `mt_bench_qwen3_8b_regen.jsonl` (80 turn-1)
- `mix_sg_gsm_he_mt_4k5.jsonl` (~4.5k; Alpaca pool as ShareGPT stand-in)

## Train

```bash
bash sdpo/scripts/tree_eal/run_kl0_trio_local_a6000.sh train
```

Checkpoints: `/mnt/ssd_ext/lls/cerebras_sd/checkpoints/kl0_trio/{kl0_tree_eal_mix,kl0_chain_eal_mix,kl0_pure_kl_mix}/`.

## SGLang infer (speedup vs autoregressive)

```bash
bash sdpo/scripts/tree_eal/run_kl0_trio_local_a6000.sh eval
```

Uses `sdpo/eval_sglang_tree.py` with modes `tree,chain,vanilla`. Vanilla = target-only AR (speedup denominator). Reports accept length α and tok/s per bench.

## Branch

Tracked from `Tree-EAL-upload` (`d56177a` and local A6000 orchestrator).
