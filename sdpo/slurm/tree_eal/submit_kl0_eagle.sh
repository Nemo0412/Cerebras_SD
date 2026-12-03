#!/bin/bash
# Submit EAGLE-aligned (top-k children, lossless) tree evals, with partition siblings + lock.
R=/scratch/ll5914/loss_train_q8_q06
SB=/scratch/ll5914/logs/tree_eal/eval_kl0_trio_tree_eagle.sbatch
declare -A DR=(
 [kl0_tree_eal_e2]=$R/kl0_tree_eal_mix4k5/hf_epoch_2
 [kl0_chain_eal_e2]=$R/kl0_chain_eal_mix4k5/state_2_stripped
 [kl0_pure_kl_e2]=$R/kl0_pure_kl_mix4k5/state_2_stripped
 [kl0_altree_e2]=$R/kl0_altree_mix4k5/state_2_stripped
)
for P in 4 0; do
 for T in "${!DR[@]}"; do
  for PART in l40s_public h200_tandon h100_tandon; do
   sbatch -J ev_eagle_${T}_p${P} -p $PART --export=ALL,TAG=$T,DRAFT=${DR[$T]},PATH_TOPK=$P $SB
  done
 done
done
