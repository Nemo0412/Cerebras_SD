"""EAL-as-reward (GRPO) benchmark: Tree EAL reward at T=1 and at T=0.

Loss = KL anchor + grpo_coef * L_RL, where L_RL is the on-policy GRPO loss of
`SmallLMDraftModel._compute_grpo_tree_loss` (reward = accepted length of a
sampled draft tree with widths 4,3,2,1,1,1,1 against a T=1-sampled target
token (tree_t1) or the T=0 greedy target token (tree_t0)).

Runs (same data / lr / epochs as bench_tree_eal_entropic / _t0: 10K zero-overlap
mix, 1 epoch, lr 2e-6, 2 GPUs ZeRO-2, eff. batch 8):
  rl_t1_c0p1, rl_t1_c0p3 -> evaluated with the T=1 protocol (eagle verify)
  rl_t0_c0p1, rl_t0_c0p3 -> evaluated with the T=0 protocol (greedy verify)
Baselines (pure_kl, Tree EAL loss, Chain EAL) are read from the existing evals.

Only uses GPUs with < 2000 MiB used.  Usage: python bench_tree_eal_rl.py [--dry]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_tree_eal_t0 as b  # noqa: E402  (reuse scheduler / helpers)

ROOT, REPO = b.ROOT, b.REPO
OLD_T1 = f'{ROOT}/checkpoints/bench_tree_eal_entropic_10k/eval'
OLD_T0 = f'{ROOT}/checkpoints/bench_tree_eal_t0_10k/eval'
b.CKPT = f'{ROOT}/checkpoints/bench_tree_eal_rl_10k'
b.LOGDIR = f'{ROOT}/logs/bench_tree_eal_rl_10k'

TREE = '4,3,2,1,1,1,1'
RL = dict(extra='--grpo_k_groups 8 --grpo_m 8 --grpo_sample_temp 1.0')
# (name, reward, coef, eval temperature)
RUNS = [
    ('rl_t1_c0p1', 'tree_t1', 0.1, 1.0),
    ('rl_t0_c0p1', 'tree_t0', 0.1, 0.0),
    ('rl_t1_c0p3', 'tree_t1', 0.3, 1.0),
    ('rl_t0_c0p3', 'tree_t0', 0.3, 0.0),
]
b.METHODS = [(n, dict(reward=r, coef=c, T=t), None) for n, r, c, t in RUNS]


def train_cmd(name, cfg, gpus, port):
    save = f'{b.CKPT}/{name}'
    os.makedirs(save, exist_ok=True)
    b.ds_config(f'{save}/ds_train.json', len(gpus), sum(1 for _ in open(b.TRAIN)), b.LR)
    inc = ','.join(map(str, gpus))
    return (
        f'rm -rf {save}/state_* ; '
        f'LR={b.LR} {b.DS} --master_port {port} --include localhost:{inc} '
        f'sdpo/main_small_lm.py --basepath {b.BASE} --draftpath {b.DRAFT} '
        f'--trainpath {b.TRAIN} --testpath {b.VAL} '
        f'--deepspeed_config {save}/ds_train.json --savedir {save} '
        f'--anchor kl --aux_loss none --sigmoid_coef 1.0 '
        f'--anchor_weight none --altree_topk {TREE} '
        f'--T_max 0.1 --T_min 0.1 --prob_T_max 1.0 --prob_T_min 1.0 '
        f'--grpo_coef {cfg["coef"]} --grpo_reward {cfg["reward"]} {RL["extra"]} '
        f'--gamma 7 --lr {b.LR} --max_len 2048 --num_epochs {b.EPOCHS} --seed 0 '
        f'> {b.LOGDIR}/{name}_train.log 2>&1'
    )


def eval_cmd(tag, state_dir, out_dir, gpu, temp):
    stripped = f'{state_dir}_stripped'
    t1 = temp > 0
    return (
        f'{b.PY} -c {b.sh_quote(b.STRIP)} {state_dir} {stripped} {b.DRAFT} && '
        f'CUDA_VISIBLE_DEVICES={gpu} {b.PY} -u sdpo/eval_small_lm_tree.py '
        f'--base-model-path {b.BASE} --draft-model-path {stripped} '
        f'--bench-name {b.HELDOUT_BENCH} --data-dir {b.HELDOUT} '
        f'--gamma 7 --top-k 4,3,2,1,1,1,1 --budget 128 --path-topk 4 '
        f'--max-new-tokens 256 --num-samples 60 --temperature {temp} --seed 0 '
        f'--draft-mode argmax --verify-mode {"eagle" if t1 else "greedy"} '
        f'--tag {tag} --output-dir {out_dir} > {b.LOGDIR}/eval_{tag}.log 2>&1'
    )


def build_jobs():
    jobs, out = [], f'{b.CKPT}/eval'
    for i, (name, cfg, _) in enumerate(b.METHODS):
        state = f'{b.CKPT}/{name}/state_{b.EPOCHS - 1}'
        jobs.append(dict(
            name=f'train_{name}', ngpu=2, deps=[],
            done=f'{state}/pytorch_model.bin',
            make=lambda g, n=name, c=cfg, p=35500 + i: train_cmd(n, c, g, p)))
        tag = f'{name}_t0eval'  # suffix kept so the shared scheduler orders evals first
        jobs.append(dict(
            name=tag, ngpu=1, deps=[f'train_{name}'], done=f'{out}/{tag}.json',
            make=lambda g, s=state, t=tag, T=cfg['T']: eval_cmd(t, s, out, g[0], T)))
    return jobs


def _row(path):
    r = json.load(open(path)).get('results', {})
    v = [r.get(x, {}).get('tree', {}).get('mean_alpha') for x in b.BENCHES]
    return v if all(x is not None for x in v) else None


def summarize(out_dir):
    text = ''
    for title, base, names in (
        ('T=1 (eagle verify, greedy draft)', OLD_T1,
         [('pure_kl', 'pure_kl_heldout'),
          ('tree_eal_loss_c2_t05', 'tree_eal_c2_t05_heldout'),
          ('chain_eal_c1_t05', 'chain_eal_c1_t05_heldout')]),
        ('T=0 (greedy verify, greedy draft)', OLD_T0,
         [('pure_kl', 'pure_kl_old_t0eval'),
          ('tree_eal_loss_c2_t05', 'tree_eal_t1_c2_t05_old_t0eval'),
          ('chain_eal_c1_t05', 'chain_eal_t1_c1_t05_old_t0eval')]),
    ):
        text += f'\n=== EAL-as-reward vs baselines: {title} ===\n'
        rows = [(n, f'{base}/{f}.json') for n, f in names]
        rows += [(n, f'{out_dir}/{n}_t0eval.json') for n, _, _, t in RUNS
                 if (t > 0) == title.startswith('T=1')]
        for n, p in rows:
            if os.path.isfile(p):
                v = _row(p)
                if v:
                    text += (f'{n:24s} avg={sum(v)/3:.3f}  gsm={v[0]:.3f}  '
                             f'he={v[1]:.3f}  sg={v[2]:.3f}\n')
    print(text, flush=True)
    with open(f'{b.LOGDIR}/summary.txt', 'w') as f:
        f.write(text)


b.train_cmd, b.eval_cmd, b.build_jobs, b.summarize = train_cmd, eval_cmd, build_jobs, summarize

if __name__ == '__main__':
    b.main()
