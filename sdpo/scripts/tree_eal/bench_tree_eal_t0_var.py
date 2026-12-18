"""T=0 Tree EAL (TreeEAL-Avg) with a path-variance term.

loss = -E_paths[e_k] + lam * Var_paths(e_k), e_k = expected accepted length of
kept path k (see greedy_tree_eal_more_dense_t0, --t0_var_coef).  lam>0 penalizes
spread between the kept paths, lam<0 rewards it.

Base setting = best T0-loss run of the sweep: coef 3, uniform weights, q at T=1
(t0_c3_pt1, 4.204).  Same data / lr / epochs / T=0 eval protocol as the sweep.
Usage: python bench_tree_eal_t0_var.py [--dry]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_tree_eal_t0 as b  # noqa: E402

ROOT = b.ROOT
SWEEP = f'{ROOT}/checkpoints/bench_tree_eal_t0_sweep_10k'
OLD = b.CKPT
b.CKPT = f'{ROOT}/checkpoints/bench_tree_eal_t0_var_10k'
b.LOGDIR = f'{ROOT}/logs/bench_tree_eal_t0_var_10k'

BASE = dict(anchor='kl', aux_loss='greedy_tree_eal_more_dense_t0',
            aux_weight='uniform', altree_topk='4,3,2,1,1,1,1',
            coef=3.0, pT_max=1.0, pT_min=1.0)
LAMS = [0.3, -0.3, 1.0, -1.0, 3.0, -3.0]


def nm(l):
    return f'var_{"p" if l > 0 else "m"}{abs(l):g}'.replace('.', 'p')


b.METHODS = [(nm(l), dict(BASE, extra=f'--tree_path_topk 4 --t0_var_coef {l}'), None)
             for l in LAMS]

REF = [
    ('pure_kl', f'{OLD}/eval/pure_kl_old_t0eval.json'),
    ('chain_eal_c1_t05', f'{OLD}/eval/chain_eal_t1_c1_t05_old_t0eval.json'),
    ('t1loss_tree_c2_t10', f'{SWEEP}/eval/t1loss_tree_c2_t10_old_t0eval.json'),
    ('t0_c3_pt1 (lam=0 base)', f'{SWEEP}/eval/t0_c3_pt1_t0eval.json'),
]


def _row(path):
    r = json.load(open(path)).get('results', {})
    v = [r.get(x, {}).get('tree', {}).get('mean_alpha') for x in b.BENCHES]
    return v if all(x is not None for x in v) else None


def summarize(out_dir):
    text = '\n=== T=0 Tree EAL + path variance (greedy verify, greedy draft) ===\n'
    rows = list(REF) + [(n, f'{out_dir}/{n}_t0eval.json') for n, _, _ in b.METHODS]
    for n, p in rows:
        if os.path.isfile(p):
            v = _row(p)
            if v:
                text += (f'{n:26s} avg={sum(v)/3:.3f}  gsm={v[0]:.3f}  '
                         f'he={v[1]:.3f}  sg={v[2]:.3f}\n')
    print(text, flush=True)
    with open(f'{b.LOGDIR}/summary.txt', 'w') as f:
        f.write(text)


b.summarize = summarize
if __name__ == '__main__':
    b.main()
