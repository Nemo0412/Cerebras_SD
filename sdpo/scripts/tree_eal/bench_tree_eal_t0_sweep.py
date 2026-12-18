"""Parameter sweep of the greedy Tree EAL loss under the T=0 protocol.

Target to beat: Chain EAL (T1 loss, c1, tau .5) at T=0 = 4.204 avg (KL 4.178,
Tree EAL T1 loss c2 4.202, T0 loss c10 4.198 / c35 4.172).

Sweeps greedy_tree_eal_more_dense_t0 (TreeEAL-Avg, widths 4,3,2,1,1,1,1):
  coef            : 3, 5 (smaller than the old 10 / 35, which got worse with coef)
  q temperature   : --t0_q_anneal with prob_T 0.5 / 0.3 (q(g*) sharpened toward
                    the draft argmax = the actual greedy acceptance indicator)
plus T=0 eval of two extra already-trained T1 Tree EAL checkpoints.

Same data / lr / epochs / eval protocol as bench_tree_eal_t0.py (10K zero-overlap
mix, 1 epoch, lr 2e-6, 2 GPUs; eval 3 held-out sets x 60, T=0 greedy verify).
Usage: python bench_tree_eal_t0_sweep.py [--dry]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_tree_eal_t0 as b  # noqa: E402

ROOT = b.ROOT
OLD = b.CKPT  # bench_tree_eal_t0_10k (existing T0 evals)
OLD_T1 = b.OLD
b.CKPT = f'{ROOT}/checkpoints/bench_tree_eal_t0_sweep_10k'
b.LOGDIR = f'{ROOT}/logs/bench_tree_eal_t0_sweep_10k'

TREE = '4,3,2,1,1,1,1'
BASE_CFG = dict(anchor='kl', aux_loss='greedy_tree_eal_more_dense_t0',
                aux_weight='uniform', altree_topk=TREE)


def cfg(coef, pT=1.0):
    extra = '--tree_path_topk 4' + (' --t0_q_anneal' if pT < 1.0 else '')
    return dict(BASE_CFG, coef=coef, pT_max=pT, pT_min=pT, extra=extra)


b.METHODS = [
    ('t0_c5_pt1', cfg(5.0), None),
    ('t0_c5_pt05', cfg(5.0, 0.5), None),
    ('t0_c3_pt1', cfg(3.0), None),
    ('t0_c10_pt05', cfg(10.0, 0.5), None),
    ('t0_c3_pt05', cfg(3.0, 0.5), None),
    ('t0_c5_pt03', cfg(5.0, 0.3), None),
    ('t1loss_tree_c1_t05_old', None, f'{OLD_T1}/tree_eal_c1_t05/state_0'),
    ('t1loss_tree_c2_t10_old', None, f'{OLD_T1}/tree_eal_c2_t10/state_0'),
]

REF = [  # (label, json path) already evaluated at T=0 with the same protocol
    ('pure_kl', f'{OLD}/eval/pure_kl_old_t0eval.json'),
    ('chain_eal_c1_t05 (T1 loss)', f'{OLD}/eval/chain_eal_t1_c1_t05_old_t0eval.json'),
    ('tree_eal_c2_t05 (T1 loss)', f'{OLD}/eval/tree_eal_t1_c2_t05_old_t0eval.json'),
    ('tree_t0_c10 (T0 loss)', f'{OLD}/eval/tree_t0_c10_t0eval.json'),
    ('tree_t0_c35 (T0 loss)', f'{OLD}/eval/tree_t0_c35_t0eval.json'),
]


def _row(path):
    r = json.load(open(path)).get('results', {})
    v = [r.get(x, {}).get('tree', {}).get('mean_alpha') for x in b.BENCHES]
    return v if all(x is not None for x in v) else None


def summarize(out_dir):
    text = '\n=== T=0 sweep (greedy verify, greedy draft, path_topk=4) ===\n'
    rows = list(REF) + [(n, f'{out_dir}/{n}_t0eval.json') for n, _, _ in b.METHODS]
    for n, p in rows:
        if os.path.isfile(p):
            v = _row(p)
            if v:
                text += (f'{n:28s} avg={sum(v)/3:.3f}  gsm={v[0]:.3f}  '
                         f'he={v[1]:.3f}  sg={v[2]:.3f}\n')
    print(text, flush=True)
    with open(f'{b.LOGDIR}/summary.txt', 'w') as f:
        f.write(text)


b.summarize = summarize

if __name__ == '__main__':
    b.main()
