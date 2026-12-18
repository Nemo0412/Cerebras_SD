"""T=0 Tree EAL with *true* path variance (soft path weights + path-private β).

loss = -E_soft + lam * Var_soft, where
  w_P = softmax(Σ_j log q(v_{P,j}) / path_temp) over all cartesian paths,
  β_{P,j} = 1{v=g*} else σ((z(g*)-z(v))/match_temp),
  e_P = Σ_d Π_{j≤d} β_{P,j},  E=Σ w e,  Var=Σ w (e-E)^2.

Base: coef 3, widths 4,3,2,1,1,1,1 (best hard TreeEAL-Avg setting). Same
data / lr / epochs / T=0 eval as the other T0 benches.
Usage: python bench_tree_eal_t0_softvar.py [--dry]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_tree_eal_t0 as b  # noqa: E402

ROOT = b.ROOT
SWEEP = f'{ROOT}/checkpoints/bench_tree_eal_t0_sweep_10k'
OLD = f'{ROOT}/checkpoints/bench_tree_eal_t0_10k'
b.CKPT = f'{ROOT}/checkpoints/bench_tree_eal_t0_softvar_10k'
b.LOGDIR = f'{ROOT}/logs/bench_tree_eal_t0_softvar_10k'

TREE = '4,3,2,1,1,1,1'


def cfg(lam, path_temp=0.5, match_temp=0.5):
    return dict(
        anchor='kl', aux_loss='greedy_tree_eal_more_dense_t0',
        aux_weight='uniform', altree_topk=TREE, coef=3.0,
        pT_max=1.0, pT_min=1.0,
        extra=(f'--tree_path_topk 4 --t0_soft_path --t0_var_coef {lam} '
               f'--t0_path_temp {path_temp} --t0_match_temp {match_temp}'),
    )


def nm(lam, pt, mt):
    s = f'soft_l{"p" if lam >= 0 else "m"}{abs(lam):g}'.replace('.', 'p')
    if pt != 0.5:
        s += f'_pt{pt:g}'.replace('.', 'p')
    if mt != 0.5:
        s += f'_mt{mt:g}'.replace('.', 'p')
    return s


RUNS = [
    (0.0, 0.5, 0.5),
    (0.3, 0.5, 0.5),
    (-0.3, 0.5, 0.5),
    (1.0, 0.5, 0.5),
    (-1.0, 0.5, 0.5),
    (0.3, 0.2, 0.5),
    (-0.3, 0.2, 0.5),
    (0.3, 0.5, 0.2),
]
b.METHODS = [(nm(l, pt, mt), cfg(l, pt, mt), None) for l, pt, mt in RUNS]

REF = [
    ('pure_kl', f'{OLD}/eval/pure_kl_old_t0eval.json'),
    ('chain_eal_c1_t05', f'{OLD}/eval/chain_eal_t1_c1_t05_old_t0eval.json'),
    ('t1loss_tree_c2_t10', f'{SWEEP}/eval/t1loss_tree_c2_t10_old_t0eval.json'),
    ('t0_c3_pt1 (hard, lam0)', f'{SWEEP}/eval/t0_c3_pt1_t0eval.json'),
]


def _row(path):
    r = json.load(open(path)).get('results', {})
    v = [r.get(x, {}).get('tree', {}).get('mean_alpha') for x in b.BENCHES]
    return v if all(x is not None for x in v) else None


def summarize(out_dir):
    text = ('\n=== T=0 soft-path Tree EAL ± Var '
            '(greedy verify, greedy draft) ===\n')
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
