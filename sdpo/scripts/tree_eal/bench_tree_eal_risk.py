"""Risk-sensitive Tree EAL follow-up (T=0 soft-path + T=1 analytic).

Groups
  A. fixed soft-path base: coef 0.75, path weights normalized over the
     eval's top-4 paths (--t0_path_keep 4); lam=0, lam=+1, entropic risk
     eta in {1, 2, 4} (--t0_risk_eta).
  B. lam peak on the old soft-path base (coef 3, all 24 paths): lam=+2, +3.
  C. T1 analytic Tree EAL c2_t10 (coef 2, tau 1.0) with entropic risk over
     windows (--t1_risk_eta 0.5 / 1 / 2); evaluated at T=0 and T=1.
Same data / lr / epochs / eval protocols as the previous benches.
Usage: python bench_tree_eal_risk.py [--dry]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_tree_eal_t0 as b  # noqa: E402

ROOT = b.ROOT
E_T1 = f'{ROOT}/checkpoints/bench_tree_eal_entropic_10k/eval'
E_T0 = f'{ROOT}/checkpoints/bench_tree_eal_t0_10k/eval'
E_SW = f'{ROOT}/checkpoints/bench_tree_eal_t0_sweep_10k/eval'
E_SV = f'{ROOT}/checkpoints/bench_tree_eal_t0_softvar_10k/eval'
b.CKPT = f'{ROOT}/checkpoints/bench_tree_eal_risk_10k'
b.LOGDIR = f'{ROOT}/logs/bench_tree_eal_risk_10k'
TREE = '4,3,2,1,1,1,1'


def soft(coef, extra):
    return dict(anchor='kl', aux_loss='greedy_tree_eal_more_dense_t0',
                aux_weight='uniform', altree_topk=TREE, coef=coef,
                pT_max=1.0, pT_min=1.0,
                extra=('--tree_path_topk 4 --t0_soft_path --t0_path_temp 0.5 '
                       '--t0_match_temp 0.5 ' + extra))


def t1(eta):
    return dict(anchor='kl', aux_loss='greedy_tree_eal_more_dense_t1',
                aux_weight='uniform', altree_topk=TREE, coef=2.0,
                pT_max=1.0, pT_min=1.0,
                extra=f'--t1_cand_m 64 --t1_risk_eta {eta}')


FIX = '--t0_path_keep 4 '
# (name, cfg, eval temperatures)
RUNS = [
    ('sfix_l0', soft(0.75, FIX + '--t0_var_coef 0'), (0.0,)),
    ('t1risk_e0p5', t1(0.5), (0.0, 1.0)),
    ('sfix_r2', soft(0.75, FIX + '--t0_risk_eta 2'), (0.0,)),
    ('sfix_lp1', soft(0.75, FIX + '--t0_var_coef 1'), (0.0,)),
    ('t1risk_e1', t1(1.0), (0.0, 1.0)),
    ('sfix_r1', soft(0.75, FIX + '--t0_risk_eta 1'), (0.0,)),
    ('sfix_r4', soft(0.75, FIX + '--t0_risk_eta 4'), (0.0,)),
    ('t1risk_e2', t1(2.0), (0.0, 1.0)),
    ('soft_lp2', soft(3.0, '--t0_var_coef 2'), (0.0,)),
    ('soft_lp3', soft(3.0, '--t0_var_coef 3'), (0.0,)),
]
b.METHODS = [(n, c, None) for n, c, _ in RUNS]
EVAL_T = {n: ts for n, _, ts in RUNS}


def eval_cmd(tag, state_dir, out_dir, gpu, temp):
    stripped = f'{state_dir}_stripped'
    return (
        f'{b.PY} -c {b.sh_quote(b.STRIP)} {state_dir} {stripped} {b.DRAFT} && '
        f'CUDA_VISIBLE_DEVICES={gpu} {b.PY} -u sdpo/eval_small_lm_tree.py '
        f'--base-model-path {b.BASE} --draft-model-path {stripped} '
        f'--bench-name {b.HELDOUT_BENCH} --data-dir {b.HELDOUT} '
        f'--gamma 7 --top-k 4,3,2,1,1,1,1 --budget 128 --path-topk 4 '
        f'--max-new-tokens 256 --num-samples 60 --temperature {temp} --seed 0 '
        f'--draft-mode argmax --verify-mode {"eagle" if temp > 0 else "greedy"} '
        f'--tag {tag} --output-dir {out_dir} > {b.LOGDIR}/eval_{tag}.log 2>&1'
    )


def build_jobs():
    jobs, out = [], f'{b.CKPT}/eval'
    for i, (name, cfg, _) in enumerate(b.METHODS):
        state = f'{b.CKPT}/{name}/state_{b.EPOCHS - 1}'
        jobs.append(dict(
            name=f'train_{name}', ngpu=2, deps=[],
            done=f'{state}/pytorch_model.bin',
            make=lambda g, n=name, c=cfg, p=35600 + i: b.train_cmd(n, c, g, p)))
        for T in EVAL_T[name]:
            # all eval tags end in _t0eval so the shared scheduler runs them first
            tag = f'{name}_t0eval' if T == 0 else f'{name}_T1_t0eval'
            jobs.append(dict(
                name=tag, ngpu=1, deps=[f'train_{name}'], done=f'{out}/{tag}.json',
                make=lambda g, s=state, t=tag, TT=T: eval_cmd(t, s, out, g[0], TT)))
    return jobs


def _row(path):
    if not os.path.isfile(path):
        return None
    r = json.load(open(path)).get('results', {})
    v = [r.get(x, {}).get('tree', {}).get('mean_alpha') for x in b.BENCHES]
    return v if all(x is not None for x in v) else None


def summarize(out_dir):
    t0 = [('pure_kl', f'{E_T0}/pure_kl_old_t0eval.json'),
          ('chain_eal_c1_t05', f'{E_T0}/chain_eal_t1_c1_t05_old_t0eval.json'),
          ('t1_tree_c2_t10 (eta0)', f'{E_SW}/t1loss_tree_c2_t10_old_t0eval.json'),
          ('hard_t0_c3 (lam0)', f'{E_SW}/t0_c3_pt1_t0eval.json'),
          ('soft_c3 lam0 (old)', f'{E_SV}/soft_lp0_t0eval.json'),
          ('soft_c3 lam+1 (old)', f'{E_SV}/soft_lp1_t0eval.json')]
    t0 += [(n, f'{out_dir}/{n}_t0eval.json') for n, _, _ in RUNS]
    t1 = [('pure_kl', f'{E_T1}/pure_kl_heldout.json'),
          ('chain_eal_c1_t05', f'{E_T1}/chain_eal_c1_t05_heldout.json'),
          ('t1_tree_c2_t05', f'{E_T1}/tree_eal_c2_t05_heldout.json'),
          ('t1_tree_c2_t10 (eta0)', f'{E_T1}/tree_eal_c2_t10_heldout.json')]
    t1 += [(n, f'{out_dir}/{n}_T1_t0eval.json') for n, _, ts in RUNS if 1.0 in ts]
    text = ''
    for title, rows in (('T=0 (greedy verify)', t0), ('T=1 (eagle verify)', t1)):
        text += f'\n=== Risk-sensitive Tree EAL: {title} ===\n'
        for n, p in rows:
            v = _row(p)
            if v:
                text += (f'{n:24s} avg={sum(v)/3:.3f}  gsm={v[0]:.3f}  '
                         f'he={v[1]:.3f}  sg={v[2]:.3f}\n')
    print(text, flush=True)
    with open(f'{b.LOGDIR}/summary.txt', 'w') as f:
        f.write(text)


b.eval_cmd, b.build_jobs, b.summarize = eval_cmd, build_jobs, summarize

if __name__ == '__main__':
    b.main()
