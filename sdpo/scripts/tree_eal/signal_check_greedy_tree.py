"""Compare training-signal strength of Chain al_tv against Tree_EAL_More_dense.

For a few real rows, reports per loss: E[L] (negated aux), the draft-gradient
norm of aux, and the cosine of that gradient with the KL anchor gradient.
For the greedy tree it also reports hard B^(k) next to the soft surrogate.
"""
import argparse
import sys
import os

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from transformers import AutoTokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True)
ap.add_argument('--draft', required=True)
ap.add_argument('--data', required=True)
ap.add_argument('--n', type=int, default=6)
ap.add_argument('--max_len', type=int, default=1024)
ap.add_argument('--topk', default='4,3,2,1,1,1,1')
args = ap.parse_args()

from small_lm_model import SmallLMDraftModel, greedy_group_advance  # noqa: E402

MAIN = os.path.join(os.path.dirname(__file__), '..', '..', 'main_small_lm.py')


def load_builder():
    text = open(MAIN).read()
    start = text.index('SYSTEM_MSG')
    start = text.rfind('\n', 0, start) + 1
    end = text.index('class DataCollator')
    g = {'torch': torch, 'load_dataset': __import__('datasets').load_dataset}
    exec(text[start:end], g)
    return g['build_dataset']


build_dataset = load_builder()
tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
ds = build_dataset(tok, args.data, args.max_len, max_samples=args.n, gamma=7)

model = SmallLMDraftModel(args.base, args.draft, gamma=7, dtype=torch.bfloat16).cuda()
model.altree_topk = [int(x) for x in args.topk.split(',')]
model.tree_path_topk = 4
VARIANTS = [
    ('al_tv', 'al_tv', False),
    ('greedy_t1', 'greedy_tree_eal_more_dense_t1', False),
    ('greedy_t0', 'greedy_tree_eal_more_dense_t0', False),
    ('greedy_t0_qanneal', 'greedy_tree_eal_more_dense_t0', True),
]
params = [p for p in model.draft_model.parameters() if p.requires_grad]


def flat_grad(t):
    g = torch.autograd.grad(t, params, retain_graph=True, allow_unused=True)
    return torch.cat([(x if x is not None else torch.zeros_like(p)).float().flatten().cpu()
                      for x, p in zip(g, params)])


ks = model.altree_topk
for T in (1.0, 0.5, 0.1):
    acc = {}
    for i in range(len(ds)):
        row = ds[i]
        b = {k: torch.tensor([row[k]]).cuda() for k in ('input_ids', 'attention_mask', 'loss_mask')}
        for name, aux_name, q_anneal in VARIANTS:
            model.t0_q_anneal = q_anneal
            total, aux, info = model(**b, sigmoid_coef=0.0, prob_temperature=T,
                                     anchor='kl', aux_loss=aux_name)
            g_kl = flat_grad(total)
            g_aux = flat_grad(aux)
            cos = F.cosine_similarity(g_kl, g_aux, dim=0).item()
            r = acc.setdefault(name, [0, 0, 0, 0])
            r[0] += -aux.item(); r[1] += g_aux.norm().item()
            r[2] += g_kl.norm().item(); r[3] += cos
            del g_kl, g_aux, total, aux
        with torch.no_grad():
            ids = b['input_ids']
            tl = model.target_model(input_ids=ids).logits[:, :-1].float()
            dl = model.draft_model(input_ids=ids).logits[:, :-1].float()
            p = F.softmax(tl, -1)
            lq = F.log_softmax(dl, -1)
            m = b['loss_mask'][:, 1:].bool()
            soft = greedy_group_advance(p, lq, ks, T)
            top = lq.topk(max(ks), -1).indices
            hk = acc.setdefault('_B', {})
            for k in sorted(set(ks)):
                hard = p.gather(-1, top[..., :k]).sum(-1)
                h = hk.setdefault(k, [0, 0])
                h[0] += hard[m].mean().item(); h[1] += soft[k][m].mean().item()
        torch.cuda.empty_cache()
    n = len(ds)
    print(f'\n=== prob_T={T} ({n} rows) ===')
    for name, r in acc.items():
        if name == '_B':
            continue
        print(f'{name:26s} E[L]={r[0]/n:.3f} |g_aux|={r[1]/n:.4f} |g_kl|={r[2]/n:.4f} '
              f'ratio(10*|g_aux|/|g_kl|)={10*r[1]/r[2]:.2f} cos(g_kl,g_aux)={r[3]/n:+.3f}')
    for k, (h, s) in sorted(acc['_B'].items()):
        print(f'  B^({k}) hard={h/n:.4f} soft(tau={T})={s/n:.4f}')
