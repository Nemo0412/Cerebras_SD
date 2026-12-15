"""CPU tests for the Qwen3.5 hybrid draft/target tree eval (tiny random
Qwen3.5 text models, naive delta rule, no fla). Run from the repo root:
    python sdpo/scripts/qwen35/test_qwen35_pair_cpu.py

Checks
  1  HybridLM.full_logits == HF Qwen3_5ForCausalLM forward (no cache)
  2  batched prefill + commits of random, per-row different lengths == full forward
  3  path_logits from the committed state == full forward on prefix + path
  4  draft node_step tree logits == full forward on prefix + the node's ancestors
  5  eval decode: greedy == target greedy (batch of different prompts)
  6  T=0.8 2-token output distribution ~ target (lossless), path_topk 2 and full tree
"""

import os
import random
import sys
from types import SimpleNamespace

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.environ["GDN_BACKEND"] = "naive"

from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM  # noqa: E402

import eval_qwen35_tree as ev  # noqa: E402
from qwen35_pair import HybridLM  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(1)   # login nodes cap CPUs by cgroup; more threads thrash (~100x slower)
random.seed(0)
FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def err(a, b):
    return (a.float() - b.float()).abs().max().item()


def make(vocab=67, layers=4, hidden=64, seed=0, std=0.08):
    torch.manual_seed(seed)
    cfg = Qwen3_5TextConfig(
        vocab_size=vocab, hidden_size=hidden, intermediate_size=2 * hidden,
        num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_conv_kernel_dim=4, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4, max_position_embeddings=512,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1],
                         "mrope_interleaved": True},
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * (layers // 4)
        + ["linear_attention"] * (layers % 4))
    cfg._attn_implementation = "eager"
    m = Qwen3_5ForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.dim() >= 2:
                p.normal_(std=0.3 if ("embed" in name or "lm_head" in name) else std)
            elif "norm" in name and "linear_attn" not in name:
                p.normal_(std=0.1)     # Qwen3.5 RMSNorm scales by (1 + w)
    return m


def test_forward(hf, lm):
    ids = torch.randint(0, hf.config.vocab_size, (1, 23))
    with torch.no_grad():
        ref = hf(ids).logits
    e = err(lm.full_logits(ids), ref)
    check("1 HybridLM full forward == HF forward", e < 1e-4, f"(max err {e:.2e})")


def test_incremental(lm):
    V = lm.cfg.vocab_size
    seqs = [torch.randint(0, V, (n,)).tolist() for n in (19, 26, 31)]
    refs = [lm.full_logits(torch.tensor([s]))[0] for s in seqs]
    cut = [5, 9, 3]
    cache = lm.new_cache(3, 40)
    z = lm.commit(cache, [s[:c] for s, c in zip(seqs, cut)])
    worst = max(err(z[b], refs[b][cut[b] - 1]) for b in range(3))
    pos = list(cut)
    rng = random.Random(1)
    while min(len(s) - p for s, p in zip(seqs, pos)) > 0:
        add = [min(rng.randint(1, 5), len(s) - p) for s, p in zip(seqs, pos)]
        z = lm.commit(cache, [s[p:p + a] for s, p, a in zip(seqs, pos, add)])
        pos = [p + a for p, a in zip(pos, add)]
        worst = max(worst, max(err(z[b], refs[b][pos[b] - 1]) for b in range(3)))
    check("2 batched prefill + ragged commits == full forward", worst < 1e-4,
          f"(max err {worst:.2e})")
    return seqs


def test_paths_and_nodes(tgt, drf):
    V = tgt.cfg.vocab_size
    prompts = [torch.randint(0, V, (n,)).tolist() for n in (7, 12)]
    tc, dc = tgt.new_cache(2, 40), drf.new_cache(2, 40)
    tgt.commit(tc, prompts)
    droot = drf.commit(dc, prompts)
    # 3: two paths per row of different lengths (padding)
    paths = [[[1, 2, 3, 4], [5, 6]], [[7, 8, 9], [10, 11, 12, 13]]]
    ptok = torch.zeros(2, 2, 4, dtype=torch.long)
    valid = torch.zeros(2, 2, dtype=torch.long)
    for b in range(2):
        for m, p in enumerate(paths[b]):
            ptok[b, m, :len(p)] = torch.tensor(p)
            valid[b, m] = len(p)
    pl = tgt.path_logits(tc, ptok, valid)
    worst = 0.0
    for b in range(2):
        for m, p in enumerate(paths[b]):
            ref = tgt.full_logits(torch.tensor([prompts[b] + p]))[0, len(prompts[b]):]
            worst = max(worst, err(pl[b, m, :len(p)], ref))
    check("3 target path_logits == full forward on prefix + path", worst < 1e-4,
          f"(max err {worst:.2e})")
    # 4: a top-k tree via build_tree; every node's child dist vs a fresh forward
    top_k = [3, 2, 2, 1]
    tr = ev.build_tree(drf, dc, droot, 1.0, top_k, 128, torch.Generator(), "argmax")
    worst = 0.0
    for b in range(2):
        par = tr.parents[b]
        for n in range(len(par)):
            dep = tr.depths[n]
            if dep + 1 >= len(tr.child_q):
                continue
            anc, j = [], n
            while j >= 0:
                anc.append(int(tr.tok[b, j]))
                j = par[j]
            ref = torch.softmax(drf.full_logits(torch.tensor([prompts[b] + anc[::-1]]))[0, -1], -1)
            got = tr.child_q[dep + 1][b, n - tr.depth_starts[dep]]
            worst = max(worst, err(got, ref))
    check("4 draft tree node dists == full forward on prefix + ancestors", worst < 1e-5,
          f"(max err {worst:.2e}, {len(tr.parents[0])} nodes/row)")


def test_decode(tgt, drf):
    V = tgt.cfg.vocab_size
    prompts = [torch.randint(0, V, (n,)).tolist() for n in (5, 9, 6)]
    refs = []
    for p in prompts:
        seq = list(p)
        for _ in range(24):
            seq.append(int(tgt.full_logits(torch.tensor([seq]))[0, -1].argmax()))
        refs.append(seq[len(p):])
    args = SimpleNamespace(temperature=0.0, budget=128, max_new_tokens=14)
    # 5a random draft (rejections, ragged commits); 5b draft == target (long accepts)
    for name, d in (("5a random draft", drf), ("5b draft == target", tgt)):
        pair = SimpleNamespace(target=tgt, draft=d)
        rows, _, _ = ev.decode_batch(pair, prompts, args, [2, 2, 1, 1], 2, set(), seed=0)
        ok, acc, rounds = True, 0, 0
        for ref, r in zip(refs, rows):
            out = r["output_ids"]
            ok &= len(out) >= 14 and out == ref[:len(out)]
            acc += r["acc"]
            rounds += r["rounds"]
        check(f"{name}: greedy tree decode == target greedy (3 ragged prompts)", ok,
              f"(accepted {acc} draft tokens in {rounds} rounds)")


def test_lossless(tgt, drf):
    V = tgt.cfg.vocab_size
    pair = SimpleNamespace(target=tgt, draft=drf)
    prompt = torch.randint(0, V, (6,)).tolist()
    T = 0.8
    p1 = torch.softmax(tgt.full_logits(torch.tensor([prompt]))[0, -1] / T, -1)
    p2 = torch.stack([torch.softmax(tgt.full_logits(torch.tensor([prompt + [y]]))[0, -1] / T, -1)
                      for y in range(V)])
    joint = (p1.unsqueeze(1) * p2).flatten()
    n_rep, per = 20, 200
    n = n_rep * per
    sim = torch.multinomial(joint, n, replacement=True)
    tv0 = 0.5 * (torch.bincount(sim, minlength=V * V).float() / n - joint).abs().sum().item()
    for path_topk in (2, 0):
        args = SimpleNamespace(temperature=T, budget=128, max_new_tokens=2,
                               draft_mode="argmax", verify_mode="eagle")
        counts = {}
        for rep in range(n_rep):
            rows, _, _ = ev.decode_batch(pair, [prompt] * per, args, [3, 2, 1], path_topk,
                                         set(), seed=rep)
            for r in rows:
                k = tuple(r["output_ids"][:2])
                counts[k] = counts.get(k, 0) + 1
        emp = torch.zeros(V * V)
        for (a, b), c in counts.items():
            emp[a * V + b] = c / n
        tv = 0.5 * (emp - joint).abs().sum().item()
        check(f"6 argmax+eagle path_topk={path_topk} T={T} output ~ target (lossless)",
              tv < tv0 * 1.3 + 0.01, f"(TV {tv:.4f}, sampling-noise TV {tv0:.4f}, n={n})")


def main():
    hf_t = make(seed=0)
    hf_d = make(layers=4, hidden=48, seed=1, std=0.15)
    tgt, drf = HybridLM(hf_t), HybridLM(hf_d)
    test_forward(hf_t, tgt)
    test_incremental(tgt)
    test_paths_and_nodes(tgt, drf)
    test_decode(tgt, drf)
    small_t = HybridLM(make(vocab=9, seed=2))
    small_d = HybridLM(make(vocab=9, hidden=48, seed=3, std=0.3))
    test_lossless(small_t, small_d)
    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}", flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
