"""Tree speculative-decoding eval for the GDN target + GDN EAGLE draft.

Default protocol = upstream 5test's greedy-draft EAGLE eval
(run_eagle_eval_math_mbpp.sh: --draft-mode argmax --verify-mode eagle
--temperature 1.0 --top-k 4,3,2,1,1,1,1 --budget 128 --path-topk 4):
  * draft tree: each node's children are the draft's top-k; scores are cumulative
    draft log-probs at T=1; the node budget prunes the last depth by score;
  * only the union of the path_topk best root-to-leaf paths is verified
    (--path-topk 0 = the full tree);
  * EAGLE verify (one-hot q): siblings in rank order, accept x w.p. p[x], on reject
    p[x] = 0 and renormalize; the correction is drawn from the final p. Lossless
    for any candidate set chosen without the target's randomness, so with or
    without path_topk and for sampled trees too.
--draft-mode sample --verify-mode rsd is the older Llama/gpt-oss protocol
(eval_eagle3_tree.py): children sampled at T without replacement, roots scored at
T, residual sibling verify. It is lossless only with --path-topk 0: pruning a
sampled tree by draft score biases RSD's residual, which assumes the candidates
are draws from q (sdpo/scripts/gdn/test_gdn_eagle_cpu.py).
alpha = accepted draft tokens per round (correction not counted), first user
turn only, stop at max_new_tokens or EOS.
--chain-baseline also runs a gamma-chain (top-k 1 per depth) with the same draft.
--temperature 0 is greedy (top-k children, accept iff token == target argmax), the
SpecLA paper's setting.

GDN specifics: no attention, so no tree mask. Every prompt keeps a carry
(GdnEagleModel.prefill/commit): target and draft recurrent states after the
committed tokens. Draft tree steps gather the parent node's state; the target
verifies each kept root-to-leaf path as one padded row started from the
prompt's committed state. Committed state only ever advances over accepted
tokens + the correction.

Prompt format (base model, no chat template): "<s>User: {turn}\\nAssistant:".
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_gdn import PROMPT_TEMPLATE  # noqa: E402
from gdn_eagle_model import GdnEagleModel  # noqa: E402
from gdn_lm import state_cat, state_index  # noqa: E402


def load_questions(bench, data_dir):
    path = os.path.join(data_dir, bench, "question.jsonl")
    if not os.path.exists(path):
        print(f"  Bench {bench} not found at {path}, skipping", flush=True)
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def first_turn(q):
    return q["turns"][0] if "turns" in q else q.get("prompt", "")


def al_stats(al):
    if not al:
        return {"n_windows": 0}
    a = np.asarray(al, dtype=np.float64)
    return {"n_windows": int(a.size), "median_al": float(np.median(a)),
            "p5_al": float(np.percentile(a, 5)), "p25_al": float(np.percentile(a, 25)),
            "p75_al": float(np.percentile(a, 75)), "p95_al": float(np.percentile(a, 95)),
            "std_al": float(a.std(ddof=1)) if a.size >= 2 else 0.0, "max_al": int(a.max())}


class Tree:
    def __init__(self):
        self.tok = None          # [B, N]
        self.score = None        # [B, N]
        self.parents = None      # [B][N]
        self.depths = None       # [N]
        self.rank = None         # [B][N]
        self.child_q = []        # child_q[d]: dists of the children of depth d-1 nodes
        self.depth_starts = []


@torch.inference_mode()
def build_tree(model, ctx_state, ctx_hid, drf_root, T, top_k, budget, gen, draft_mode="argmax",
               real_hid=None):
    """Top-k (draft_mode argmax, or T == 0) or sampled draft tree for B prompts.
    ctx_state/ctx_hid: draft context of each prompt (B rows).
    real_hid [B, H]: if given, depth 2 takes fc(target feature of the last committed
    token) instead of the draft's own hidden (that feature exists: commit ran the
    target over the correction), so depth 2 sees exactly its teacher-forced input."""
    d = model.draft_model
    B, V = drf_root.shape
    gamma = len(top_k)
    greedy = draft_mode == "argmax" or T <= 0
    Tq = 1.0 if greedy else T
    tr = Tree()
    q0 = torch.softmax(drf_root / Tq, dim=-1)
    k0 = min(top_k[0], budget)
    if greedy:
        tok = drf_root.topk(k0, dim=-1).indices
    else:
        tok = torch.multinomial(q0, k0, replacement=False, generator=gen)
    sc = F.log_softmax(drf_root / Tq, dim=-1).gather(-1, tok)
    toks, scores, ranks = [tok], [sc], [list(range(k0))]
    parents, depths = [-1] * k0, [0] * k0
    tr.child_q.append(q0)
    tr.depth_starts = [0]
    placed = k0
    last_sel = None
    parent_rows = torch.arange(B, device=tok.device).repeat_interleave(k0)
    for dd in range(1, gamma):
        n_in = toks[-1].size(1)
        hid_in = real_hid if (dd == 1 and real_hid is not None) else ctx_hid
        st2, h, pred = model.draft_step_nodes(d, ctx_state, hid_in, parent_rows,
                                              toks[-1].reshape(-1))
        pred = pred.view(B, n_in, V)
        q = torch.softmax(pred / Tq, dim=-1)
        tr.child_q.append(q)
        k = top_k[dd]
        if greedy:
            child = pred.topk(k, dim=-1).indices
        else:
            child = torch.multinomial(q.reshape(B * n_in, V), k, replacement=False,
                                      generator=gen).view(B, n_in, k)
        csc = F.log_softmax(pred, dim=-1).gather(-1, child)
        cum = (scores[-1].unsqueeze(-1) + csc).reshape(B, -1)
        flat = child.reshape(B, -1)
        n_cand = flat.size(1)
        keep = min(budget - placed, n_cand)
        if keep <= 0:
            break
        start = tr.depth_starts[-1] + n_in
        par_local = [start - n_in + j // k for j in range(n_cand)]
        if keep < n_cand:
            if dd < gamma - 1:
                raise NotImplementedError("budget prune before the last depth")
            cum, sel = cum.topk(keep, dim=-1)
            flat = flat.gather(1, sel)
            last_sel = sel.tolist()
        toks.append(flat)
        scores.append(cum)
        tr.depth_starts.append(start)
        if last_sel is None:
            parents += par_local
            ranks.append([j % k for j in range(n_cand)])
        else:
            parents = [list(parents) + [par_local[j] for j in last_sel[b]] for b in range(B)]
            ranks.append([[j % k for j in last_sel[b]] for b in range(B)])
        depths += [dd] * flat.size(1)
        placed += flat.size(1)
        ctx_state, ctx_hid = st2, h
        parent_rows = torch.arange(B * n_in, device=tok.device).repeat_interleave(k)
    tr.tok = torch.cat(toks, dim=1)
    tr.score = torch.cat(scores, dim=1)
    tr.parents = parents if isinstance(parents[0], list) else [parents] * B
    tr.depths = depths
    flat_ranks = []
    for b in range(B):
        r = []
        for rk in ranks:
            r += rk[b] if (rk and isinstance(rk[0], list)) else rk
        flat_ranks.append(r)
    tr.rank = flat_ranks
    return tr


def kept_union(parents, scores, path_topk):
    N = len(parents)
    has_child = [False] * N
    for i in range(N):
        if parents[i] >= 0:
            has_child[parents[i]] = True
    leaves = [i for i in range(N) if not has_child[i]]
    if path_topk and path_topk > 0:
        leaves = sorted(leaves, key=lambda i: scores[i], reverse=True)[:int(path_topk)]
    keep = set()
    for leaf in leaves:
        j = leaf
        while j >= 0 and j not in keep:
            keep.add(j)
            j = parents[j]
    return sorted(keep)


def union_paths(union, parents):
    """Root-to-leaf node lists of the union (its leaves)."""
    us = set(union)
    has_child = {n: False for n in union}
    for n in union:
        if parents[n] >= 0 and parents[n] in us:
            has_child[parents[n]] = True
    paths = []
    for n in union:
        if not has_child[n]:
            p, j = [], n
            while j >= 0:
                p.append(j)
                j = parents[j]
            paths.append(p[::-1])
    return paths


def verify_walk(p_root, p_nodes, kids_of, q_of, tok, rank, T, rng, gen, verify="eagle"):
    """Tree verify on one prompt. Returns (accepted nodes, correction).
    eagle: one-hot q (top-k children); rsd: residual sibling verify (sampled children);
    T <= 0: accept iff token == target argmax."""
    cur, path = -1, []
    while True:
        kids = kids_of(cur)
        logits = p_root if cur < 0 else p_nodes[cur]
        if T <= 0:
            best = int(logits.argmax().item())
            acc = next((i for i in sorted(kids, key=lambda c: rank[c]) if tok[i] == best), None)
            if acc is None:
                return path, best
            path.append(acc)
            cur = acc
            continue
        p = torch.softmax(logits.float() / T, dim=-1)
        acc = None
        if kids and verify == "eagle":
            p0 = p
            for i in sorted(kids, key=lambda c: rank[c]):
                x = tok[i]
                if rng.random() <= p[x].item():
                    acc = i
                    break
                p = p.clone()
                p[x] = 0
                s = p.sum()
                p = p / s if s > 0 else p0
        elif kids:
            q = q_of(cur).clone()
            for i in sorted(kids, key=lambda c: rank[c]):
                x = tok[i]
                if rng.random() <= min(1.0, p[x].item() / max(q[x].item(), 1e-20)):
                    acc = i
                    break
                r = torch.clamp(p - q, min=0)
                s = r.sum()
                p = r / s if s > 0 else p
                q = q.clone()
                q[x] = 0
                qs = q.sum()
                if qs > 0:
                    q = q / qs
        if acc is None:
            return path, int(torch.multinomial(p, 1, generator=gen).item())
        path.append(acc)
        cur = acc


@torch.inference_mode()
def decode_batch(model, prompts, args, top_k, path_topk, eos_ids, seed):
    dev = next(model.draft_model.parameters()).device
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    rng = random.Random(seed)
    T = float(args.temperature)
    rows = []
    for p in prompts:
        ids = torch.tensor([p], device=dev, dtype=torch.long)
        rows.append({"ids": list(p), "plen": len(p), "new": 0, "rounds": 0, "acc": 0, "al": [],
                     "done": False, "carry": model.prefill(ids)})
    t_draft = t_target = 0.0
    while True:
        act = [r for r in rows if not r["done"]]
        if not act:
            break
        B = len(act)
        t0 = time.time()
        ctx_state = state_cat([r["carry"]["dst"] for r in act])
        ctx_hid = torch.cat([r["carry"]["dh"] for r in act], 0)
        drf_root = torch.stack([r["carry"]["droot"] for r in act], 0)
        real_hid = None
        if getattr(args, "depth2_real", False):
            real_hid = torch.cat([model.draft_model.feature(r["carry"]["f"])[:, 0] for r in act], 0)
        tr = build_tree(model, ctx_state, ctx_hid, drf_root, T, top_k, args.budget, gen,
                        getattr(args, "draft_mode", "argmax"), real_hid)
        tok_cpu, sc_cpu = tr.tok.tolist(), tr.score.tolist()
        _sync(dev)
        t1 = time.time()

        unions = [kept_union(tr.parents[b], sc_cpu[b], path_topk) for b in range(B)]
        path_rows, path_toks, node_at = [], [], []
        for b in range(B):
            where = {}
            for path in union_paths(unions[b], tr.parents[b]):
                pid = len(path_toks)
                for depth, n in enumerate(path):
                    where.setdefault(n, (pid, depth))
                path_rows.append(b)
                path_toks.append([tok_cpu[b][n] for n in path])
            node_at.append(where)
        Tm = max(len(t) for t in path_toks)
        ptok = torch.zeros(len(path_toks), Tm, dtype=torch.long, device=dev)
        for i, t in enumerate(path_toks):
            ptok[i, :len(t)] = torch.tensor(t, device=dev)
        tstate = state_index(state_cat([r["carry"]["tst"] for r in act]),
                             torch.tensor(path_rows, device=dev))
        path_logits = model.target_path_logits(tstate, ptok)              # [R, Tm, V]
        _sync(dev)
        t2 = time.time()

        for b, r in enumerate(act):
            par_b = tr.parents[b]
            kids = {}
            for n in unions[b]:
                kids.setdefault(par_b[n], []).append(n)

            def q_of(n, b=b):
                dep = -1 if n < 0 else tr.depths[n]
                if dep < 0:
                    return tr.child_q[0][b].float()
                return tr.child_q[dep + 1][b, n - tr.depth_starts[dep]].float()

            p_nodes = {n: path_logits[pid, dep] for n, (pid, dep) in node_at[b].items()}
            path, corr = verify_walk(r["carry"]["z"], p_nodes, lambda n: kids.get(n, []), q_of,
                                     tok_cpu[b], tr.rank[b], T, rng, gen,
                                     getattr(args, "verify_mode", "eagle"))
            new = [tok_cpu[b][n] for n in path] + [corr]
            r["ids"].extend(new)
            r["new"] += len(new)
            r["rounds"] += 1
            r["acc"] += len(path)
            r["al"].append(len(path))
            if r["new"] >= args.max_new_tokens or any(t in eos_ids for t in new):
                r["done"] = True
                r["carry"] = None
            else:
                r["carry"] = model.commit(r["carry"], new)
        _sync(dev)
        t3 = time.time()
        t_draft += t1 - t0
        t_target += (t2 - t1) + (t3 - t2)
    for r in rows:
        r["output_ids"] = r["ids"][r["plen"]:]
    return rows, t_draft, t_target


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def run_bench(model, tok, prompts, args, top_k, path_topk, eos_ids, label):
    agg = {"rounds": 0, "acc": 0, "new": 0}
    all_al, t_d, t_t = [], 0.0, 0.0
    t_start = time.time()
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    batches = [order[i:i + args.batch_size] for i in range(0, len(order), args.batch_size)]
    done_n = 0
    for batch in batches:
        rows, td, tt = decode_batch(model, [prompts[i] for i in batch], args, top_k, path_topk,
                                    eos_ids, args.seed * 1000 + batch[0])
        t_d += td
        t_t += tt
        for i, r in zip(batch, rows):
            for k in agg:
                agg[k] += r[k]
            all_al.extend(r["al"])
            if i < args.print_samples:
                print(f"  --- [{label}] sample {i} (alpha {r['acc'] / max(r['rounds'], 1):.2f}, "
                      f"{r['new']} tok) ---\n{tok.decode(r['output_ids'])}\n", flush=True)
        done_n += len(batch)
        print(f"  [{label}] {done_n}/{len(prompts)} alpha so far "
              f"{agg['acc'] / max(agg['rounds'], 1):.3f} ({time.time() - t_start:.0f}s)", flush=True)
    return {"mean_alpha": agg["acc"] / max(agg["rounds"], 1), "total_rounds": agg["rounds"],
            "total_accepted": agg["acc"], "total_new_tokens": agg["new"],
            "n_questions": len(prompts), "wall_time": time.time() - t_start,
            "draft_time": t_d, "target_time": t_t, "gamma": len(top_k), "top_k": top_k,
            "budget": args.budget, "path_topk": path_topk, "temperature": args.temperature,
            "draft_mode": args.draft_mode, "verify_mode": args.verify_mode,
            "batch_size": args.batch_size, "depth2_real": bool(getattr(args, "depth2_real", False)),
            **al_stats(all_al), "accept_lengths": all_al}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model-path", required=True)
    ap.add_argument("--draft-model-path", required=True)
    ap.add_argument("--bench-name", default="mt_bench,gsm8k,humaneval")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--num-samples", type=int, default=80)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--draft-mode", choices=["argmax", "sample"], default="argmax")
    ap.add_argument("--verify-mode", choices=["eagle", "rsd"], default="eagle")
    ap.add_argument("--top-k", default="4,3,2,1,1,1,1")
    ap.add_argument("--budget", type=int, default=128)
    ap.add_argument("--path-topk", type=int, default=4, help="0 = verify the full tree")
    ap.add_argument("--chain-baseline", action="store_true")
    ap.add_argument("--depth2-real", action="store_true",
                    help="depth 2 uses fc(real target feature) instead of the draft's own hidden")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--print-samples", type=int, default=1)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    top_k = [int(x) for x in str(args.top_k).split(",") if x.strip()]
    dtype = getattr(torch, args.dtype)

    print(f"[GDN-EVAL] target={args.base_model_path} draft={args.draft_model_path}", flush=True)
    model = GdnEagleModel(args.base_model_path, args.draft_model_path, dtype=dtype,
                          gamma=len(top_k), top_k_per_depth=top_k)
    model.to(args.device).eval()
    model.target_model.restore_fp32_gates()
    print(f"[GDN-EVAL] aux_layers={model.aux_layers} tree top_k={top_k} budget={args.budget} "
          f"path_topk={args.path_topk} T={args.temperature} draft={args.draft_mode} "
          f"verify={args.verify_mode} batch={args.batch_size}", flush=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.base_model_path)
    eos_ids = {tok.eos_token_id}
    print(f"[GDN-EVAL] eos_ids={sorted(eos_ids)}", flush=True)

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"{args.tag}.json")
    results = {}
    if os.path.isfile(out_path):
        with open(out_path) as f:
            results = json.load(f).get("results", {})
    for bench in [b.strip() for b in args.bench_name.split(",") if b.strip()]:
        need_chain = args.chain_baseline and "baseline_chain" not in results.get(bench, {})
        if bench in results and "tree" in results[bench] and not need_chain:
            print(f"[GDN-EVAL] {bench}: already done, skipping", flush=True)
            continue
        qs = load_questions(bench, args.data_dir)[:args.num_samples]
        if not qs:
            continue
        prompts = [tok(PROMPT_TEMPLATE.format(q=first_turn(q))).input_ids for q in qs]
        print(f"[GDN-EVAL] {bench}: {len(prompts)} prompts, prompt len mean "
              f"{np.mean([len(p) for p in prompts]):.0f} max {max(len(p) for p in prompts)}",
              flush=True)
        res = results.setdefault(bench, {})
        if "tree" not in res:
            res["tree"] = run_bench(model, tok, prompts, args, top_k, args.path_topk, eos_ids,
                                    f"{bench}/tree")
            print(f"[GDN-EVAL] {bench}: tree alpha={res['tree']['mean_alpha']:.3f}", flush=True)
        if need_chain:
            res["baseline_chain"] = run_bench(model, tok, prompts, args, [1] * len(top_k), 1,
                                              eos_ids, f"{bench}/chain")
            print(f"[GDN-EVAL] {bench}: chain alpha={res['baseline_chain']['mean_alpha']:.3f}",
                  flush=True)
        with open(out_path, "w") as f:
            json.dump({"tag": args.tag, "draft": args.draft_model_path,
                       "protocol": f"{args.draft_mode} tree"
                                   + (f" + path_topk {args.path_topk} union" if args.path_topk > 0 else " (full)")
                                   + f" + {args.verify_mode} verify "
                                   + ("+ depth-2 real feature " if args.depth2_real else "")
                                   + "(eval_gdn_eagle_tree.py)",
                       "results": results}, f, indent=2)
    print("=" * 60)
    for bench, m in results.items():
        line = f"  {bench:22s} tree={m['tree']['mean_alpha']:.4f}"
        if "baseline_chain" in m:
            line += f" chain={m['baseline_chain']['mean_alpha']:.4f}"
        print(line)
    print(f"[GDN-EVAL] saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
