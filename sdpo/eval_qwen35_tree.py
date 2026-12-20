"""Tree speculative-decoding eval: standalone Qwen3.5 draft (e.g. 0.8B) for a
Qwen3.5 target (e.g. 9B). Both are Gated DeltaNet + gated-attention hybrids.

Same protocol as eval_gdn_eagle_tree.py (whose tree pruning and verify it reuses):
argmax top-k tree (default 4,3,2,1,1,1,1), budget 128, union of the path_topk
best root-to-leaf paths, EAGLE verify at --temperature (0 = greedy: accept iff
token == target argmax). alpha = accepted draft tokens per round.

State (qwen35_pair.HybridLM), following SpecLA: each model keeps a committed
HybridCache per batch of prompts plus a "pending" chain of tokens it has not run
yet (delayed update). Per round:
  draft:  tree_step over its pending chain (-> root distribution), then one
          tree_step per depth; every node sees the committed state + its
          ancestors only (tree-masked GDN, tree-masked attention);
  target: one tree_step over [pending correction token] + the kept draft nodes
          (union of the path_topk best paths), i.e. tree-masked verification;
  commit: each model gathers the factors of its accepted root-to-node path
          (commit_tree, no recomputation). The correction (and, for the draft,
          an accepted node it never ran) becomes the next pending chain.

Prompts: the tokenizer's chat template for the first user turn, thinking off
(--thinking to keep it), unless --no-chat-template.
"""

import argparse
import json
import os
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_gdn_eagle_tree import (Tree, _sync, al_stats, first_turn, kept_union,  # noqa: E402
                                 load_questions, verify_walk)
from qwen35_pair import HybridLM, cache_cap, load_qwen35  # noqa: E402


@torch.inference_mode()
def build_tree(draft, dcache, pend, T, top_k, budget, gen, draft_mode="argmax"):
    """Draft tree for B prompts (node layout of eval_gdn_eagle_tree.build_tree).
    pend[b]: tokens row b's draft has not run yet (>= 1). Returns (tree, draft
    TreeBuf, Pw, last_pending [B], fed): buffer slot of tree node n is Pw + n for
    n < fed (nodes the draft ran); last_pending[b] is the slot of b's last pending token."""
    dev = draft.device
    B = len(pend)
    Pw = max(len(p) for p in pend)
    ptok = torch.zeros(B, Pw, dtype=torch.long, device=dev)
    ppar = torch.full((B, Pw), -1, dtype=torch.long, device=dev)
    pval = torch.zeros(B, Pw, dtype=torch.bool, device=dev)
    for b, p in enumerate(pend):
        ptok[b, :len(p)] = torch.tensor(p, device=dev)
        ppar[b, 1:len(p)] = torch.arange(len(p) - 1, device=dev)
        pval[b, :len(p)] = True
    dbuf = draft.new_tree(B)
    lg = draft.tree_step(dcache, dbuf, ptok, ppar, pval)
    last_p = torch.tensor([len(p) - 1 for p in pend], device=dev)
    drf_root = lg[torch.arange(B, device=dev), last_p].float()
    V = drf_root.shape[-1]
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
    fed = 0
    for dd in range(1, gamma):
        n_in = toks[-1].size(1)
        ids = range(tr.depth_starts[-1], tr.depth_starts[-1] + n_in)
        par = torch.tensor([[-1 if parents[j] < 0 else Pw + parents[j] for j in ids]] * B,
                           device=dev)
        par = torch.where(par < 0, last_p[:, None], par)
        pred = draft.tree_step(dcache, dbuf, toks[-1], par).float()      # [B, n_in, V]
        fed = tr.depth_starts[-1] + n_in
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
    return tr, dbuf, Pw, last_p, fed


@torch.inference_mode()
def decode_batch(pair, prompts, args, top_k, path_topk, eos_ids, seed):
    tgt, drf = pair.target, pair.draft
    dev = tgt.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    rng = random.Random(seed)
    T = float(args.temperature)
    if min(len(p) for p in prompts) < 2:
        raise ValueError("prompts need >= 2 tokens")
    cap = cache_cap([len(p) for p in prompts], args.max_new_tokens, len(top_k))
    tc = tgt.new_cache(len(prompts), cap)
    dc = drf.new_cache(len(prompts), cap)
    tgt.commit(tc, [p[:-1] for p in prompts])
    drf.commit(dc, [p[:-1] for p in prompts])
    troot = [p[-1] for p in prompts]          # target pending (always one token)
    dpend = [[p[-1]] for p in prompts]        # draft pending chain
    rows = [{"ids": list(p), "plen": len(p), "new": 0, "rounds": 0, "acc": 0, "al": [],
             "done": False} for p in prompts]
    act = list(range(len(prompts)))
    t_draft = t_target = 0.0
    while act:
        B = len(act)
        t0 = time.time()
        tr, dbuf, Pw, last_p, fed = build_tree(drf, dc, dpend, T, top_k, args.budget, gen,
                                               getattr(args, "draft_mode", "argmax"))
        tok_cpu, sc_cpu = tr.tok.tolist(), tr.score.tolist()
        _sync(dev)
        t1 = time.time()

        unions = [kept_union(tr.parents[b], sc_cpu[b], path_topk) for b in range(B)]
        Nt = 1 + max(len(u) for u in unions)
        ttok = torch.zeros(B, Nt, dtype=torch.long, device=dev)
        tpar = torch.full((B, Nt), -1, dtype=torch.long, device=dev)
        tval = torch.zeros(B, Nt, dtype=torch.bool, device=dev)
        slot = []
        for b in range(B):
            sl = {n: 1 + j for j, n in enumerate(unions[b])}
            slot.append(sl)
            ttok[b, 0] = troot[b]
            tval[b, :1 + len(unions[b])] = True
            for n, j in sl.items():
                ttok[b, j] = tok_cpu[b][n]
                pn = tr.parents[b][n]
                tpar[b, j] = 0 if pn < 0 else sl[pn]
        tbuf = tgt.new_tree(B)
        tl = tgt.tree_step(tc, tbuf, ttok, tpar, tval)                  # [B, Nt, V]
        _sync(dev)
        t2 = time.time()

        keep, t_last, d_last = [], [], []
        new_troot, new_dpend = [], []
        for b, ri in enumerate(act):
            r = rows[ri]
            par_b = tr.parents[b]
            kids = {}
            for n in unions[b]:
                kids.setdefault(par_b[n], []).append(n)

            def q_of(n, b=b):
                dep = -1 if n < 0 else tr.depths[n]
                if dep < 0:
                    return tr.child_q[0][b].float()
                return tr.child_q[dep + 1][b, n - tr.depth_starts[dep]].float()

            p_nodes = {n: tl[b, j] for n, j in slot[b].items()}
            path, corr = verify_walk(tl[b, 0], p_nodes, lambda n: kids.get(n, []), q_of,
                                     tok_cpu[b], tr.rank[b], T, rng, gen,
                                     getattr(args, "verify_mode", "eagle"))
            new = [tok_cpu[b][n] for n in path] + [corr]
            r["ids"].extend(new)
            r["new"] += len(new)
            r["rounds"] += 1
            r["acc"] += len(path)
            r["al"].append(len(path))
            t_last.append(slot[b][path[-1]] if path else 0)
            ran = [n for n in path if n < fed]
            d_last.append(Pw + ran[-1] if ran else int(last_p[b]))
            if r["new"] >= args.max_new_tokens or any(t in eos_ids for t in new):
                r["done"] = True
            else:
                keep.append(b)
                new_troot.append(corr)
                new_dpend.append([tok_cpu[b][n] for n in path[len(ran):]] + [corr])
        if keep:
            tgt.commit_tree(tc, tbuf, torch.tensor(t_last, device=dev))
            drf.commit_tree(dc, dbuf, torch.tensor(d_last, device=dev))
            if len(keep) < B:
                idx = torch.tensor(keep, device=dev)
                tc, dc = tc.select(idx), dc.select(idx)
        troot, dpend = new_troot, new_dpend
        act = [act[b] for b in keep]
        _sync(dev)
        t3 = time.time()
        t_draft += t1 - t0
        t_target += t3 - t1
    for r in rows:
        r["output_ids"] = r["ids"][r["plen"]:]
    return rows, t_draft, t_target


def run_bench(pair, tok, prompts, args, top_k, path_topk, eos_ids, label):
    agg = {"rounds": 0, "acc": 0, "new": 0}
    all_al, t_d, t_t = [], 0.0, 0.0
    t_start = time.time()
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    batches = [order[i:i + args.batch_size] for i in range(0, len(order), args.batch_size)]
    done_n = 0
    for batch in batches:
        rows, td, tt = decode_batch(pair, [prompts[i] for i in batch], args, top_k, path_topk,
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
            "batch_size": args.batch_size, **al_stats(all_al), "accept_lengths": all_al}


def build_prompts(tok, qs, args):
    out = []
    for q in qs:
        turn = first_turn(q)
        if args.no_chat_template:
            out.append(tok(turn).input_ids)
            continue
        text = tok.apply_chat_template([{"role": "user", "content": turn}], tokenize=False,
                                       add_generation_prompt=True,
                                       enable_thinking=bool(args.thinking))
        out.append(tok(text, add_special_tokens=False).input_ids)
    return out


def eos_set(tok):
    ids = {tok.eos_token_id}
    for t in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id:
            ids.add(i)
    return {i for i in ids if i is not None}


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
    ap.add_argument("--no-chat-template", action="store_true")
    ap.add_argument("--thinking", action="store_true", help="keep Qwen3.5 thinking on")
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

    print(f"[Q35-EVAL] target={args.base_model_path} draft={args.draft_model_path}", flush=True)
    pair = SimpleNamespace(target=HybridLM(load_qwen35(args.base_model_path, dtype, args.device)),
                           draft=HybridLM(load_qwen35(args.draft_model_path, dtype, args.device)))
    for m in (pair.target, pair.draft):
        for p in m.hf.parameters():
            p.requires_grad_(False)
    print(f"[Q35-EVAL] tree top_k={top_k} budget={args.budget} path_topk={args.path_topk} "
          f"T={args.temperature} draft={args.draft_mode} verify={args.verify_mode} "
          f"batch={args.batch_size} thinking={args.thinking}", flush=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.base_model_path)
    eos_ids = eos_set(tok)
    print(f"[Q35-EVAL] eos_ids={sorted(eos_ids)}", flush=True)

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"{args.tag}.json")
    results = {}
    if os.path.isfile(out_path):
        with open(out_path) as f:
            results = json.load(f).get("results", {})
    for bench in [b.strip() for b in args.bench_name.split(",") if b.strip()]:
        need_chain = args.chain_baseline and "baseline_chain" not in results.get(bench, {})
        if bench in results and "tree" in results[bench] and not need_chain:
            print(f"[Q35-EVAL] {bench}: already done, skipping", flush=True)
            continue
        qs = load_questions(bench, args.data_dir)[:args.num_samples]
        if not qs:
            continue
        prompts = build_prompts(tok, qs, args)
        print(f"[Q35-EVAL] {bench}: {len(prompts)} prompts, prompt len mean "
              f"{np.mean([len(p) for p in prompts]):.0f} max {max(len(p) for p in prompts)}",
              flush=True)
        res = results.setdefault(bench, {})
        if "tree" not in res:
            res["tree"] = run_bench(pair, tok, prompts, args, top_k, args.path_topk, eos_ids,
                                    f"{bench}/tree")
            print(f"[Q35-EVAL] {bench}: tree alpha={res['tree']['mean_alpha']:.3f}", flush=True)
        if need_chain:
            res["baseline_chain"] = run_bench(pair, tok, prompts, args, [1] * len(top_k), 1,
                                              eos_ids, f"{bench}/chain")
            print(f"[Q35-EVAL] {bench}: chain alpha={res['baseline_chain']['mean_alpha']:.3f}",
                  flush=True)
        with open(out_path, "w") as f:
            json.dump({"tag": args.tag, "target": args.base_model_path,
                       "draft": args.draft_model_path,
                       "protocol": f"{args.draft_mode} tree"
                                   + (f" + path_topk {args.path_topk} union" if args.path_topk > 0 else " (full)")
                                   + f" + {args.verify_mode} verify, T={args.temperature}, "
                                   + ("thinking on" if args.thinking else "thinking off")
                                   + " (eval_qwen35_tree.py)",
                       "results": results}, f, indent=2)
    print("=" * 60)
    for bench, m in results.items():
        line = f"  {bench:22s} tree={m['tree']['mean_alpha']:.4f}"
        if "baseline_chain" in m:
            line += f" chain={m['baseline_chain']['mean_alpha']:.4f}"
        print(line)
    print(f"[Q35-EVAL] saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
