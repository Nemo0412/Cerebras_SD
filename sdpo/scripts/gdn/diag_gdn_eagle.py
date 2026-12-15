"""Why is decode alpha (~0.3) so far below teacher-forced top-1 agreement (~0.87)?

A. Eval path == training path: prefill + random-size commits (fused-recurrent kernels)
   vs one full forward (chunk kernels), for the target logits z and the draft root.
B. Per-depth draft quality on three kinds of sequences:
     data    = val80 (target regen at T=0.7 / top-p 0.9, what training saw)
     gen_t1  = target's own T=1 continuations of eval prompts (what the T=1 eval decodes)
     gen_t0  = target's own greedy continuations (what a greedy eval decodes)
   depth 1         : teacher-forced slot (real feature), what eval depth 1 sees
   depth 2 own     : draft's own hidden as the feature (what eval depth 2 sees today)
   depth 2 real    : real feature (= teacher forcing, what --depth2-real gives)
   depth 3 own     : two own-hidden steps
   For each: top-1 agreement with target argmax, E[p_T1(draft argmax)] (= per-depth
   accept prob of a chain at T=1 with EAGLE verify), E[p_T1 mass on draft top-4],
   E[max p_T1] (ceiling for any single candidate), E[sum min(p, q)].
Writes one JSON; the eval variants run separately (gdn_eagle_diag.slurm).
"""
import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from data_gdn import PROMPT_TEMPLATE, encode_pair  # noqa: E402
from gdn_eagle_model import GdnEagleModel  # noqa: E402
from gdn_lm import state_index  # noqa: E402

KEYS = ("top1", "p_at_argmax", "p_top4", "p_max", "minpq")


class Acc:
    def __init__(self):
        self.s = {}

    def add(self, name, p, q, tgt_arg):
        a = q.argmax(-1)
        vals = {"top1": (a == tgt_arg).float(),
                "p_at_argmax": p.gather(-1, a[:, None])[:, 0],
                "p_top4": p.gather(-1, q.topk(4, -1).indices).sum(-1),
                "p_max": p.max(-1).values,
                "minpq": torch.minimum(p, q).sum(-1)}
        d = self.s.setdefault(name, {k: 0.0 for k in KEYS} | {"n": 0})
        for k in KEYS:
            d[k] += vals[k].sum().item()
        d["n"] += int(a.numel())

    def summary(self):
        return {name: {k: d[k] / max(d["n"], 1) for k in KEYS} | {"n": d["n"]}
                for name, d in self.s.items()}


@torch.no_grad()
def seq_stats(model, ids, sup, acc, chk):
    """ids [1, L]; sup[i] = 1 if token i is supervised (assistant / generated)."""
    d = model.draft_model
    L = ids.size(1)
    hid, aux, _ = model.target_features(ids)
    tgt = model.target_model.logits(hid)[0]                     # row i -> x_{i+1}
    dz = model.aligned(d, model.draft_tf(ids, aux))[0]          # row i -> x_{i+1}
    p_all = torch.softmax(tgt, -1)
    arg = tgt.argmax(-1)
    rows1 = [i for i in range(1, L - 1) if sup[i + 1]]
    if not rows1:
        return
    r = torch.tensor(rows1, device=ids.device)
    acc.add("depth1 (real feature)", p_all[r], torch.softmax(dz[r], -1), arg[r])

    emb = d.embed(ids)[0]                                       # [L, H]
    feat = d.feature(aux)[0]                                    # [L, H]
    state, P, Q2o, Q2r, Q3o, A2, A3, P3, seq_err = None, [], [], [], [], [], [], [], 0.0
    for t in range(L - 1):                                      # slot t: (x_{t+1}, aux_t) -> x_{t+2}
        h, state = d.step(emb[None, t + 1:t + 2], feat[None, t:t + 1], state, True)
        if t + 1 < L:
            seq_err = max(seq_err, (torch.softmax(d.logits(h[:, 0])[0], -1)
                                    - torch.softmax(dz[t + 1], -1)).abs().max().item())
        if t + 3 >= L or not sup[t + 3]:
            continue
        # depth 2 own: (x_{t+2}, own h_t) from state after slot t -> x_{t+3} (target row t+2)
        h2, st2 = d.step(emb[None, t + 2:t + 3], h, state, True)
        Q2o.append(d.logits(h2[:, 0])[0])
        Q2r.append(dz[t + 2])
        P.append(p_all[t + 2])
        A2.append(arg[t + 2])
        if t + 4 < L and sup[t + 4]:
            h3, _ = d.step(emb[None, t + 3:t + 4], h2, st2, True)
            Q3o.append(d.logits(h3[:, 0])[0])
            P3.append(p_all[t + 3])
            A3.append(arg[t + 3])
    chk["draft_seq_vs_chunk_maxabs_prob"] = max(chk.get("draft_seq_vs_chunk_maxabs_prob", 0.0), seq_err)
    if P:
        Pm, Am = torch.stack(P), torch.stack(A2)
        acc.add("depth2 own hidden (eval today)", Pm, torch.softmax(torch.stack(Q2o), -1), Am)
        acc.add("depth2 real feature (--depth2-real)", Pm, torch.softmax(torch.stack(Q2r), -1), Am)
    if P3:
        acc.add("depth3 own hidden", torch.stack(P3), torch.softmax(torch.stack(Q3o), -1),
                torch.stack(A3))


@torch.no_grad()
def check_incremental(model, ids, rng, chk):
    """prefill + random commits (fused kernels) vs one full forward (chunk kernels)."""
    d = model.draft_model
    L = ids.size(1)
    hid, aux, _ = model.target_features(ids)
    tgt = model.target_model.logits(hid)[0]
    dz = model.aligned(d, model.draft_tf(ids, aux))[0]
    n = min(max(8, L // 3), L - 2)
    c = model.prefill(ids[:, :n])
    zs, ds, rz, rd = [], [], [], []
    while True:
        zs.append(c["z"])
        rz.append(tgt[n - 1])
        ds.append(c["droot"])
        rd.append(dz[n - 1])
        if n >= L:
            break
        k = min(rng.randint(1, 5), L - n)
        c = model.commit(c, ids[0, n:n + k].tolist())
        n += k
    for name, a, b in (("target_z", zs, rz), ("draft_root", ds, rd)):
        a, b = torch.stack(a), torch.stack(b)
        pa, pb = torch.softmax(a, -1), torch.softmax(b, -1)
        e = chk.setdefault(name, {"argmax_agree": 0.0, "max_tv": 0.0, "mean_tv": 0.0, "n": 0})
        tv = 0.5 * (pa - pb).abs().sum(-1)
        e["argmax_agree"] += (a.argmax(-1) == b.argmax(-1)).float().sum().item()
        e["mean_tv"] += tv.sum().item()
        e["max_tv"] = max(e["max_tv"], tv.max().item())
        e["n"] += a.size(0)


@torch.no_grad()
def generate(model, prompt, n, T, gen, eos, dev):
    out = model.target_model(torch.tensor([prompt], device=dev), want_state=True)
    st, seq = out["states"], list(prompt)
    z = model.target_model.logits(out["hidden"][:, -1])[0]
    for _ in range(n):
        y = int(z.argmax()) if T <= 0 else int(torch.multinomial(torch.softmax(z / T, -1), 1,
                                                                    generator=gen))
        seq.append(y)
        if y == eos:
            break
        out = model.target_model(torch.tensor([[y]], device=dev), states=st, want_state=True)
        st = out["states"]
        z = model.target_model.logits(out["hidden"][:, -1])[0]
    return seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model-path", required=True)
    ap.add_argument("--draft-model-path", required=True)
    ap.add_argument("--val", required=True, help="split/val80.jsonl")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--benches", default="mt_bench,gsm8k")
    ap.add_argument("--n-val", type=int, default=40)
    ap.add_argument("--n-prompts", type=int, default=20, help="per bench, per generation mode")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--gen-tokens", type=int, default=256)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tokenizer", default="", help="default: the base model dir")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()
    dev = torch.device(args.device)
    t0 = time.time()
    model = GdnEagleModel(args.base_model_path, args.draft_model_path, dtype=getattr(torch, args.dtype))
    model.to(dev).eval()
    model.target_model.restore_fp32_gates()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.base_model_path)
    rng = random.Random(0)
    gen = torch.Generator(device=dev)
    gen.manual_seed(0)
    res = {"draft": args.draft_model_path, "check": {}, "stats": {}}

    # ---- data: val80 ----
    acc, chk = Acc(), res["check"]
    n = 0
    for line in open(args.val):
        cv = json.loads(line)["conversations"]
        if len(cv) < 2:
            continue
        ids, mask = encode_pair(tok, cv[0]["value"], cv[1]["value"].strip(), cv[1].get("finish") == "eos")
        if ids is None or sum(mask[:args.max_len]) < 16:
            continue
        ids_t = torch.tensor([ids[:args.max_len]], device=dev)
        seq_stats(model, ids_t, mask[:args.max_len], acc, chk)
        if n < 10:
            check_incremental(model, ids_t, rng, chk)
        n += 1
        if n >= args.n_val:
            break
    res["stats"]["data (val80, T=0.7 regen)"] = acc.summary()
    for k in ("target_z", "draft_root"):
        e = chk[k]
        e["argmax_agree"] /= e["n"]
        e["mean_tv"] /= e["n"]
    print(f"[diag] val done ({n} seqs, {time.time() - t0:.0f}s)", flush=True)

    # ---- target's own continuations of eval prompts ----
    prompts = []
    for b in args.benches.split(","):
        with open(os.path.join(args.data_dir, b, "question.jsonl")) as f:
            qs = [json.loads(x) for x in f if x.strip()][:args.n_prompts]
        prompts += [tok(PROMPT_TEMPLATE.format(q=q["turns"][0] if "turns" in q else q.get("prompt", "")))
                    .input_ids for q in qs]
    samples = {}
    for T, name in ((1.0, "gen_t1 (target T=1 continuations of eval prompts)"),
                    (0.0, "gen_t0 (target greedy continuations of eval prompts)")):
        acc = Acc()
        samples[name] = []
        for p in prompts:
            seq = generate(model, p, args.gen_tokens, T, gen, tok.eos_token_id, dev)
            sup = [0] * len(p) + [1] * (len(seq) - len(p))
            seq_stats(model, torch.tensor([seq], device=dev), sup, acc, chk)
            if len(samples[name]) < 2:
                samples[name].append(tok.decode(seq[len(p):]))
        res["stats"][name] = acc.summary()
        print(f"[diag] {name} done ({time.time() - t0:.0f}s)", flush=True)
    res["samples"] = samples

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(res, f, indent=2)
    print("=" * 100)
    print("check:", json.dumps(res["check"], indent=1))
    for src, st in res["stats"].items():
        print(f"\n## {src}")
        print(f"  {'':40s} " + " ".join(f"{k:>12s}" for k in KEYS) + f" {'n':>7s}")
        for name, v in st.items():
            print(f"  {name:40s} " + " ".join(f"{v[k]:12.3f}" for k in KEYS) + f" {v['n']:7d}")
    print(f"\n[diag] saved {args.output} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
