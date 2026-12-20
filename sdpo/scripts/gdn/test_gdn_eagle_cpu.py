"""CPU tests for the GDN target + GDN EAGLE draft (tiny random models, naive
delta rule). Run from the repo root:  python sdpo/scripts/gdn/test_gdn_eagle_cpu.py

Checks
  1  recurrent state: split / token-by-token forwards == one full forward
  2  draft_contexts == the teacher-forced draft pass (aligned rows)
  3  expand_topk_tree path scores == a fresh per-path stepping loop
  4  target path verify == full forward on prefix + path
  5  prefill + commit carry == prefill of the whole sequence
  6  dpal_loss (one-hot p, la, T=1, rho=alpha) == dpace_loss
  7  dpal_loss value and gradient == brute-force detached-window weights
  8  forward() runs and backprops for tf_kl / dpace / dpal / gto; GTO reward 0 vs itself
  9  eval decode: greedy == target greedy; sampled 2-token output ~ target sampling (RSD lossless)
"""

import itertools
import json
import math
import os
import random
import sys
import tempfile
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.environ["GDN_BACKEND"] = "naive"

from gdn_eagle_model import GdnEagleModel  # noqa: E402
from gdn_lm import GdnLM, state_cat, state_index  # noqa: E402
from small_lm_tree_v2_model import _position_window_weights, dpace_loss, dpal_loss  # noqa: E402
import eval_gdn_eagle_tree as ev  # noqa: E402

torch.manual_seed(0)
random.seed(0)
FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def close(a, b, tol=1e-4):
    return (a - b).abs().max().item() <= tol * max(1.0, b.abs().max().item())


def make_target(vocab=101, layers=4):
    cfg = {"hidden_size": 64, "num_heads": 2, "head_dim": 32, "expand_v": 1, "conv_size": 4,
           "num_hidden_layers": layers, "vocab_size": vocab, "hidden_ratio": 4, "norm_eps": 1e-6,
           "use_short_conv": True, "use_gate": True, "attn": None}
    m = GdnLM(cfg)
    for name, prm in m.named_parameters():
        if prm.dim() >= 2:
            torch.nn.init.normal_(prm, std=0.3 if "embeddings" in name or "lm_head" in name else 0.08)
    d = tempfile.mkdtemp(prefix="gdn_tiny_")
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(cfg, f)
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in m.state_dict().items()}, os.path.join(d, "model.safetensors"))
    return d


def test_recurrence(tpath):
    m = GdnLM.from_pretrained(tpath, torch.float32)
    ids = torch.randint(0, 101, (2, 23))
    full = m.logits(m(ids)["hidden"])
    a = m(ids[:, :9], want_state=True)
    b = m(ids[:, 9:], states=a["states"], want_state=True)
    split = torch.cat([m.logits(a["hidden"]), m.logits(b["hidden"])], 1)
    check("1a split forward == full", close(split, full))
    st, outs = None, []
    for t in range(ids.size(1)):
        o = m(ids[:, t:t + 1], states=st, want_state=True)
        st = o["states"]
        outs.append(m.logits(o["hidden"]))
    check("1b token-by-token == full", close(torch.cat(outs, 1), full))
    # gathered rows keep their own state
    st_sw = state_index(a["states"], torch.tensor([1, 0]))
    sw = m.logits(m(ids[[1, 0], 9:], states=st_sw)["hidden"])
    check("1c state_index row swap", close(sw, split[[1, 0], 9:]))


def test_draft_and_verify(model):
    d = model.draft_model
    ids = torch.randint(0, 101, (2, 20))
    with torch.no_grad():
        _, aux, _ = model.target_features(ids)
        dz = model.aligned(d, model.draft_tf(ids, aux))
        rows = [5, 6, 7, 8]
        st, hid, lg = model.draft_contexts(d, ids, aux, 1, rows)
    check("2 draft_contexts == teacher-forced rows", close(lg, dz[1, rows]))

    top_k = [3, 2, 2]
    with torch.no_grad():
        nodes, sc = model.expand_topk_tree(d, st, hid, lg, top_k)
        from gdn_eagle_model import tree_paths
        paths = tree_paths(top_k)
        worst = 0.0
        for c in range(len(rows)):
            for pi in range(paths.size(0)):
                toks = nodes[c, paths[pi]].tolist()
                s_state, s_hid = [{"h": st[0]["h"][c:c + 1], "conv": tuple(x[c:c + 1] for x in st[0]["conv"])}], hid[c:c + 1]
                logits, score = lg[c], 0.0
                for t in toks:
                    score += F.log_softmax(logits, -1)[t].item()
                    h, s_state = d.step(d.embed(torch.tensor([[t]])), s_hid.unsqueeze(1), s_state, True)
                    s_hid = h[:, 0]
                    logits = d.logits(s_hid)[0]
                worst = max(worst, abs(score - sc[c, pi].item()))
    check("3 expand_topk_tree scores == per-path loop", worst < 1e-4, f"(max err {worst:.2e})")

    # 4: target path verify from committed state == full forward
    with torch.no_grad():
        pre = torch.randint(0, 101, (1, 11))
        out = model.target_model(pre, want_state=True)
        paths_tok = torch.randint(0, 101, (3, 4))
        states = state_index(out["states"], torch.zeros(3, dtype=torch.long))
        pl = model.target_path_logits(states, paths_tok)
        ref = torch.stack([model.target_model.logits(model.target_model(
            torch.cat([pre, paths_tok[i:i + 1]], 1))["hidden"])[0, 11:] for i in range(3)])
    check("4 target path verify == full forward", close(pl, ref))

    # 5: carry
    with torch.no_grad():
        seq = torch.randint(0, 101, (1, 17))
        c = model.prefill(seq[:, :9])
        c = model.commit(c, seq[0, 9:13].tolist())
        c = model.commit(c, seq[0, 13:].tolist())
        r = model.prefill(seq)
    ok = all(close(c[k], r[k]) for k in ("z", "f", "dh", "droot"))
    ok = ok and close(c["tst"][0]["h"], r["tst"][0]["h"]) and close(c["dst"][0]["h"], r["dst"][0]["h"])
    check("5 prefill+commit carry == prefill(full)", ok)


def test_losses():
    B, L, V, gamma = 2, 30, 13, 5
    dz = torch.randn(B, L, V, requires_grad=True)
    tz = torch.randn(B, L, V) * 2
    lm = (torch.rand(B, L) > 0.25).long()
    lm[:, :2] = 0
    alpha = 0.4
    # 6: one-hot target on its argmax
    onehot = torch.full_like(tz, -1e4).scatter(-1, tz.argmax(-1, keepdim=True), 0.0)
    l_pace = dpace_loss(dz, tz, torch.nn.Identity(), torch.nn.Identity(), lm, gamma, alpha)
    l_pal, _ = dpal_loss(dz, onehot, lm, gamma, rho=alpha, local="la", temperature=1.0)
    check("6 dpal(one-hot, la) == dpace", abs(l_pace.item() - l_pal.item()) < 1e-5,
          f"({l_pace.item():.6f} vs {l_pal.item():.6f})")
    # 7: brute force
    for local in ("kl", "la", "renyi", "ce"):
        dz.grad = None
        labels = torch.randint(0, V, (B, L))
        loss, _ = dpal_loss(dz, tz, lm, gamma, rho=0.3, local=local, temperature=0.7, labels=labels)
        loss.backward()
        g1 = dz.grad.clone()
        dz.grad = None
        T = 0.7
        lq = F.log_softmax(dz[:, :-1] / T, -1)
        lp = F.log_softmax(tz[:, :-1] / T, -1)
        p, q = lp.exp(), lq.exp()
        al = torch.minimum(p, q).sum(-1)
        ell = {"kl": (p * (lp - lq)).sum(-1), "la": -torch.log(al),
               "renyi": -2 * torch.log(torch.exp(0.5 * (lp + lq)).sum(-1)),
               "ce": -lq.gather(-1, labels[:, 1:].unsqueeze(-1)).squeeze(-1)}[local]
        mask = lm[:, 1:].bool()
        s = torch.where(mask, 0.3 + 0.7 * al.detach(), torch.ones_like(al))
        W = torch.zeros(B, L - 1)
        for b in range(B):                      # brute force over blocks
            for st in range(L - 1):
                if not mask[b, st]:
                    continue
                prod = 1.0
                pre = []                        # (position, running product)
                for j in range(gamma):
                    t = st + j
                    if t >= L - 1:
                        break
                    if mask[b, t]:              # unsupervised rows inside a block are skipped
                        prod *= s[b, t].item()
                        pre.append((t, prod))
                for j, (t, _) in enumerate(pre):
                    W[b, t] += sum(v for _, v in pre[j:])
        ref = (ell * W * mask).sum() / mask.sum()
        ref.backward()
        ok = abs(ref.item() - loss.item()) < 1e-4 * max(1, abs(ref.item())) and close(g1, dz.grad, 1e-4)
        check(f"7 dpal[{local}] value+grad == brute force", ok, f"({loss.item():.5f} vs {ref.item():.5f})")
    w2 = _position_window_weights(torch.ones(1, 4), torch.ones(1, 4, dtype=torch.bool), 3)
    check("7b window weights all-ones", w2.tolist() == [[3.0, 5.0, 5.0, 3.0]], str(w2.tolist()))


def test_forward(model):
    ids = torch.randint(0, 101, (2, 40))
    am = torch.ones_like(ids)
    lm = torch.ones_like(ids)
    lm[:, :5] = 0
    lm[1, 30:] = 0
    model.init_ref_draft("scratch", torch.float32)
    model.train()
    for mode in ("tf_kl", "dpace", "dpal", "gto"):
        model.draft_model.zero_grad()
        loss, _, m = model(ids, am, lm, mode=mode, gamma=4, path_topk=0)
        loss.backward()
        g = sum(p.grad.abs().sum().item() for p in model.draft_model.parameters() if p.grad is not None)
        ok = math.isfinite(loss.item()) and g > 0
        extra = f"loss={loss.item():.4f} tf_al={m['eal_mean']:.3f}"
        if mode == "gto":
            ok = ok and m.get("gto_reward", 0.0) == 0.0
            extra += f" gto_reward={m.get('gto_reward')}"
        check(f"8 forward[{mode}]", ok, extra)
    model.eval()


def test_eval(model):
    args = SimpleNamespace(temperature=0.0, budget=128, max_new_tokens=12)
    prompt = torch.randint(3, 7, (1, 6))[0].tolist()
    rows, _, _ = ev.decode_batch(model, [prompt], args, [2, 2, 1], 2, set(), seed=0)
    with torch.no_grad():
        seq = list(prompt)
        for _ in range(len(rows[0]["output_ids"])):
            z = model.target_model.logits(model.target_model(torch.tensor([seq]))["hidden"][:, -1])
            seq.append(int(z.argmax()))
    check("9a greedy tree decode == target greedy", rows[0]["output_ids"] == seq[len(prompt):],
          f"(rounds {rows[0]['rounds']}, accepted {rows[0]['acc']})")
    args_r = SimpleNamespace(temperature=0.0, budget=128, max_new_tokens=12, depth2_real=True)
    rows_r, _, _ = ev.decode_batch(model, [prompt], args_r, [2, 2, 1], 2, set(), seed=0)
    with torch.no_grad():
        seq_r = list(prompt)
        for _ in range(len(rows_r[0]["output_ids"])):
            z = model.target_model.logits(model.target_model(torch.tensor([seq_r]))["hidden"][:, -1])
            seq_r.append(int(z.argmax()))
    check("9a' greedy decode with depth2_real == target greedy",
          rows_r[0]["output_ids"] == seq_r[len(prompt):] and len(seq_r) - len(prompt) >= 12,
          f"(rounds {rows_r[0]['rounds']}, accepted {rows_r[0]['acc']})")

    # 10: depth2_real -> depth-2 draft dists == teacher-forced draft on prompt + [y]
    d = model.draft_model
    with torch.no_grad():
        ids = torch.tensor([prompt])
        c = model.prefill(ids)
        real = d.feature(c["f"])[:, 0]
        tr = ev.build_tree(model, c["dst"], c["dh"], c["droot"].unsqueeze(0), 1.0, [2, 2, 1], 128,
                           torch.Generator(), "argmax", real)
        worst = 0.0
        for j, y in enumerate(tr.tok[0, :2].tolist()):
            ext = torch.tensor([prompt + [y]])
            _, aux, _ = model.target_features(ext)
            dz = model.aligned(d, model.draft_tf(ext, aux))
            ref = torch.softmax(dz[0, len(prompt)], -1)
            worst = max(worst, (tr.child_q[1][0, j] - ref).abs().max().item())
    check("10 depth2_real depth-2 dists == teacher-forced slot", worst < 1e-5, f"(max err {worst:.2e})")

    V = model.target_model.config["vocab_size"]
    T = 0.8
    with torch.no_grad():
        p1 = torch.softmax(model.target_model.logits(
            model.target_model(torch.tensor([prompt]))["hidden"][:, -1])[0] / T, -1)
        ctx = torch.tensor([[*prompt, y] for y in range(V)])
        p2 = torch.softmax(model.target_model.logits(model.target_model(ctx)["hidden"][:, -1]) / T, -1)
    joint = (p1.unsqueeze(1) * p2).flatten()
    n_rep, per = 60, 50
    n = n_rep * per
    # TV of an n-sample empirical joint drawn from the true joint itself (noise floor)
    sim = torch.multinomial(joint, n, replacement=True)
    tv0 = 0.5 * (torch.bincount(sim, minlength=V * V).float() / n - joint).abs().sum().item()
    cases = [("sample", "rsd", 0), ("sample", "rsd", 2), ("sample", "eagle", 2),
             ("argmax", "eagle", 2), ("argmax", "eagle", 0), ("argmax", "eagle", -2)]
    for draft_mode, verify_mode, path_topk in cases:
        real = path_topk < 0          # -2 = path_topk 2 with depth2_real
        path_topk = abs(path_topk)
        args = SimpleNamespace(temperature=T, budget=128, max_new_tokens=2,
                               draft_mode=draft_mode, verify_mode=verify_mode, depth2_real=real)
        counts = {}
        for rep in range(n_rep):
            rows, _, _ = ev.decode_batch(model, [prompt] * per, args, [3, 2, 1], path_topk,
                                         set(), seed=rep)
            for r in rows:
                k = tuple(r["output_ids"][:2])
                counts[k] = counts.get(k, 0) + 1
        emp = torch.zeros(V * V)
        for (a, b), c in counts.items():
            emp[a * V + b] = c / n
        tv = 0.5 * (emp - joint).abs().sum().item()
        detail = f"(TV {tv:.4f}, sampling-noise TV {tv0:.4f}, n={n})"
        if (draft_mode, verify_mode, path_topk) == ("sample", "rsd", 2):
            print(f"[INFO] 9c sample+rsd path_topk=2 vs target {detail} (pruning a sampled tree "
                  "by draft score biases RSD's residual, which assumes candidates ~ q; the old Llama/gpt-oss protocol)", flush=True)
        else:
            check(f"9b {draft_mode}+{verify_mode} path_topk={path_topk}"
                  f"{' depth2_real' if real else ''} output ~ target (lossless)",
                  tv < tv0 * 1.3 + 0.01, detail)


def main():
    tpath = make_target()
    test_recurrence(tpath)
    model = GdnEagleModel(tpath, "scratch", dtype=torch.float32, gamma=4, top_k_per_depth=[2, 2, 1, 1])
    with torch.no_grad():   # make the draft nontrivial
        for prm in model.draft_model.parameters():
            if prm.dim() >= 2:
                prm.normal_(std=0.15)
    test_draft_and_verify(model)
    test_losses()
    test_forward(model)
    # eval MC on a small vocab so the 2-token joint is estimable
    small = GdnEagleModel(make_target(vocab=9, layers=2), "scratch", dtype=torch.float32,
                          gamma=3, top_k_per_depth=[3, 2, 1])
    with torch.no_grad():
        for prm in small.draft_model.parameters():
            if prm.dim() >= 2:
                prm.normal_(std=0.3)
    small.eval()
    test_eval(small)
    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}", flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
