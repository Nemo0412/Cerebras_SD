"""GPU checks for the GDN pair on the real checkpoint (one GPU, ~15 min).

  A  our fla-backend GdnLM == naive backend (fp32, 96 tokens)
  B  our GdnLM == fla's own GatedDeltaNetForCausalLM (fp32), or, if fla's HF
     model does not load with this transformers, == fla.layers.GatedDeltaNet
     on layer 0 with the same weights
  C  bf16 split (state carry) == bf16 full forward, within bf16 noise of fp32
  D  NLL of the target on GSM8K reference answers (sanity: a working LM)
  E  data_gdn tokenization: prefix-match rate on ShareGPT prompts
  F  one forward+backward per training mode on 4 x 1024 tokens: time, peak memory
  G  regen smoke: 4 prompts x 48 new tokens (printed)
  H  eval smoke: random draft, 3 GSM8K prompts x 24 tokens, tree + chain
"""

import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import gdn_lm  # noqa: E402
from gdn_lm import GdnLM, resolve_path  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def rel(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp(min=1e-6)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="m-a-p/1.3B-100B-GatedDeltaNet-pure")
    ap.add_argument("--sharegpt", default="")
    ap.add_argument("--bench-dir", default="/scratch/yf3005/tmp/e3_eval/data")
    args = ap.parse_args()
    path = resolve_path(args.target)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    dev = torch.device("cuda")

    # ---- A / B (fp32) ----
    m32 = GdnLM.from_pretrained(path, torch.float32).to(dev).eval()
    m32.restore_fp32_gates()
    text = ("Natalia sold clips to 48 of her friends in April, and then she sold half as many "
            "clips in May. How many clips did Natalia sell altogether in April and May? "
            "Natalia sold 48/2 = 24 clips in May. Natalia sold 48+24 = 72 clips altogether.")
    ids = torch.tensor([tok(text).input_ids], device=dev)[:, :96]
    with torch.no_grad():
        z_fla = m32.logits(m32(ids)["hidden"])
        os.environ["GDN_BACKEND"] = "naive"
        z_nv = m32.logits(m32(ids)["hidden"])
        os.environ["GDN_BACKEND"] = "auto"
    check("A fla backend == naive (fp32)", rel(z_fla, z_nv) < 2e-3, f"(rel {rel(z_fla, z_nv):.2e})")

    try:
        from fla.models import GatedDeltaNetForCausalLM
        ref = GatedDeltaNetForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(dev).eval()
        with torch.no_grad():
            z_ref = ref(ids).logits.float()
        check("B GdnLM == fla GatedDeltaNetForCausalLM (fp32)", rel(z_fla, z_ref) < 5e-3,
              f"(rel {rel(z_fla, z_ref):.2e}, argmax agree "
              f"{(z_fla.argmax(-1) == z_ref.argmax(-1)).float().mean().item():.3f})")
        del ref
    except Exception as e:  # noqa: BLE001
        print(f"[INFO] fla HF model unavailable ({type(e).__name__}: {str(e)[:200]}); layer test instead")
        from fla.layers import GatedDeltaNet
        cfg = m32.config
        lay = GatedDeltaNet(hidden_size=cfg["hidden_size"], expand_v=cfg["expand_v"],
                            head_dim=cfg["head_dim"], num_heads=cfg["num_heads"], mode="chunk",
                            use_gate=True, use_short_conv=True, conv_size=cfg["conv_size"],
                            norm_eps=cfg["norm_eps"]).to(dev).float().eval()
        ours = m32.model.layers[0].attn
        sd = {k: v for k, v in ours.state_dict().items() if k != "D"}
        print("  fla layer load:", lay.load_state_dict(sd, strict=False))
        x = torch.randn(1, 96, cfg["hidden_size"], device=dev)
        with torch.no_grad():
            o_ref = lay(x)[0]
            o_ours = ours(x)[0]
        check("B GDN layer == fla.layers.GatedDeltaNet (fp32)", rel(o_ours, o_ref) < 5e-3,
              f"(rel {rel(o_ours, o_ref):.2e})")

    # ---- C / D (bf16) ----
    m = GdnLM.from_pretrained(path, torch.bfloat16).to(dev).eval()
    m.restore_fp32_gates()
    long_ids = torch.tensor([tok(text * 12).input_ids], device=dev)[:, :700]
    with torch.no_grad():
        full = m.logits(m(long_ids)["hidden"])
        a = m(long_ids[:, :333], want_state=True)
        b = m(long_ids[:, 333:], states=a["states"])
        split = torch.cat([m.logits(a["hidden"]), m.logits(b["hidden"])], 1)
        f32 = m32.logits(m32(long_ids)["hidden"])
    r_split, r_bf = rel(split, full), rel(full, f32)
    agree = (split.argmax(-1) == full.argmax(-1)).float().mean().item()
    check("C bf16 split == full", r_split < max(3 * r_bf, 2e-2) and agree > 0.97,
          f"(split rel {r_split:.2e}, bf16-vs-fp32 rel {r_bf:.2e}, argmax agree {agree:.3f})")
    qs = [json.loads(l) for l in open(os.path.join(args.bench_dir, "gsm8k", "question.jsonl"))][:20]
    nll, n = 0.0, 0
    with torch.no_grad():
        for q in qs:
            s = tok(f"Question: {q['turns'][0]}\nAnswer: {q.get('reference', [''])[0]}").input_ids
            x = torch.tensor([s], device=dev)
            lp = torch.log_softmax(m.logits(m(x)["hidden"])[0, :-1], -1)
            nll += -lp.gather(-1, x[0, 1:, None]).sum().item()
            n += x.size(1) - 1
    check("D GSM8K NLL / token < 3.0", nll / n < 3.0, f"({nll / n:.3f} nats, ppl {2.718 ** (nll / n):.1f})")
    del m32

    # ---- E ----
    if args.sharegpt and os.path.isfile(args.sharegpt):
        from data_gdn import encode_pair
        sys.path.insert(0, os.path.join(ROOT, "data"))
        from regen_gdn import load_prompts
        ps = load_prompts(args.sharegpt)[:300]
        ok = sum(encode_pair(tok, q[:2000], "Sure, here is an answer.", True)[0] is not None for _, q in ps)
        check("E encode_pair prefix match >= 95%", ok >= 0.95 * len(ps), f"({ok}/{len(ps)})")

    # ---- F ----
    from gdn_eagle_model import GdnEagleModel
    model = GdnEagleModel(path, "scratch", dtype=torch.bfloat16).to(dev)
    model.target_model.restore_fp32_gates()
    model.init_ref_draft("scratch", torch.bfloat16)
    model.ref_draft.to(dev)
    model.train()
    ids4 = torch.randint(10, 32000, (4, 1024), device=dev)
    lm = torch.ones_like(ids4)
    lm[:, :64] = 0
    for mode in ("tf_kl", "dpace", "dpal", "gto"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        loss, _, met = model(ids4, torch.ones_like(ids4), lm, mode=mode)
        loss.backward()
        torch.cuda.synchronize()
        g = sum(p.grad.float().norm().item() for p in model.draft_model.parameters() if p.grad is not None)
        model.draft_model.zero_grad()
        check(f"F step[{mode}]", torch.isfinite(loss).item() and g > 0,
              f"(loss {loss.item():.3f}, {time.time() - t0:.2f}s, peak "
              f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)")
    model.eval()

    # ---- G ----
    sys.path.insert(0, os.path.join(ROOT, "data"))
    from regen_gdn import generate_batch
    from data_gdn import PROMPT_TEMPLATE
    gen = torch.Generator(device=dev)
    gen.manual_seed(0)
    rargs = argparse.Namespace(max_new_tokens=48, temperature=0.7, top_p=0.9)
    prompts = ["What is the capital of France?", "Write a Python function that reverses a string.",
               "Explain photosynthesis briefly.", q["turns"][0]]
    res = generate_batch(m, tok, [tok(PROMPT_TEMPLATE.format(q=p)).input_ids for p in prompts], rargs, gen)
    for p_, (a_, fin) in zip(prompts, res):
        print(f"  [regen] {p_[:50]!r} -> [{fin}] {a_[:200]!r}")
    check("G regen produced text", all(a_ for a_, _ in res))

    # ---- H ----
    import eval_gdn_eagle_tree as ev
    eargs = argparse.Namespace(temperature=1.0, budget=128, max_new_tokens=24, batch_size=3,
                               seed=0, print_samples=0, draft_mode="argmax", verify_mode="eagle")
    eprompts = [tok(PROMPT_TEMPLATE.format(q=q_["turns"][0])).input_ids for q_ in qs[:3]]
    t0 = time.time()
    tr = ev.run_bench(model, tok, eprompts, eargs, [4, 3, 2, 1, 1, 1, 1], 4, {tok.eos_token_id}, "smoke/tree")
    ch = ev.run_bench(model, tok, eprompts, eargs, [1] * 7, 1, {tok.eos_token_id}, "smoke/chain")
    check("H eval smoke runs", tr["total_new_tokens"] >= 72 and ch["total_new_tokens"] >= 72,
          f"(tree alpha {tr['mean_alpha']:.3f}, chain {ch['mean_alpha']:.3f}, {time.time() - t0:.1f}s)")
    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}", flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
