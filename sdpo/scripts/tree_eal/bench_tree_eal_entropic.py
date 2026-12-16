"""Apples-to-apples held-out benchmark for our derived Tree EAL
(`greedy_Tree_EAL_More_dense_T1`, exact entropic soft-top-k IFT relaxation)
vs Greedy Chain EAL, README Chain AL-TV, and Pure KL.

Uses the stratified 10K zero-overlap training subset (1 epoch, eff_bs=8,
lr=2e-6), evaluated on the strictly zero-overlap held-out benchmarks:
  gsm8k_ho, humaneval_ho, sharegpt_ho (60 prompts each, greedy draft, T=1 EAGLE,
  widths 4,3,2,1,1,1,1, path_topk=4).

Strictly respects other users' GPUs (only schedules on GPUs with < 2000 MiB).

Usage: python bench_tree_eal_entropic.py [--dry]
"""
import json
import math
import os
import subprocess
import sys
import time

REPO = '/home/lls/workspace/Cerebras_SD'
ROOT = '/mnt/ssd_ext/lls/cerebras_sd'
PY = '/mnt/ssd_ext/xth/conda_envs/longreason/bin/python'
DS = '/mnt/ssd_ext/xth/conda_envs/longreason/bin/deepspeed'
BASE = f'{ROOT}/models/qwen3-8b'
DRAFT = f'{ROOT}/models/Qwen3-0.6B'
VAL = f'{ROOT}/data/mixed_val_80.jsonl'
TRAIN = f'{ROOT}/data/aligned_mix/mix_10k_stratified.jsonl'
HELDOUT = f'{ROOT}/data/heldout_sweep'
CKPT = f'{ROOT}/checkpoints/bench_tree_eal_entropic_10k'
LOGDIR = f'{ROOT}/logs/bench_tree_eal_entropic_10k'
GPUS = [int(g) for g in os.environ.get('BENCH_GPUS', '0,1,2,3').split(',')]
FREE_MB = 2000
EPOCHS = 1
LR = 2e-6

HELDOUT_BENCH = 'gsm8k_ho,humaneval_ho,sharegpt_ho'

# Direct Tree EAL (our derived objective, entropic soft-top-k IFT) vs Chain EAL vs Pure KL
METHODS = [
    ('pure_kl', dict(
        anchor='kl', aux_loss='none', coef=0.0, aux_weight='uniform',
        altree_topk='4,3,2,1,1,1,1', pT_max=0.5, pT_min=0.5, extra='')),
    ('tree_eal_c1_t05', dict(
        anchor='kl', aux_loss='greedy_tree_eal_more_dense_t1', coef=1.0,
        aux_weight='uniform', altree_topk='4,3,2,1,1,1,1',
        pT_max=0.5, pT_min=0.5, extra='--t1_cand_m 64')),
    ('chain_eal_c1_t05', dict(
        anchor='kl', aux_loss='greedy_tree_eal_more_dense_t1', coef=1.0,
        aux_weight='uniform', altree_topk='1,1,1,1,1,1,1',
        pT_max=0.5, pT_min=0.5, extra='--t1_cand_m 64')),
    ('tree_eal_c2_t05', dict(
        anchor='kl', aux_loss='greedy_tree_eal_more_dense_t1', coef=2.0,
        aux_weight='uniform', altree_topk='4,3,2,1,1,1,1',
        pT_max=0.5, pT_min=0.5, extra='--t1_cand_m 64')),
    ('tree_eal_c2_t10', dict(
        anchor='kl', aux_loss='greedy_tree_eal_more_dense_t1', coef=2.0,
        aux_weight='uniform', altree_topk='4,3,2,1,1,1,1',
        pT_max=1.0, pT_min=1.0, extra='--t1_cand_m 64')),
    ('chain_altv_0p1', dict(
        anchor='kl', aux_loss='al_tv', coef=0.1, aux_weight='uniform',
        altree_topk='1,1,1,1,1,1,1', pT_max=1.0, pT_min=1.0, extra='')),
]

STRIP = r'''
import os, shutil, sys, torch
from transformers import AutoConfig, AutoModelForCausalLM
ck, out, draft = sys.argv[1:4]
if os.path.isfile(os.path.join(out, "config.json")):
    sys.exit(0)
os.makedirs(out, exist_ok=True)
sd = torch.load(os.path.join(ck, "pytorch_model.bin"), map_location="cpu")
out_sd = {}
for k, v in sd.items():
    for p in ("module.", "draft_model.", "draft.base.", "draft."):
        if k.startswith(p):
            k = k[len(p):]
            break
    out_sd[k] = v
m = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(draft, trust_remote_code=True))
m.load_state_dict(out_sd, strict=False)
m.save_pretrained(out)
for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
             "generation_config.json", "chat_template.jinja"):
    src = os.path.join(draft, name)
    if os.path.isfile(src):
        shutil.copy2(src, os.path.join(out, name))
'''


def sh_quote(s):
    return "'" + s.replace("'", "'\"'\"'") + "'"


def ds_config(path, ngpu, ntrain, lr):
    base = 'sdpo/scripts/tree_eal/ds_zero2_a100_2gpu.json'
    cfg = json.load(open(os.path.join(REPO, base)))
    accum = 8 // ngpu
    cfg['train_micro_batch_size_per_gpu'] = 1
    cfg['gradient_accumulation_steps'] = accum
    cfg['gradient_clipping'] = 1.0
    steps = max(20, math.ceil(ntrain / 8) * EPOCHS)
    cfg['scheduler']['params']['warmup_max_lr'] = lr
    cfg['scheduler']['params']['warmup_num_steps'] = min(20, max(2, steps // 10))
    cfg['scheduler']['params']['total_num_steps'] = steps + 5
    json.dump(cfg, open(path, 'w'), indent=2)


def train_cmd(name, cfg, gpus, port):
    save = f'{CKPT}/{name}'
    os.makedirs(save, exist_ok=True)
    ntrain = sum(1 for _ in open(TRAIN))
    ds_config(f'{save}/ds_train.json', len(gpus), ntrain, LR)
    inc = ','.join(map(str, gpus))
    # 2-GPU ZeRO-2 is required for 8B teacher + 0.6B draft at max_len=2048.
    return (
        f'rm -rf {save}/state_* ; '
        f'LR={LR} {DS} --master_port {port} --include localhost:{inc} '
        f'sdpo/main_small_lm.py --basepath {BASE} --draftpath {DRAFT} '
        f'--trainpath {TRAIN} --testpath {VAL} '
        f'--deepspeed_config {save}/ds_train.json --savedir {save} '
        f'--anchor {cfg["anchor"]} --aux_loss {cfg["aux_loss"]} '
        f'--sigmoid_coef {cfg["coef"]} '
        f'--anchor_weight none --aux_weight {cfg["aux_weight"]} '
        f'--altree_topk {cfg["altree_topk"]} '
        f'--T_max 0.1 --T_min 0.1 '
        f'--prob_T_max {cfg["pT_max"]} --prob_T_min {cfg["pT_min"]} '
        f'--gamma 7 --lr {LR} --max_len 2048 --num_epochs {EPOCHS} --seed 0 '
        f'{cfg["extra"]} '
        f'> {LOGDIR}/{name}_train.log 2>&1'
    )


def job_env():
    env = dict(os.environ)
    env.update({
        'HF_HOME': f'{ROOT}/hf',
        'WANDB_MODE': 'offline',
        'WANDB_DIR': f'{LOGDIR}/wandb',
        'TOKENIZERS_PARALLELISM': 'false',
        'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
    })
    return env


def eval_cmd(tag, state_dir, out_dir, gpu):
    stripped = f'{state_dir}_stripped'
    return (
        f'{PY} -c {sh_quote(STRIP)} {state_dir} {stripped} {DRAFT} && '
        f'CUDA_VISIBLE_DEVICES={gpu} {PY} -u sdpo/eval_small_lm_tree.py '
        f'--base-model-path {BASE} --draft-model-path {stripped} '
        f'--bench-name {HELDOUT_BENCH} --data-dir {HELDOUT} '
        f'--gamma 7 --top-k 4,3,2,1,1,1,1 --budget 128 --path-topk 4 '
        f'--max-new-tokens 256 --num-samples 60 --temperature 1.0 --seed 0 '
        f'--draft-mode argmax --verify-mode eagle '
        f'--tag {tag} --output-dir {out_dir} > {LOGDIR}/eval_{tag}.log 2>&1'
    )


def build_jobs():
    jobs = []
    out = f'{CKPT}/eval'
    for i, (name, cfg) in enumerate(METHODS):
        state = f'{CKPT}/{name}/state_{EPOCHS - 1}'
        jobs.append(dict(
            name=f'train_{name}', ngpu=2, deps=[],
            done=f'{state}/pytorch_model.bin',
            make=lambda g, n=name, c=cfg, p=34400 + i: train_cmd(n, c, g, p),
        ))
        tag = f'{name}_heldout'
        jobs.append(dict(
            name=tag, ngpu=1, deps=[f'train_{name}'],
            done=f'{out}/{tag}.json',
            make=lambda g, s=state, t=tag: eval_cmd(t, s, out, g[0]),
        ))
    return jobs


def free_gpus(taken):
    q = subprocess.run(
        ['nvidia-smi', '--query-gpu=index,memory.used',
         '--format=csv,noheader,nounits'],
        capture_output=True, text=True).stdout
    free = []
    for line in q.strip().splitlines():
        idx, mem = [int(x.strip()) for x in line.split(',')]
        if idx in GPUS and idx not in taken and mem < FREE_MB:
            free.append(idx)
    return free


def _accept_length(bench_blob):
    """Eval JSON nests metrics under results[bench]['tree']['mean_alpha']."""
    if not isinstance(bench_blob, dict):
        return None
    if 'mean_alpha' in bench_blob:
        return float(bench_blob['mean_alpha'])
    if 'mean_accept_length' in bench_blob:
        return float(bench_blob['mean_accept_length'])
    tree = bench_blob.get('tree')
    if isinstance(tree, dict):
        if 'mean_alpha' in tree:
            return float(tree['mean_alpha'])
        if 'mean_accept_length' in tree:
            return float(tree['mean_accept_length'])
        if 'accepted_length' in tree:
            return float(tree['accepted_length'])
    return None


def summarize(out_dir):
    lines = ['\n=== Derived Tree EAL (Entropic Soft-Top-k IFT) 10K Held-out Summary ===']
    for name, _ in METHODS:
        p = f'{out_dir}/{name}_heldout.json'
        if not os.path.isfile(p):
            continue
        d = json.load(open(p))
        r = d.get('results', d)
        vals = []
        for b in ('gsm8k_ho', 'humaneval_ho', 'sharegpt_ho'):
            if b not in r:
                break
            v = _accept_length(r[b])
            if v is None:
                break
            vals.append(v)
        if len(vals) == 3:
            lines.append(
                f'{name:20s} avg={sum(vals)/3:.3f}  '
                f'gsm={vals[0]:.3f}  he={vals[1]:.3f}  sg={vals[2]:.3f}')
    text = '\n'.join(lines) + '\n'
    print(text, flush=True)
    with open(f'{LOGDIR}/summary.txt', 'w') as f:
        f.write(text)


def main():
    dry = '--dry' in sys.argv
    os.makedirs(CKPT, exist_ok=True)
    os.makedirs(f'{CKPT}/eval', exist_ok=True)
    os.makedirs(LOGDIR, exist_ok=True)
    jobs = build_jobs()
    if dry:
        for j in jobs:
            print(j['name'], 'done=' + str(os.path.isfile(j['done'])), 'deps=', j['deps'])
        return

    running = {}
    done_set = {j['name'] for j in jobs if os.path.isfile(j['done'])}
    failed = set()

    while True:
        for name in list(running):
            proc, gpus = running[name]
            rc = proc.poll()
            if rc is not None:
                del running[name]
                ts = time.strftime('%H:%M:%S')
                if rc == 0:
                    done_set.add(name)
                    print(f'[{ts}] DONE {name} (gpus={gpus})', flush=True)
                    try:
                        summarize(f'{CKPT}/eval')
                    except Exception as e:
                        print(f'[{ts}] WARN summarize failed: {e}', flush=True)
                else:
                    failed.add(name)
                    print(f'[{ts}] FAIL {name} rc={rc} (gpus={gpus})', flush=True)

        taken = {g for _, gpus in running.values() for g in gpus}
        avail = free_gpus(taken)

        ready = [
            j for j in jobs
            if j['name'] not in done_set and j['name'] not in running
            and j['name'] not in failed
            and all(d in done_set for d in j['deps'])
        ]
        ready.sort(key=lambda j: (0 if j['name'].endswith('_heldout') else 1))

        for j in ready:
            if len(avail) >= j['ngpu']:
                use = avail[:j['ngpu']]
                avail = avail[j['ngpu']:]
                # Re-check memory immediately before launch to avoid races.
                still_free = free_gpus(taken)
                if not all(g in still_free for g in use):
                    print(f'[{time.strftime("%H:%M:%S")}] SKIP {j["name"]}: '
                          f'gpus={use} no longer free', flush=True)
                    continue
                cmd = j['make'](use)
                ts = time.strftime('%H:%M:%S')
                print(f'[{ts}] START {j["name"]} on gpus={use}', flush=True)
                p = subprocess.Popen(
                    cmd, shell=True, cwd=REPO, executable='/bin/bash', env=job_env())
                running[j['name']] = (p, use)

        remaining = [
            j for j in jobs
            if j['name'] not in done_set and j['name'] not in failed
            and not any(d in failed for d in j['deps'])
        ]
        if not remaining and not running:
            break
        time.sleep(20)

    summarize(f'{CKPT}/eval')
    print('ALL FINISHED. failed:', sorted(failed), flush=True)


if __name__ == '__main__':
    main()
