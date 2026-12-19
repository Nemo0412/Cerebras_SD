"""T=0 (greedy target) benchmark for Tree EAL.

Eval protocol (T=0): --temperature 0 --verify-mode greedy --draft-mode argmax
  --gamma 7 --top-k 4,3,2,1,1,1,1 --budget 128 --path-topk 4 --max-new-tokens 256
on the zero-overlap held-out sets (gsm8k_ho, humaneval_ho, sharegpt_ho, 60 each).

Jobs
  * eval-only (T=0) of checkpoints already trained in bench_tree_eal_entropic_10k:
      pure_kl, tree_eal_c2_t05 (the T1 Tree EAL loss), chain_eal_c1_t05
  * train + eval new T0 losses (greedy_tree_eal_more_dense_t0, TreeEAL-Avg):
      tree_t0 (widths 4,3,2,1,1,1,1) and chain_t0 (widths 1x7), each at 2 coefs.
Same data / lr / epochs as the T1 bench (10K zero-overlap mix, 1 epoch, lr 2e-6).

Only uses GPUs with < 2000 MiB used, so other users' jobs are never touched.

Usage: python bench_tree_eal_t0.py [--dry]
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
OLD = f'{ROOT}/checkpoints/bench_tree_eal_entropic_10k'
CKPT = f'{ROOT}/checkpoints/bench_tree_eal_t0_10k'
LOGDIR = f'{ROOT}/logs/bench_tree_eal_t0_10k'
GPUS = [int(g) for g in os.environ.get('BENCH_GPUS', '0,1,2,3').split(',')]
FREE_MB = 2000
MAX_ATTEMPTS = 3
EPOCHS = 1
LR = 2e-6
HELDOUT_BENCH = 'gsm8k_ho,humaneval_ho,sharegpt_ho'
BENCHES = ('gsm8k_ho', 'humaneval_ho', 'sharegpt_ho')

T0_COMMON = dict(anchor='kl', aux_loss='greedy_tree_eal_more_dense_t0',
                 aux_weight='uniform', pT_max=1.0, pT_min=1.0,
                 extra='--tree_path_topk 4')
TREE = '4,3,2,1,1,1,1'
CHAIN = '1,1,1,1,1,1,1'

# (name, train_cfg or None, state_dir)
METHODS = [
    ('pure_kl_old', None, f'{OLD}/pure_kl/state_0'),
    ('tree_eal_t1_c2_t05_old', None, f'{OLD}/tree_eal_c2_t05/state_0'),
    ('chain_eal_t1_c1_t05_old', None, f'{OLD}/chain_eal_c1_t05/state_0'),
    ('tree_t0_c10', dict(T0_COMMON, coef=10.0, altree_topk=TREE), None),
    ('chain_t0_c10', dict(T0_COMMON, coef=10.0, altree_topk=CHAIN), None),
    ('tree_t0_c35', dict(T0_COMMON, coef=35.0, altree_topk=TREE), None),
    ('chain_t0_c35', dict(T0_COMMON, coef=35.0, altree_topk=CHAIN), None),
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
    cfg = json.load(open(os.path.join(
        REPO, 'sdpo/scripts/tree_eal/ds_zero2_a100_2gpu.json')))
    cfg['train_micro_batch_size_per_gpu'] = 1
    cfg['gradient_accumulation_steps'] = 8 // ngpu
    cfg['gradient_clipping'] = 1.0
    steps = max(20, math.ceil(ntrain / 8) * EPOCHS)
    cfg['scheduler']['params']['warmup_max_lr'] = lr
    cfg['scheduler']['params']['warmup_num_steps'] = min(20, max(2, steps // 10))
    cfg['scheduler']['params']['total_num_steps'] = steps + 5
    json.dump(cfg, open(path, 'w'), indent=2)


def train_cmd(name, cfg, gpus, port):
    save = f'{CKPT}/{name}'
    os.makedirs(save, exist_ok=True)
    ds_config(f'{save}/ds_train.json', len(gpus), sum(1 for _ in open(TRAIN)), LR)
    inc = ','.join(map(str, gpus))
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
        f'{cfg["extra"]} > {LOGDIR}/{name}_train.log 2>&1'
    )


def job_env():
    env = dict(os.environ)
    env.update({
        'HF_HOME': f'{ROOT}/hf', 'WANDB_MODE': 'offline',
        'WANDB_DIR': f'{LOGDIR}/wandb', 'TOKENIZERS_PARALLELISM': 'false',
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
        f'--max-new-tokens 256 --num-samples 60 --temperature 0.0 --seed 0 '
        f'--draft-mode argmax --verify-mode greedy '
        f'--tag {tag} --output-dir {out_dir} > {LOGDIR}/eval_{tag}.log 2>&1'
    )


def build_jobs():
    jobs = []
    out = f'{CKPT}/eval'
    for i, (name, cfg, state) in enumerate(METHODS):
        deps = []
        if cfg is not None:
            state = f'{CKPT}/{name}/state_{EPOCHS - 1}'
            jobs.append(dict(
                name=f'train_{name}', ngpu=2, deps=[],
                done=f'{state}/pytorch_model.bin',
                make=lambda g, n=name, c=cfg, p=35400 + i: train_cmd(n, c, g, p)))
            deps = [f'train_{name}']
        tag = f'{name}_t0eval'
        jobs.append(dict(
            name=tag, ngpu=1, deps=deps, done=f'{out}/{tag}.json',
            make=lambda g, s=state, t=tag: eval_cmd(t, s, out, g[0])))
    return jobs


def free_gpus(taken):
    q = subprocess.run(
        ['nvidia-smi', '--query-gpu=index,memory.used',
         '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
    free = []
    for line in q.strip().splitlines():
        idx, mem = [int(x.strip()) for x in line.split(',')]
        if idx in GPUS and idx not in taken and mem < FREE_MB:
            free.append(idx)
    return free


def summarize(out_dir):
    lines = ['\n=== Tree EAL T=0 held-out (greedy target, greedy draft, path_topk=4) ===']
    for name, _, _ in METHODS:
        p = f'{out_dir}/{name}_t0eval.json'
        if not os.path.isfile(p):
            continue
        r = json.load(open(p)).get('results', {})
        vals = [r.get(b, {}).get('tree', {}).get('mean_alpha') for b in BENCHES]
        if all(v is not None for v in vals):
            lines.append(f'{name:26s} avg={sum(vals)/3:.3f}  gsm={vals[0]:.3f}  '
                         f'he={vals[1]:.3f}  sg={vals[2]:.3f}')
    text = '\n'.join(lines) + '\n'
    print(text, flush=True)
    with open(f'{LOGDIR}/summary.txt', 'w') as f:
        f.write(text)


def main():
    os.makedirs(f'{CKPT}/eval', exist_ok=True)
    os.makedirs(f'{LOGDIR}/wandb', exist_ok=True)
    jobs = build_jobs()
    if '--dry' in sys.argv:
        for j in jobs:
            print(j['name'], 'done=' + str(os.path.isfile(j['done'])), j['deps'])
        return

    running, failed, attempts = {}, set(), {}
    done_set = {j['name'] for j in jobs if os.path.isfile(j['done'])}
    while True:
        for name in list(running):
            proc, gpus = running[name]
            rc = proc.poll()
            if rc is None:
                continue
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
                # Other users can grab a GPU right after the free check and
                # OOM us, so retry a few times before giving up.
                attempts[name] = attempts.get(name, 0) + 1
                if attempts[name] >= MAX_ATTEMPTS:
                    failed.add(name)
                print(f'[{ts}] FAIL {name} rc={rc} (gpus={gpus}) '
                      f'attempt {attempts[name]}/{MAX_ATTEMPTS}', flush=True)

        taken = {g for _, gpus in running.values() for g in gpus}
        avail = free_gpus(taken)
        ready = [j for j in jobs
                 if j['name'] not in done_set and j['name'] not in running
                 and j['name'] not in failed
                 and all(d in done_set for d in j['deps'])]
        ready.sort(key=lambda j: (0 if j['name'].endswith('_t0eval') else 1))
        for j in ready:
            if len(avail) < j['ngpu']:
                continue
            use, avail = avail[:j['ngpu']], avail[j['ngpu']:]
            if not all(g in free_gpus(taken) for g in use):
                continue
            ts = time.strftime('%H:%M:%S')
            print(f'[{ts}] START {j["name"]} on gpus={use}', flush=True)
            p = subprocess.Popen(j['make'](use), shell=True, cwd=REPO,
                                 executable='/bin/bash', env=job_env())
            running[j['name']] = (p, use)
            taken |= set(use)

        remaining = [j for j in jobs if j['name'] not in done_set
                     and j['name'] not in failed
                     and not any(d in failed for d in j['deps'])]
        if not remaining and not running:
            break
        time.sleep(20)
    summarize(f'{CKPT}/eval')
    print('ALL FINISHED. failed:', sorted(failed), flush=True)


if __name__ == '__main__':
    main()
