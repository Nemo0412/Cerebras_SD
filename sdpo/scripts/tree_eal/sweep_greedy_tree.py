"""Hyperparameter sweep for greedy_Tree_EAL_More_dense_T1.

Tree widths stay at 4,3,2,1,1,1,1 (the eval tree). Each config trains a
1-epoch proxy on the full MATH-500/MBPP mix on 2 GPUs, then is evaluated
with greedy draft / T=1 EAGLE one-hot on
  heldout: gsm8k_ho, humaneval_ho, sharegpt_ho (prompts not in the mix)
  test:    the standard 5 benches (first 40, most prompts are in the mix)
The three finished 3-epoch large runs are also evaluated on heldout as
references.

Jobs are only placed on GPUs with < FREE_MB used memory that this script
has not already taken, so other users' jobs are never shared or touched.

Usage: python sweep_greedy_tree.py [--dry]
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
MIX = f'{ROOT}/data/aligned_mix/mix_sg_gsm_he_mt_math_mbpp.jsonl'
HELDOUT = f'{ROOT}/data/heldout_sweep'
CKPT = f'{ROOT}/checkpoints/sweep_greedy_tree'
LOGDIR = f'{ROOT}/logs/sweep_greedy_tree'
LARGE = f'{ROOT}/checkpoints/newmix_kl_chain_sample_greedy'
GPUS = [int(g) for g in os.environ.get('SWEEP_GPUS', '0,1,2,3').split(',')]
FREE_MB = 2000
EPOCHS = 1

BASECFG = dict(coef=25.0, lr=1e-6, pT_max=1.0, pT_min=0.1, aux_weight='pow08')
CONFIGS = [
    ('base', {}),
    ('coef15', dict(coef=15.0)),
    ('coef40', dict(coef=40.0)),
    ('lr2e-6', dict(lr=2e-6)),
    ('pTmin0.3', dict(pT_min=0.3)),
    ('uniformw', dict(aux_weight='uniform')),
]

HELDOUT_BENCH = 'gsm8k_ho,humaneval_ho,sharegpt_ho'
TEST_BENCH = 'mt_bench,gsm8k,humaneval,math500,mbpp'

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
    ntrain = sum(1 for _ in open(MIX))
    ds_config(f'{save}/ds_train.json', len(gpus), ntrain, cfg['lr'])
    inc = ','.join(map(str, gpus))
    return (
        f'rm -rf {save}/state_* ; '
        f'LR={cfg["lr"]} {DS} --master_port {port} --include localhost:{inc} '
        f'sdpo/main_small_lm.py --basepath {BASE} --draftpath {DRAFT} '
        f'--trainpath {MIX} --testpath {VAL} '
        f'--deepspeed_config {save}/ds_train.json --savedir {save} '
        f'--anchor kl --aux_loss greedy_tree_eal_more_dense_t1 --sigmoid_coef {cfg["coef"]} '
        f'--anchor_weight none --aux_weight {cfg["aux_weight"]} '
        f'--altree_topk 4,3,2,1,1,1,1 '
        f'--T_max 0.1 --T_min 0.1 --prob_T_max {cfg["pT_max"]} --prob_T_min {cfg["pT_min"]} '
        f'--gamma 7 --lr {cfg["lr"]} --max_len 2048 --num_epochs {EPOCHS} --seed 0 '
        f'> {LOGDIR}/{name}_train.log 2>&1'
    )


def eval_cmd(tag, state_dir, data_dir, bench, n, out_dir, gpu):
    stripped = f'{state_dir}_stripped'
    return (
        f'{PY} -c {sh_quote(STRIP)} {state_dir} {stripped} {DRAFT} && '
        f'CUDA_VISIBLE_DEVICES={gpu} {PY} -u sdpo/eval_small_lm_tree.py '
        f'--base-model-path {BASE} --draft-model-path {stripped} '
        f'--bench-name {bench} --data-dir {data_dir} '
        f'--gamma 7 --top-k 4,3,2,1,1,1,1 --budget 128 --path-topk 4 '
        f'--max-new-tokens 256 --num-samples {n} --temperature 1.0 --seed 0 '
        f'--draft-mode argmax --verify-mode eagle '
        f'--tag {tag} --output-dir {out_dir} > {LOGDIR}/eval_{tag}.log 2>&1'
    )


def sh_quote(s):
    return "'" + s.replace("'", "'\"'\"'") + "'"


def build_jobs():
    jobs = []
    out = f'{CKPT}/eval'
    for ref in ('pure_kl', 'chain_eal_kl', 'greedy_tree_eal_more_dense'):
        state = f'{LARGE}/{ref}/state_2'
        tag = f'large3ep_{ref}_heldout'
        jobs.append(dict(name=tag, ngpu=1, deps=[], done=f'{out}/{tag}.json',
                         make=lambda g, s=state, t=tag: eval_cmd(
                             t, s, HELDOUT, HELDOUT_BENCH, 60, out, g[0])))
    for i, (name, over) in enumerate(CONFIGS):
        cfg = dict(BASECFG, **over)
        state = f'{CKPT}/{name}/state_{EPOCHS - 1}'
        jobs.append(dict(name=f'train_{name}', ngpu=2, deps=[],
                         done=f'{state}/pytorch_model.bin',
                         make=lambda g, n=name, c=cfg, p=32400 + i: train_cmd(n, c, g, p)))
        for split, data_dir, bench, n in (('heldout', HELDOUT, HELDOUT_BENCH, 60),
                                          ('test', f'{REPO}/data', TEST_BENCH, 40)):
            tag = f'{name}_{split}'
            jobs.append(dict(name=tag, ngpu=1, deps=[f'train_{name}'],
                             done=f'{out}/{tag}.json',
                             make=lambda g, s=state, t=tag, d=data_dir, b=bench, k=n:
                             eval_cmd(t, s, d, b, k, out, g[0])))
    return jobs


def free_gpus(taken):
    q = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used',
                        '--format=csv,noheader,nounits'],
                       capture_output=True, text=True).stdout
    free = []
    for line in q.strip().splitlines():
        idx, used = (int(x) for x in line.split(','))
        if idx in GPUS and idx not in taken and used < FREE_MB:
            free.append(idx)
    return free


def log(msg):
    line = f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {msg}'
    print(line, flush=True)
    with open(f'{LOGDIR}/scheduler.log', 'a') as f:
        f.write(line + '\n')


class Adopted:
    def __init__(self, pid):
        self.pid = pid

    def poll(self):
        try:
            os.kill(self.pid, 0)
            return None
        except ProcessLookupError:
            return 0


def main():
    os.makedirs(CKPT, exist_ok=True)
    os.makedirs(f'{CKPT}/eval', exist_ok=True)
    os.makedirs(LOGDIR, exist_ok=True)
    os.chdir(REPO)
    env = dict(os.environ, HF_HOME=f'{ROOT}/hf', WANDB_MODE='offline',
               WANDB_DIR=f'{LOGDIR}/wandb', TOKENIZERS_PARALLELISM='false',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    jobs = build_jobs()
    if '--dry' in sys.argv:
        for j in jobs:
            print(j['name'], j['ngpu'], j['deps'], os.path.exists(j['done']))
        print(train_cmd('dryrun', dict(BASECFG), [2, 3], 32499))
        return
    state = {j['name']: ('done' if os.path.exists(j['done']) else 'pending') for j in jobs}
    running = {}
    taken = set()
    # --adopt NAME:PID:G1,G2 waits for a job left running by an earlier
    # scheduler instead of launching it again.
    for arg in sys.argv[1:]:
        if arg.startswith('--adopt='):
            name, pid, gl = arg[len('--adopt='):].split(':')
            gpus = [int(g) for g in gl.split(',')]
            running[name] = (Adopted(int(pid)), gpus)
            taken |= set(gpus)
            state[name] = 'running'
            log(f'[adopt] {name} pid={pid} gpus={gpus}')
    # Evals of finished trains first, then trains, then the reference evals,
    # so each config is scored before the pair moves on.
    order = sorted(jobs, key=lambda j: (0 if j['deps'] else 1 if j['ngpu'] == 2 else 2))
    while True:
        for name, (proc, gpus) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            job = next(j for j in jobs if j['name'] == name)
            ok = (rc == 0 or isinstance(proc, Adopted)) and os.path.exists(job['done'])
            state[name] = 'done' if ok else 'failed'
            log(f'[end] {name} rc={rc} {"ok" if ok else "FAILED"} gpus={gpus}')
            taken -= set(gpus)
            del running[name]
        pending = [j for j in order if state[j['name']] == 'pending']
        if not pending and not running:
            break
        for job in pending:
            if any(state[d] == 'failed' for d in job['deps']):
                state[job['name']] = 'failed'
                log(f'[skip] {job["name"]} dependency failed')
                continue
            if any(state[d] != 'done' for d in job['deps']):
                continue
            free = free_gpus(taken)
            if len(free) < job['ngpu']:
                continue
            gpus = free[:job['ngpu']]
            cmd = job['make'](gpus)
            proc = subprocess.Popen(['bash', '-c', cmd], env=env, cwd=REPO)
            running[job['name']] = (proc, gpus)
            taken |= set(gpus)
            state[job['name']] = 'running'
            log(f'[start] {job["name"]} gpus={gpus}')
        time.sleep(60)
    log('[all done] ' + json.dumps(state))


if __name__ == '__main__':
    main()
