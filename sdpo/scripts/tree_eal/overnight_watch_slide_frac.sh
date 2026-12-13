#!/bin/bash
# Overnight watcher: slide_frac m25/m50 40k second-round train + eval.
# Writes live status; if orchestrator fails to eval after train, runs eval.
set -u
ROOT=/mnt/ssd_ext/lls/cerebras_sd
PY=/mnt/ssd_ext/xth/conda_envs/longreason/bin/python
REPO=/home/lls/workspace/Cerebras_SD
OUT=$ROOT/checkpoints/overnight_slide_frac_watch
LOG=$ROOT/logs/overnight_slide_frac_watch
mkdir -p "$OUT" "$LOG"

status_once () {
  "$PY" - <<'PY'
import json, os, glob, statistics as st, time, subprocess
root = "/mnt/ssd_ext/lls/cerebras_sd"
out = f"{root}/checkpoints/overnight_slide_frac_watch"
os.makedirs(out, exist_ok=True)

def gpu():
    try:
        return subprocess.check_output(
            ["nvidia-smi","--query-gpu=index,memory.used,utilization.gpu",
             "--format=csv,noheader"], text=True).strip()
    except Exception as e:
        return str(e)

def last_train(tag_dir, log):
    steps = f"{tag_dir}/train_steps.jsonl"
    info = {"n": 0, "last": None, "epoch": None, "al200": None, "kl200": None}
    if os.path.isfile(steps):
        rows = [json.loads(l) for l in open(steps) if l.strip()]
        info["n"] = len(rows)
        if rows:
            info["last"] = rows[-1].get("step")
            info["epoch"] = rows[-1].get("epoch")
            als = [r["analytic_accepted_length"] for r in rows[-200:]]
            kls = [r["kl"] for r in rows[-200:]]
            info["al200"] = round(sum(als)/len(als), 3)
            info["kl200"] = round(sum(kls)/len(kls), 3)
    best = f"{tag_dir}/hf_best_al/best_al.json"
    if os.path.isfile(best):
        info["best"] = json.load(open(best))
    # last tqdm step from log
    if os.path.isfile(log):
        t = open(log, errors="replace").read().replace("\r", "\n")
        lines = [ln for ln in t.split("\n") if "step " in ln and "epoch " in ln]
        info["tqdm"] = lines[-1][-120:] if lines else ""
        es = [ln.strip() for ln in t.split("\n") if "[early-stop]" in ln]
        info["early"] = es[-1] if es else ""
        info["stopped"] = any("stopping:" in ln for ln in t.split("\n")[-50:])
    return info

def eval_avg(path):
    if not os.path.isfile(path):
        return None
    res = json.load(open(path)).get("results", {})
    vals = []
    row = {}
    for b in ("mt_bench", "gsm8k", "humaneval"):
        v = ((res.get(b) or {}).get("tree") or {}).get("mean_alpha")
        row[b] = v
        if isinstance(v, (int, float)):
            vals.append(float(v))
    if len(vals) != 3:
        return {"incomplete": True, **row}
    row["avg"] = sum(vals) / 3
    return row

runs = {
    "m25": {
        "ckpt": f"{root}/checkpoints/tree_slide_frac_m25_vs_chain",
        "tag": "tree_slide_frac_m25",
        "log": f"{root}/logs/tree_slide_frac_m25_vs_chain/tree_slide_frac_m25_train.log",
        "orch": f"{root}/logs/tree_slide_frac_m25_vs_chain/orchestrator.log",
    },
    "m50": {
        "ckpt": f"{root}/checkpoints/tree_slide_frac_m50_vs_chain",
        "tag": "tree_slide_frac_m50",
        "log": f"{root}/logs/tree_slide_frac_m50_vs_chain/tree_slide_frac_m50_train.log",
        "orch": f"{root}/logs/tree_slide_frac_m50_vs_chain/orchestrator.log",
    },
}

rep = {"time": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "gpu": gpu(), "runs": {}}
done = True
for name, cfg in runs.items():
    tag_dir = f"{cfg['ckpt']}/{cfg['tag']}"
    info = last_train(tag_dir, cfg["log"])
    ev_tree = f"{cfg['ckpt']}/eval_tree_greedy_rsd/{cfg['tag']}_tree_greedy_rsd.json"
    ev_chain = f"{cfg['ckpt']}/eval_tree_greedy_rsd/chain_eal_kl_tree_greedy_rsd.json"
    info["eval_tree"] = eval_avg(ev_tree)
    info["eval_chain"] = eval_avg(ev_chain)
    info["eval_tree_mtime"] = os.path.getmtime(ev_tree) if os.path.isfile(ev_tree) else 0
    info["train_mtime"] = os.path.getmtime(f"{tag_dir}/train_steps.jsonl") if os.path.isfile(f"{tag_dir}/train_steps.jsonl") else 0
    info["eval_fresh"] = info["eval_tree_mtime"] > info["train_mtime"] + 30
    orch = open(cfg["orch"], errors="replace").read() if os.path.isfile(cfg["orch"]) else ""
    info["orch_tail"] = "\n".join(orch.strip().splitlines()[-8:])
    info["train_alive"] = False
    # alive if train log grew in last 3 min
    if os.path.isfile(cfg["log"]) and (time.time() - os.path.getmtime(cfg["log"]) < 180):
        info["train_alive"] = True
    # second-round eval is done only if eval json is newer than current train_steps
    if not (info["eval_fresh"] and info["eval_tree"] and not info["eval_tree"].get("incomplete")):
        done = False
    if info["eval_tree"] and info["eval_chain"] and info["eval_tree"].get("avg") and info["eval_chain"].get("avg"):
        info["gap"] = info["eval_tree"]["avg"] - info["eval_chain"]["avg"]
    rep["runs"][name] = info

rep["both_second_eval_done"] = done
json.dump(rep, open(f"{out}/STATUS.json", "w"), indent=2)
# human summary
lines = [f"# overnight slide_frac watch", f"- time: {rep['time']}", "", "```", rep["gpu"], "```", ""]
for name, info in rep["runs"].items():
    lines.append(f"## {name}")
    lines.append(f"- alive={info.get('train_alive')} last_step={info.get('last')} epoch={info.get('epoch')} AL200={info.get('al200')} KL200={info.get('kl200')}")
    b = info.get("best") or {}
    lines.append(f"- best_al step={b.get('step')} roll={b.get('best_roll_al')}")
    lines.append(f"- early: {info.get('early','')}")
    et, ec = info.get("eval_tree"), info.get("eval_chain")
    if info.get("eval_fresh") and et and ec and et.get("avg") and ec.get("avg"):
        gap = et["avg"] - ec["avg"]
        lines.append(f"- SECOND-ROUND EVAL tree={et['avg']:.4f} chain={ec['avg']:.4f} gap={gap:+.4f} {'PASS' if gap>0 else 'FAIL'}")
        lines.append(f"  tree {et}")
    else:
        lines.append("- second-round eval: not yet")
        if et and et.get("avg"):
            lines.append(f"  previous eval tree avg={et['avg']:.4f} (stale vs current train)")
    lines.append("")
open(f"{out}/STATUS.md","w").write("\n".join(lines)+"\n")
print("\n".join(lines))
if done:
    open(f"{out}/DONE", "w").write(rep["time"]+"\n")
    # morning conclusion
    conc = ["# morning conclusion: slide_frac 40k second round", f"- finished: {rep['time']}", ""]
    for name, info in rep["runs"].items():
        et, ec = info["eval_tree"], info["eval_chain"]
        gap = et["avg"] - ec["avg"]
        conc.append(f"## {name}")
        conc.append(f"- Tree {et['avg']:.4f} vs Chain {ec['avg']:.4f}  gap {gap:+.4f}  {'PASS' if gap>0 else 'FAIL'}")
        conc.append(f"- mt={et['mt_bench']:.4f} gsm={et['gsm8k']:.4f} he={et['humaneval']:.4f}")
        b = info.get("best") or {}
        conc.append(f"- best train roll_AL={b.get('best_roll_al')} @ step {b.get('step')}")
        conc.append("")
    gaps = {n: rep["runs"][n]["eval_tree"]["avg"] - rep["runs"][n]["eval_chain"]["avg"] for n in rep["runs"]}
    best = max(gaps, key=gaps.get)
    conc.append(f"Best of the two: {best} gap={gaps[best]:+.4f}")
    if all(g <= 0 for g in gaps.values()):
        conc.append("Neither beat Chain on 40k greedy+RSD mean_alpha.")
    open(f"{out}/MORNING_CONCLUSION.md","w").write("\n".join(conc)+"\n")
    print("WROTE MORNING_CONCLUSION")
PY
}

eval_if_needed () {
  local NAME=$1 MU=$2 GPU0=$3 GPU1=$4
  local CKPT=$ROOT/checkpoints/tree_slide_frac_${NAME}_vs_chain
  local TAG=tree_slide_frac_${NAME}
  local LOGDIR=$ROOT/logs/tree_slide_frac_${NAME}_vs_chain
  local TRAIN_LOG=$LOGDIR/${TAG}_train.log
  # train still writing?
  if [ -f "$TRAIN_LOG" ]; then
    local age=$(( $(date +%s) - $(stat -c %Y "$TRAIN_LOG") ))
    [ "$age" -lt 180 ] && return 0
  fi
  # deepspeed still running for this tag?
  pgrep -f "savedir $CKPT/$TAG" >/dev/null && return 0
  pgrep -f "$CKPT/$TAG" | grep -q python && return 0

  local EV=$CKPT/eval_tree_greedy_rsd/${TAG}_tree_greedy_rsd.json
  local STEPS=$CKPT/$TAG/train_steps.jsonl
  if [ -f "$EV" ] && [ -f "$STEPS" ]; then
    local et=$(stat -c %Y "$EV")
    local st=$(stat -c %Y "$STEPS")
    [ "$et" -gt $((st + 30)) ] && return 0
  fi
  # wait a bit for orchestrator eval to start
  sleep 90
  if pgrep -f "eval_small_lm_tree.py" | grep -q .; then
    return 0
  fi
  if [ -f "$EV" ] && [ -f "$STEPS" ]; then
    local et=$(stat -c %Y "$EV")
    local st=$(stat -c %Y "$STEPS")
    [ "$et" -gt $((st + 30)) ] && return 0
  fi

  echo "[watch] fallback eval $TAG $(date -Is)" | tee -a "$LOG/watch.log"
  local SAVE=$CKPT/$TAG
  local DRAFT=""
  if [ -f "$SAVE/hf_epoch_0/config.json" ] || [ -L "$SAVE/hf_epoch_0" ]; then
    DRAFT=$SAVE/hf_epoch_0
  elif [ -f "$SAVE/hf_best_al/config.json" ]; then
    DRAFT=$SAVE/hf_best_al
  fi
  [ -n "$DRAFT" ] || { echo "[watch] no draft for $TAG"; return 1; }
  CUDA_VISIBLE_DEVICES=$GPU0 "$PY" -u "$REPO/sdpo/eval_small_lm_tree.py" \
    --base-model-path "$ROOT/models/qwen3-8b" --draft-model-path "$DRAFT" \
    --bench-name mt_bench,gsm8k,humaneval \
    --gamma 7 --top-k 4,3,2,1,1,1,1 --budget 128 --path-topk 4 \
    --max-new-tokens 256 --num-samples 40 --temperature 1.0 --seed 0 \
    --draft-mode argmax --verify-mode rsd \
    --tag "${TAG}_tree_greedy_rsd" --output-dir "$CKPT/eval_tree_greedy_rsd" \
    > "$LOGDIR/eval_${TAG}_fallback.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=$GPU1 "$PY" -u "$REPO/sdpo/eval_small_lm_tree.py" \
    --base-model-path "$ROOT/models/qwen3-8b" \
    --draft-model-path "$CKPT/chain_eal_kl/state_2_stripped" \
    --bench-name mt_bench,gsm8k,humaneval \
    --gamma 7 --top-k 4,3,2,1,1,1,1 --budget 128 --path-topk 4 \
    --max-new-tokens 256 --num-samples 40 --temperature 1.0 --seed 0 \
    --draft-mode argmax --verify-mode rsd \
    --tag "chain_eal_kl_tree_greedy_rsd" --output-dir "$CKPT/eval_tree_greedy_rsd" \
    > "$LOGDIR/eval_chain_fallback.log" 2>&1 &
  wait
}

MODE=${1:-loop}
if [ "$MODE" = once ]; then
  status_once
  exit 0
fi

echo "[watch] start $(date -Is)" | tee -a "$LOG/watch.log"
while true; do
  status_once > "$LOG/last_status.txt" 2>&1
  eval_if_needed m25 0.25 0 1
  eval_if_needed m50 0.5 2 3
  status_once > "$LOG/last_status.txt" 2>&1
  if [ -f "$OUT/DONE" ]; then
    echo "AGENT_LOOP_WAKE_slide_frac {\"prompt\":\"read overnight STATUS and MORNING_CONCLUSION, report to user, stop loop\"}"
    exit 0
  fi
  echo "AGENT_LOOP_TICK_slide_frac {\"prompt\":\"check overnight slide_frac jobs, update STATUS, keep watching until both second-round evals finish\"}"
  sleep 900
done
