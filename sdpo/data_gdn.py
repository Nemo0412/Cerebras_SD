"""Plain-text conversation data for the GDN-1.3B base model (no chat template).

A sample is one user turn + the target's own continuation (sdpo/data/regen_gdn.py):
    <s>User: {q}\\nAssistant: {a}[</s>]
Loss on the answer tokens (and </s> when the generation ended with EOS).
Input format: ShareGPT jsonl/json, {"id", "conversations": [{"from": "human",
"value": q}, {"from": "gpt", "value": a, "finish": "eos"|"stop"|"length"}]}.
"""

import torch
from datasets import load_dataset

PROMPT_TEMPLATE = "User: {q}\nAssistant:"


def encode_pair(tokenizer, q, a, add_eos):
    prefix = tokenizer(PROMPT_TEMPLATE.format(q=q)).input_ids          # with <s>
    full = tokenizer(PROMPT_TEMPLATE.format(q=q) + " " + a).input_ids
    if full[:len(prefix)] != prefix:
        return None, None
    if add_eos:
        full = full + [tokenizer.eos_token_id]
    mask = [0] * len(prefix) + [1] * (len(full) - len(prefix))
    return full, mask


def build_dataset_gdn(tokenizer, datapath, max_len, max_samples=None, gamma=7, seed=42):
    ds = load_dataset("json", data_files=datapath)["train"].shuffle(seed=seed)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    def preprocess(examples):
        out = {"input_ids": [], "attention_mask": [], "loss_mask": []}
        for conv in examples["conversations"]:
            if not conv or len(conv) < 2:
                continue
            q, a = conv[0], conv[1]
            if q.get("from") not in ("human", "user") or not str(a.get("value", "")).strip():
                continue
            ids, mask = encode_pair(tokenizer, q["value"], a["value"].strip(),
                                    a.get("finish") == "eos")
            if ids is None:
                continue
            if len(ids) > max_len:
                ids, mask = ids[:max_len], mask[:max_len]
            if len(ids) <= gamma + 2 or sum(mask[2:len(ids) - gamma + 1]) == 0:
                continue
            out["input_ids"].append(ids)
            out["loss_mask"].append(mask)
            out["attention_mask"].append([1] * len(ids))
        return out

    return ds.map(preprocess, batched=True, num_proc=1, remove_columns=ds.column_names)


class DataCollator:
    """Right padding (safe for recurrent models: pads only follow real tokens)."""

    def __call__(self, features):
        max_len = max(len(f["input_ids"]) for f in features)
        batch = {"input_ids": [], "attention_mask": [], "loss_mask": []}
        for f in features:
            for key in batch:
                vals = list(f[key])
                batch[key].append(torch.tensor(vals + [0] * (max_len - len(vals)), dtype=torch.long))
        return {k: torch.stack(v) for k, v in batch.items()}
