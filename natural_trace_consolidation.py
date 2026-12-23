"""natural_trace_consolidation.py — natural-trace retention-safe LoRA consolidation.

Consolidates NATURAL semantic traces (natural cloze / natural-context QA items mined
from the corpus_v2 TRAIN stream; never the six frozen unseen general-semantics books)
into the frozen 16k cortex with a last-2-layer delta LoRA:

  * traces: natural prefix -> content-word continuation mined from train.bin
    (bare closed-book cloze, plus optional QA-rendered templates C/D that are
    distinct from the frozen paraphrase templates A/B);
  * training: AdamW on the delta LoRA only, replay of old train-corpus tokens,
    L2 anchor toward zero, strict wall-clock cap (<=3 min including load);
  * retention guard: frozen val.bin NLL delta must be <= tolerance; otherwise the
    adapter rolls back to zero (identity);
  * controls: shuffled traces (same prompts, mismatched answers from other
    positions), replay-only (no traces, LM replay only), and base (zero LoRA);
  * evaluation on the frozen general-semantics suite v1 (top-1 AND NLL per token,
    book-cluster bootstrap CIs, McNemar) plus a fixed working-memory retrieval
    retention subset.  Frozen task files are read-only and sha-checked.

Subcommands:
  train     train one adapter condition, apply the retention guard, save JSON (+ adapter)
  eval      score one model state (base or adapter) on the frozen suite + retrieval subset
  summarize merge eval files, compute paired stats vs base and vs controls, verdict
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import general_semantics as gs
from arch_v2 import CortexLMv2  # noqa: F401  (import check / provenance)
from cortex_v2 import OwnCortex
from sleep_cortex import LoRALinear, eval_ids_own, load_lora_own
from eval_general_semantics import load_tasks as load_frozen_tasks, summarize_rows, target_suffix
from working_memory import make_memory_prompt
from working_memory_lm_eval import load_split as load_wm_split, lm_candidate_scores

CKPT = ROOT / "runs" / "abl_16k_fullkv_gelu_full" / "best.pt"
SLEEP_LORA = ROOT / "runs" / "abl_16k_fullkv_gelu_full" / "sleep_lora.pt"
TOK_PATH = ROOT / "corpus_v2" / "bpe_16k.json"
TRAIN_BIN = ROOT / "corpus_v2" / "v2_16k" / "train.bin"
VAL_BIN = ROOT / "corpus_v2" / "v2_16k" / "val.bin"
ADAPTER_DIR = ROOT / "runs" / "metal_16k" / "natural_trace"
RESULTS_DIR = ROOT / "natural_trace_results"
OUT_JSON = ROOT / "natural_trace_consolidation_results.json"

SEED = 20261223
TRACE_SOURCE_TOKENS = 12_000_000
CTX = 256
MAX_PROMPT_TOKENS = 180
MIN_PROMPT_TOKENS = 20
MAX_ANSWER_TOKENS = 3
VAL_GUARD_TOKENS = 2048
RET_TOL_DEFAULT = 0.01
LORA_TARGETS = ("qkv", "o_proj")   # last-2 layer projections (98,304 params at rank 16)

# QA-rendered templates for natural-context traces.  Deliberately distinct from the
# frozen suite's paraphrase templates A/B (never used for training).
QA_TEMPLATES = {
    "C": 'Question: What word is missing from the following passage?\nPassage: "{prefix} ____"\nAnswer:',
    "D": 'Question: Supply the word that has been omitted from this passage.\nPassage: "{prefix} ____"\nAnswer:',
}
FROZEN_PARAPHRASE_TEMPLATES = (
    'Question: Which word most naturally completes this passage?\nPassage: "{prefix} ____"\nAnswer:',
    'Question: Fill in the missing word in the sentence below.\nSentence: "{prefix} ____"\nAnswer:',
)


# ============================================================ delta LoRA wrapper

def _features(mod) -> tuple[int, int]:
    """Return (in_features, out_features) for Linear, LoRALinear, or DeltaLoRALinear."""
    cur = mod
    while not isinstance(cur, nn.Linear):
        nxt = getattr(cur, "base", None)
        if nxt is None:
            raise TypeError(f"cannot find features of {type(mod).__name__}")
        cur = nxt
    return int(cur.in_features), int(cur.out_features)


class DeltaLoRALinear(nn.Module):
    """Extra low-rank delta on top of an (optionally already LoRA-wrapped) linear.

    forward: y = base(x) + scale * ((x.float() @ A) @ B)
    B=0 is the exact identity.  Base parameters are frozen.
    """

    def __init__(self, base: nn.Module, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        in_f, out_f = _features(base)
        dev = next(base.parameters()).device
        self.in_features, self.out_features = in_f, out_f
        self.A = nn.Parameter(torch.empty(in_f, int(rank), dtype=torch.float32, device=dev))
        self.B = nn.Parameter(torch.zeros(int(rank), out_f, dtype=torch.float32, device=dev))
        nn.init.normal_(self.A, std=0.02)
        self.scale = float(alpha) / float(rank)

    def forward(self, x):
        y = self.base(x)
        delta = (x.float() @ self.A) @ self.B
        return y + (delta * self.scale).to(y.dtype)


def _get_submodule(blk, name):
    if "." in name:
        parent_name, attr = name.split(".", 1)
        parent = getattr(blk, parent_name, None)
        return getattr(parent, attr, None) if parent is not None else None
    return getattr(blk, name, None)


def _set_submodule(blk, name, value):
    if "." in name:
        parent_name, attr = name.split(".", 1)
        setattr(getattr(blk, parent_name), attr, value)
    else:
        setattr(blk, name, value)


def add_delta_lora_last_layers(model, layers: int = 2, rank: int = 16, alpha: float = None,
                               targets=LORA_TARGETS):
    """Wrap target projections in the last `layers` blocks with DeltaLoRALinear."""
    if alpha is None:
        alpha = 2.0 * float(rank)
    model.requires_grad_(False)
    n = 0
    for blk in list(model.blocks)[-int(layers):]:
        for name in targets:
            lin = _get_submodule(blk, name)
            if lin is None or isinstance(lin, DeltaLoRALinear):
                continue
            if not isinstance(lin, (nn.Linear, LoRALinear)):
                continue
            _set_submodule(blk, name, DeltaLoRALinear(lin, rank=int(rank), alpha=float(alpha)))
            n += 1
    return n


def delta_lora_modules(model):
    out = []
    for i, blk in enumerate(model.blocks):
        for name in LORA_TARGETS:
            m = _get_submodule(blk, name)
            if isinstance(m, DeltaLoRALinear):
                out.append((i, name, m))
    return out


def delta_params(model):
    return [p for p in model.parameters() if p.requires_grad]


def zero_delta(model):
    with torch.no_grad():
        for _, _, m in delta_lora_modules(model):
            m.B.zero_()


def snapshot_delta(model):
    return {(i, name): (m.A.detach().clone(), m.B.detach().clone())
            for i, name, m in delta_lora_modules(model)}


def restore_delta(model, snap):
    with torch.no_grad():
        mods = {(i, name): m for i, name, m in delta_lora_modules(model)}
        for key, (a, b) in snap.items():
            if key in mods:
                mods[key].A.copy_(a.to(device=mods[key].A.device))
                mods[key].B.copy_(b.to(device=mods[key].B.device))


def save_delta_lora(model, path, meta=None):
    mods = delta_lora_modules(model)
    if not mods:
        return None
    a0 = mods[0][2]
    payload = {
        "kind": "own_cortex_delta_lora_v1",
        "rank": int(a0.A.shape[1]),
        "alpha": float(a0.scale * a0.A.shape[1]),
        "targets": list(LORA_TARGETS),
        "layers": [{"layer": int(i), "name": name,
                    "A": m.A.detach().to("cpu", torch.float32),
                    "B": m.B.detach().to("cpu", torch.float32)}
                   for i, name, m in mods],
        "meta": dict(meta or {}),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return str(path)


def load_delta_lora(model, path):
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    if ck.get("kind") != "own_cortex_delta_lora_v1":
        raise ValueError(f"{path}: unexpected adapter kind {ck.get('kind')!r}")
    mods = {(i, name): m for i, name, m in delta_lora_modules(model)}
    for rec in ck.get("layers", []):
        m = mods.get((int(rec["layer"]), str(rec["name"])))
        if m is None:
            continue
        with torch.no_grad():
            m.A.copy_(rec["A"].to(device=m.A.device, dtype=torch.float32))
            m.B.copy_(rec["B"].to(device=m.B.device, dtype=torch.float32))
    return dict(ck.get("meta") or {})


# ================================================================ trace mining

def target_span_at(tok, ids_arr, i: int):
    """Return (word, answer_ids) if token i starts a complete lowercase content word."""
    if i < 0 or i + 4 > len(ids_arr):
        return None
    dec = tok.decode([int(x) for x in ids_arr[i:i + 4]])
    m = re.match(r"^ ([a-z]{5,})(?![A-Za-z])", dec)
    if not m:
        return None
    word = m.group(1)
    if word in gs.STOP:
        return None
    aid = tok.encode(" " + word, add_special_tokens=False).ids
    if not (1 <= len(aid) <= MAX_ANSWER_TOKENS):
        return None
    if [int(x) for x in ids_arr[i:i + len(aid)]] != [int(x) for x in aid]:
        return None
    return word, [int(x) for x in aid]


def sample_natural_items(tok, ids_arr, n_items: int, seed: int = SEED) -> list[dict]:
    """Mine natural prefix -> content-word cloze items from a token stream.

    Mirrors the frozen-suite target rules (lowercase ASCII content word >=5 chars,
    not a stopword, gold word absent from the prompt, answer 1-3 BPE tokens,
    prompt 20-180 tokens, prompt+answer <= 253 tokens) but reads ONLY from the
    training token stream.
    """
    rng = random.Random(int(seed))
    n = len(ids_arr)
    items = []
    attempts = 0
    max_attempts = max(20000, int(n_items) * 120)
    lo_i = MAX_PROMPT_TOKENS + 40
    while len(items) < int(n_items) and attempts < max_attempts:
        attempts += 1
        i = rng.randrange(lo_i, n - 8)
        got = target_span_at(tok, ids_arr, i)
        if got is None:
            continue
        word, aid = got
        u = rng.random()
        if u < 0.60:
            P = rng.randint(20, 40)
        elif u < 0.85:
            P = rng.randint(40, 70)
        else:
            P = rng.randint(70, MAX_PROMPT_TOKENS)
        p_start = i - P
        if p_start < 0:
            continue
        pid = [int(x) for x in ids_arr[p_start:i]]
        if set(aid) & set(pid):
            continue
        prompt_text = tok.decode(pid)
        if word in set(gs.words_lower(prompt_text)):
            continue
        if len(pid) + len(aid) > CTX - 3:
            continue
        items.append({"item_id": f"nt:{len(items):04d}", "word": word,
                      "prompt_ids": pid, "answer_ids": aid, "pos": int(i),
                      "prompt_tokens": len(pid), "answer_tokens": len(aid)})
    return items


def render_qa_item(tok, item: dict, template_key: str, max_tokens: int = 240):
    """Render a natural cloze item with a train-only QA template (C/D)."""
    tmpl = QA_TEMPLATES[template_key]
    aid = [int(x) for x in item["answer_ids"]]
    word = item["word"]
    pid = list(item["prompt_ids"])
    # trim prefix from the left until prompt+answer fits and boundary stays exact
    while pid:
        prefix = tok.decode(pid).strip()
        text = tmpl.format(prefix=prefix)
        qids = tok.encode(text, add_special_tokens=False).ids
        if not qids or len(qids) + len(aid) > min(max_tokens, CTX - 3):
            pid = pid[1:]
            continue
        full = tok.encode(text + " " + word, add_special_tokens=False).ids
        if full == qids + aid:
            return {"item_id": item["item_id"] + f":{template_key}", "word": word,
                    "prompt_ids": qids, "answer_ids": aid, "template": template_key,
                    "prompt_tokens": len(qids), "answer_tokens": len(aid),
                    "trace_kind": f"qa_{template_key}"}
        pid = pid[1:]
    return None


def build_trace_list(tok, items: list[dict], condition: str, seed: int = SEED):
    """Return list of training traces (prompt_ids, answer_ids, labels) by condition.

    conditions:
      natural       bare natural cloze continuation traces (prefix -> gold word)
      qa_mixed      50% bare, 25% QA template C, 25% QA template D (natural-context QA)
      shuffled      same prompt pool as `natural`, answers taken from another item
      replay_only   no traces
    """
    rng = random.Random(int(seed))
    if condition == "replay_only":
        return []
    if condition in ("natural", "shuffled"):
        pool = []
        for it in items:
            pool.append({"item_id": it["item_id"], "word": it["word"],
                         "prompt_ids": list(it["prompt_ids"]),
                         "answer_ids": list(it["answer_ids"]),
                         "trace_kind": "natural_cloze"})
        if condition == "shuffled":
            answers = [list(it["answer_ids"]) for it in items]
            words = [it["word"] for it in items]
            for k, tr in enumerate(pool):
                for _ in range(60):
                    j = rng.randrange(len(items))
                    if j == k or answers[j] == tr["answer_ids"]:
                        continue
                    prompt_text = tok.decode(tr["prompt_ids"])
                    if words[j] in set(gs.words_lower(prompt_text)):
                        continue
                    tr["answer_ids"] = list(answers[j])
                    tr["word"] = words[j]
                    tr["shuffled_from"] = items[j]["item_id"]
                    break
        return pool
    if condition == "qa_mixed":
        out = []
        for k, it in enumerate(items):
            u = rng.random()
            if u < 0.50:
                out.append({"item_id": it["item_id"], "word": it["word"],
                            "prompt_ids": list(it["prompt_ids"]),
                            "answer_ids": list(it["answer_ids"]),
                            "trace_kind": "natural_cloze"})
            else:
                key = "C" if u < 0.75 else "D"
                r = render_qa_item(tok, it, key)
                if r is not None:
                    out.append(r)
        return out
    if condition == "shuffled_qa_mixed":
        base = build_trace_list(tok, items, "qa_mixed", seed=seed)
        answers = [list(t["answer_ids"]) for t in base]
        words = [t["word"] for t in base]
        for k, tr in enumerate(base):
            for _ in range(60):
                j = rng.randrange(len(base))
                if j == k or answers[j] == tr["answer_ids"]:
                    continue
                prompt_text = tok.decode(tr["prompt_ids"])
                if words[j] in set(gs.words_lower(prompt_text)):
                    continue
                tr["answer_ids"] = list(answers[j])
                tr["word"] = words[j]
                tr["shuffled_from"] = base[j]["item_id"]
                break
        return base
    raise ValueError(f"unknown condition {condition!r}")


def trace_to_ids_labels(trace: dict, ctx: int = CTX):
    """Return (ids, labels) with labels=-100 on prompt and gold answer ids on target."""
    aid = [int(x) for x in trace["answer_ids"]]
    pid = [int(x) for x in trace["prompt_ids"]][-(ctx - len(aid) - 1):]
    ids = pid + aid
    labels = [-100] * len(pid) + aid
    return ids[-ctx:], labels[-ctx:]


# ================================================================ training

def _train_batch(traces, rng, batch_trace, batch_replay, trace_kind_override=None):
    xs, ys = [], []
    for _ in range(int(batch_trace)):
        tr = rng.choice(traces) if trace_kind_override is None else rng.choice(trace_kind_override)
        ids, labels = trace_to_ids_labels(tr)
        xs.append(ids)
        ys.append(labels)
    return xs, ys


def train_condition(args):
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(TOK_PATH))
    # frozen suite integrity + read-only tokenizer
    tasks, meta = load_frozen_tasks()
    tasks_sha = gs.sha256_file(gs.TASKS_PATH)

    # natural traces from TRAIN stream only
    train_mm = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    n_src = min(len(train_mm), TRACE_SOURCE_TOKENS)
    train_ids = np.asarray(train_mm[:n_src], dtype=np.int64)
    items = sample_natural_items(tok, train_ids, int(args.trace_pool), seed=SEED + 11)
    traces = build_trace_list(tok, items, args.condition, seed=SEED + 13)
    kind_counts = {}
    for tr in traces:
        kind_counts[tr.get("trace_kind", "?")] = kind_counts.get(tr.get("trace_kind", "?"), 0) + 1
    print(f"[ntc] condition={args.condition} pool_items={len(items)} traces={len(traces)} "
          f"kinds={kind_counts} ({time.time()-t0:.1f}s)", flush=True)

    # frozen benchmark base (sleep_lora auto-loaded) + our delta LoRA on last 2 layers
    cortex = OwnCortex(CKPT, device=dev)
    model = cortex.model
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    n_mod = add_delta_lora_last_layers(model, layers=int(args.layers), rank=int(args.rank),
                                       alpha=2.0 * int(args.rank), targets=LORA_TARGETS)
    if args.init_adapter:
        init_meta = load_delta_lora(model, args.init_adapter)
        print(f"[ntc] initialized from {args.init_adapter} meta={init_meta}", flush=True)
    params = delta_params(model)
    n_params = int(sum(p.numel() for p in params))
    print(f"[ntc] device={dev} modules={n_mod} lora_params={n_params} "
          f"sleep_lora_loaded={cortex.lora_loaded} ({time.time()-t0:.1f}s)", flush=True)

    val_ids = [int(x) for x in np.memmap(VAL_BIN, dtype=np.uint16, mode="r")[:VAL_GUARD_TOKENS]]
    base_ret = eval_ids_own(model, val_ids, device=dev)
    print(f"[ntc] base retention nll={base_ret['nll']:.4f} top1={base_ret['top1']:.4f}", flush=True)

    # replay dump: keep a modest slice of train stream in memory for fast sampling
    replay_arr = train_ids  # first 12M train tokens
    opt = torch.optim.AdamW(params, lr=float(args.lr), weight_decay=0.0)
    rng = random.Random(SEED + 17)
    torch.manual_seed(SEED + 17)
    losses, replay_losses = [], []
    stopped = False
    n_steps_run = 0
    t_train = time.time()
    for step in range(int(args.steps)):
        n_steps_run = step + 1
        model.eval()
        opt.zero_grad(set_to_none=True)
        loss = torch.tensor(0.0, device=dev)
        if traces:
            xs, ys = _train_batch(traces, rng, int(args.batch_trace), 0)
            maxlen = max(len(x) for x in xs)
            x_t = torch.zeros((len(xs), maxlen), dtype=torch.long)
            y_t = torch.full((len(xs), maxlen), -100, dtype=torch.long)
            for k, (ids, labels) in enumerate(zip(xs, ys)):
                x_t[k, :len(ids)] = torch.tensor(ids, dtype=torch.long)
                y_t[k, :len(labels)] = torch.tensor(labels, dtype=torch.long)
            x_t, y_t = x_t.to(dev), y_t.to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                enabled=dev.type == "cuda"):
                logits_t, _, _ = model(x_t)
                loss_t = F.cross_entropy(logits_t.reshape(-1, logits_t.size(-1)),
                                         y_t.reshape(-1), ignore_index=-100)
            loss = loss + loss_t
            losses.append(float(loss_t.detach()))
        else:
            loss_t = torch.tensor(0.0, device=dev)
        # replay batch (old natural corpus LM loss)
        if int(args.batch_replay) > 0:
            xs_r, ys_r = [], []
            for _ in range(int(args.batch_replay)):
                s = rng.randrange(0, len(replay_arr) - CTX - 2)
                seg = torch.tensor([int(v) for v in replay_arr[s:s + CTX + 1]], dtype=torch.long)
                xs_r.append(seg[:-1])
                ys_r.append(seg[1:])
            xr = torch.stack(xs_r).to(dev)
            yr = torch.stack(ys_r).to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                enabled=dev.type == "cuda"):
                _, loss_r, _ = model(xr, yr)
            loss = loss + float(args.replay_weight) * loss_r
            replay_losses.append(float(loss_r.detach()))
        reg = float(args.anchor) * sum(p.float().pow(2).mean() for p in params)
        loss = loss + reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if (step + 1) % 10 == 0 or step == 0:
            tl = sum(losses[-10:]) / len(losses[-10:]) if losses else 0.0
            rl = sum(replay_losses[-10:]) / len(replay_losses[-10:]) if replay_losses else 0.0
            print(f"[ntc] step {step+1}/{args.steps} trace_loss={tl:.4f} replay_loss={rl:.4f} "
                  f"train_elapsed={time.time()-t_train:.1f}s", flush=True)
        if time.time() - t_train > float(args.time_cap):
            stopped = True
            print(f"[ntc] time cap {args.time_cap}s hit after {len(losses) if losses else step+1} steps", flush=True)
            break

    after_ret = eval_ids_own(model, val_ids, device=dev)
    ret_delta = float(after_ret["nll"] - base_ret["nll"])
    accepted = ret_delta <= float(args.ret_tol)
    snap_zero = {(i, name): (m.A.detach().clone(), torch.zeros_like(m.B))
                 for i, name, m in delta_lora_modules(model)}
    adapter_path = None
    adapter_sha = None
    raw_rejected_path = None
    if not accepted:
        if args.save_rejected:
            raw_meta = {"condition": args.condition, "rejected_by_retention_guard": True,
                        "retention_nll_delta": round(ret_delta, 5),
                        "tolerance": float(args.ret_tol), "steps": int(args.steps),
                        "rank": int(args.rank), "layers": int(args.layers)}
            raw_out = Path(str(args.adapter_out or (ADAPTER_DIR / f"{args.condition}_c{args.cycle}.pt")))
            raw_path = raw_out.with_name(raw_out.stem + "_rejected.pt")
            raw_rejected_path = save_delta_lora(model, raw_path, meta=raw_meta)
        restore_delta(model, snap_zero)
        print(f"[ntc] RETENTION FAIL delta={ret_delta:+.4f} > tol {args.ret_tol}; rolled back to zero", flush=True)
    else:
        meta_out = {
            "condition": args.condition, "teacher": "natural train-stream cloze (gold natural continuation)",
            "trace_pool": len(items), "traces": len(traces), "trace_kinds": kind_counts,
            "steps": int(args.steps), "steps_run": int(n_steps_run),
            "rank": int(args.rank), "layers": int(args.layers), "params": n_params,
            "lr": float(args.lr), "anchor": float(args.anchor),
            "batch_trace": int(args.batch_trace), "batch_replay": int(args.batch_replay),
            "retention_nll_delta": round(ret_delta, 5),
            "val_guard_tokens": len(val_ids),
            "base_checkpoint_sha256": gs.sha256_file(CKPT),
            "sleep_lora_sha256": gs.sha256_file(SLEEP_LORA) if SLEEP_LORA.exists() else None,
        }
        out_path = Path(args.adapter_out or (ADAPTER_DIR / f"{args.condition}_c{args.cycle}.pt"))
        adapter_path = save_delta_lora(model, out_path, meta=meta_out)
        adapter_sha = gs.sha256_file(adapter_path)
        print(f"[ntc] accepted ret_delta={ret_delta:+.5f}; saved {adapter_path}", flush=True)

    res = {
        "schema": "natural_trace_consolidation_train_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "condition": args.condition,
        "cycle": int(args.cycle),
        "elapsed_seconds": round(time.time() - t0, 2),
        "device": str(dev),
        "frozen_tasks_sha256": tasks_sha,
        "frozen_tasks_untouched": gs.sha256_file(gs.TASKS_PATH) == meta.get("tasks_sha256"),
        "trace_source": {"stream": "corpus_v2/v2_16k/train.bin", "tokens_available": int(n_src),
                         "pool_requested": int(args.trace_pool), "pool_built": len(items),
                         "unique_answer_words": len({it["word"] for it in items})},
        "traces": {"condition": args.condition, "total": len(traces), "kinds": kind_counts},
        "lora": {"layers": int(args.layers), "rank": int(args.rank), "targets": list(LORA_TARGETS),
                 "modules": int(n_mod), "params": n_params,
                 "steps": int(args.steps), "steps_run": int(n_steps_run),
                 "lr": float(args.lr), "anchor": float(args.anchor),
                 "replay_weight": float(args.replay_weight),
                 "batch_trace": int(args.batch_trace), "batch_replay": int(args.batch_replay),
                 "time_cap": float(args.time_cap), "stopped_early_time_cap": bool(stopped),
                 "init_adapter": str(args.init_adapter) if args.init_adapter else None},
        "retention_guard": {
            "val_tokens": len(val_ids), "before_nll": round(float(base_ret["nll"]), 5),
            "after_nll": round(float(after_ret["nll"]), 5), "delta_nll": round(ret_delta, 5),
            "tolerance": float(args.ret_tol), "accepted": bool(accepted),
            "rolled_back": not bool(accepted),
        },
        "trace_loss_first": losses[0] if losses else None,
        "trace_loss_last10": (round(sum(losses[-10:]) / len(losses[-10:]), 4) if losses else None),
        "replay_loss_first": replay_losses[0] if replay_losses else None,
        "replay_loss_last10": (round(sum(replay_losses[-10:]) / len(replay_losses[-10:]), 4)
                               if replay_losses else None),
        "adapter_path": (str(Path(adapter_path).relative_to(ROOT)) if adapter_path else None),
        "adapter_sha256": adapter_sha,
        "raw_rejected_adapter_path": (str(Path(raw_rejected_path).relative_to(ROOT))
                                      if raw_rejected_path else None),
        "notes": [
            "Traces are natural cloze / natural-context QA items mined ONLY from the corpus_v2 train token stream; "
            "the six frozen unseen general-semantics books are never read for training.",
            "Base is the frozen 16k cortex with its sibling sleep_lora loaded (same base as the frozen baseline).",
            "Delta LoRA (last 2 blocks, qkv+o_proj, rank 16, 98,304 params) is stacked on the frozen base; B=0 is identity.",
            "Retention guard: val.bin NLL delta must be <= tolerance; rejected adapters roll back to zero.",
        ],
    }
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[ntc] wrote {args.out} elapsed={res['elapsed_seconds']}s accepted={accepted}", flush=True)
    return res


# ================================================================ evaluation

def score_frozen_suite(cortex, families=("cloze_open", "cloze_mc", "paraphrase", "lm_block")):
    """Score the frozen general-semantics suite; returns per-family row lists."""
    from eval_general_semantics import LmScorer
    scorer = LmScorer(cortex)
    tasks, _meta = load_frozen_tasks()
    out = {}
    for fam in families:
        ts = [t for t in tasks if t["family"] == fam]
        if fam == "cloze_open":
            rows = []
            for t in ts:
                pid = gs.encode(t["prompt"])
                aid = gs.encode(t["answer"])
                r = scorer.score_span(pid, aid)
                rows.append({"id": t["id"], "book": t["book"], "item_id": t["item_id"],
                             "correct": r["span_exact_top1"], "first_token_top1": r["first_token_top1"],
                             "nll": r["nll"], "n_tokens": r["n_tokens"],
                             "nll_per_token": r["nll_per_token"], "pred_id": r["pred_id"],
                             "pred": gs.decode([r["pred_id"]]) if r["pred_id"] is not None else ""})
            out[fam] = rows
        elif fam == "cloze_mc":
            rows = []
            for t in ts:
                pid = gs.encode(t["prompt"])
                cids = [gs.encode(c) for c in t["candidates"]]
                ans = int(t["answer"])
                rr, best = scorer.score_candidates(pid, cids)
                rows.append({"id": t["id"], "book": t["book"], "item_id": t["item_id"],
                             "correct": int(best == ans), "nll": rr[ans]["nll"],
                             "n_tokens": rr[ans]["n"], "nll_per_token": rr[ans]["nll_per_token"],
                             "pred_id": best, "pred": t["candidates"][best].strip(),
                             "gold": t["candidates"][ans].strip(), "choices": t["candidates"],
                             "choice_nll": [x["nll"] for x in rr]})
            out[fam] = rows
        elif fam == "paraphrase":
            rows = []
            for t in ts:
                pid = gs.encode(t["prompt"])
                aid = gs.encode(t["answer"])
                r = scorer.score_span(pid, aid)
                rows.append({"id": t["id"], "book": t["book"], "variant": t["variant"],
                             "item_id": t["item_id"], "correct": r["span_exact_top1"],
                             "first_token_top1": r["first_token_top1"], "nll": r["nll"],
                             "n_tokens": r["n_tokens"], "nll_per_token": r["nll_per_token"],
                             "pred_id": r["pred_id"],
                             "pred": gs.decode([r["pred_id"]]) if r["pred_id"] is not None else ""})
            out[fam] = rows
        elif fam == "lm_block":
            rows = []
            for t in ts:
                ids = [int(x) for x in t["ids"]]
                nll_sum = 0.0; ntok = 0; top1 = 0; nbytes = 0
                for st in range(0, len(ids), CTX):
                    win = ids[st:st + CTX]
                    if len(win) < 2:
                        break
                    logits = scorer._logits(win[:-1])
                    logp = torch.log_softmax(logits, dim=-1)
                    tgt = win[1:]
                    nll_sum += float(-sum(float(logp[i, tk]) for i, tk in enumerate(tgt)))
                    am = logits.argmax(-1).tolist()
                    top1 += int(sum(1 for a, tk in zip(am, tgt) if a == tk))
                    ntok += len(tgt)
                    nbytes += len(gs.decode(tgt).encode("utf-8"))
                rows.append({"id": t["id"], "book": t["book"], "nll": nll_sum,
                             "n_tokens": ntok, "n_bytes": nbytes,
                             "nll_per_token": nll_sum / max(ntok, 1),
                             "bpb": nll_sum / max(nbytes, 1) / math.log(2),
                             "top1": top1 / max(ntok, 1), "top1_k": top1})
            out[fam] = rows
        else:
            raise ValueError(f"unknown family {fam}")
    return out


@torch.inference_mode()
def score_wm_retrieval(cortex, tok, dev, max_per_kind: int = 12):
    """Fixed working-memory hard-test subset (prior consolidation subset: first 12/kind)."""
    test_all = load_wm_split("test")
    by_kind = {}
    for t in test_all:
        by_kind.setdefault(t["kind"], []).append(t)
    tasks = []
    for k in sorted(by_kind):
        tasks.extend(by_kind[k][:int(max_per_kind)])
    tasks = tasks[:72]
    model = cortex.model
    rows = []
    for t in tasks:
        prompt = make_memory_prompt(t["note"], t["query"], "D")
        scores, _ = lm_candidate_scores(model, tok, prompt, t["candidates"], dev)
        pred = int(max(range(len(scores)), key=lambda j: scores[j]))
        ans = int(t["answer"])
        rows.append({"id": t["id"], "kind": t["kind"], "correct": int(pred == ans),
                     "gold_mean_logprob": float(scores[ans]),
                     "pred": int(pred)})
    return rows


def _rel(p):
    try:
        return str(Path(p).resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(p)


def eval_state(args):
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(TOK_PATH))
    tasks, meta = load_frozen_tasks()
    tasks_sha = gs.sha256_file(gs.TASKS_PATH)
    cortex = OwnCortex(CKPT, device=dev)
    n_mod = add_delta_lora_last_layers(cortex.model, layers=int(args.layers),
                                       rank=int(args.rank), alpha=2.0 * int(args.rank),
                                       targets=LORA_TARGETS)
    adapter_path = None
    if args.adapter and args.adapter.lower() != "base":
        cand = Path(args.adapter)
        if not cand.exists():
            cand = ROOT / args.adapter
        adapter_path = str(cand.resolve())
        load_delta_lora(cortex.model, adapter_path)
    else:
        zero_delta(cortex.model)
    cortex.model.eval()
    print(f"[ntc-eval] state={args.name} adapter={adapter_path} modules={n_mod} "
          f"sleep_lora={cortex.lora_loaded} max_ctx={cortex.max_ctx} ({time.time()-t0:.1f}s)", flush=True)

    families = [f.strip() for f in args.families.split(",") if f.strip()]
    fam_rows = score_frozen_suite(cortex, families)
    print(f"[ntc-eval] frozen suite scored ({time.time()-t0:.1f}s)", flush=True)
    ret_rows = None
    if not args.skip_wm:
        ret_rows = score_wm_retrieval(cortex, tok, dev, max_per_kind=int(args.wm_per_kind))
        print(f"[ntc-eval] wm retrieval subset scored n={len(ret_rows)} ({time.time()-t0:.1f}s)", flush=True)
    res = {
        "schema": "natural_trace_consolidation_eval_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "name": args.name,
        "elapsed_seconds": round(time.time() - t0, 2),
        "device": str(dev),
        "adapter_path": _rel(adapter_path) if adapter_path else None,
        "adapter_sha256": gs.sha256_file(adapter_path) if adapter_path else None,
        "frozen_tasks_sha256": tasks_sha,
        "frozen_tasks_untouched": tasks_sha == meta.get("tasks_sha256"),
        "base_checkpoint_sha256": gs.sha256_file(CKPT),
        "sleep_lora_loaded": bool(cortex.lora_loaded),
        "sleep_lora_path": _rel(cortex.lora_path) if cortex.lora_path else None,
        "sleep_lora_sha256": gs.sha256_file(cortex.lora_path) if cortex.lora_path else None,
        "families": fam_rows,
        "wm_retrieval": ret_rows,
    }
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[ntc-eval] wrote {args.out} elapsed={res['elapsed_seconds']}s", flush=True)
    return res


# ================================================================ summarize

def _lm_block_summary(rows):
    nll = sum(r["nll"] for r in rows)
    ntok = sum(r["n_tokens"] for r in rows)
    nbytes = sum(r["n_bytes"] for r in rows)
    topk = sum(r["top1_k"] for r in rows)
    return {"n_blocks": len(rows), "n_tokens": ntok, "n_bytes": nbytes,
            "bpb": round(nll / max(nbytes, 1) / math.log(2), 4),
            "nll_per_token": round(nll / max(ntok, 1), 4),
            "top1": round(topk / max(ntok, 1), 4)}


def _block_bootstrap(rows, base_by_id, field, n_boot: int = 2000, seed: int = 1234):
    books = sorted({r["book"] for r in rows})
    by_book = {b: [r for r in rows if r["book"] == b] for b in books}
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        sample = [rng.choice(books) for _ in books]
        vals = []
        for b in sample:
            for r in by_book[b]:
                br = base_by_id.get(r["id"])
                if br is None or r.get(field) is None or br.get(field) is None:
                    continue
                vals.append(float(r[field]) - float(br[field]))
        if vals:
            diffs.append(float(np.mean(vals)))
    if not diffs:
        return None
    return [round(float(np.quantile(diffs, 0.025)), 4), round(float(np.quantile(diffs, 0.975)), 4)]


def summarize_one(eval_res, base_eval, retrieval_key="wm_retrieval"):
    fams = {}
    base_fams = base_eval["families"]
    for fam, rows in eval_res["families"].items():
        base_rows = base_fams.get(fam) or []
        base_by_id = {r["id"]: r for r in base_rows}
        if fam == "lm_block":
            summ = _lm_block_summary(rows)
            bsum = _lm_block_summary(base_rows)
            summ["base"] = bsum
            summ["deltas"] = {
                "bpb": round(summ["bpb"] - bsum["bpb"], 4),
                "nll_per_token": round(summ["nll_per_token"] - bsum["nll_per_token"], 4),
                "top1": round(summ["top1"] - bsum["top1"], 4),
            }
            summ["bpb_delta_ci"] = _block_bootstrap(rows, base_by_id, "bpb")
            summ["nll_delta_ci"] = _block_bootstrap(rows, base_by_id, "nll_per_token")
            summ["top1_delta_ci"] = _block_bootstrap(rows, base_by_id, "top1")
        else:
            has_acc = any(r.get("correct") is not None for r in rows)
            summ = summarize_rows(rows, base_by_id, acc_field="correct", has_acc=has_acc)
            base_s = summarize_rows(base_rows, None, acc_field="correct", has_acc=has_acc) if base_rows else {}
            summ["base"] = {k: base_s.get(k) for k in ("n", "k", "acc", "first_token_acc",
                                                       "nll_per_token_mean", "acc_wilson",
                                                       "first_token_wilson", "macro_per_book")
                            if k in base_s}
            summ.pop("rows", None)
            # compact per-task comparison payload for downstream pairing
            summ["rows_n"] = len(rows)
        fams[fam] = summ
    out = {"name": eval_res.get("name"), "adapter_path": eval_res.get("adapter_path"),
           "adapter_sha256": eval_res.get("adapter_sha256"),
           "families": fams}
    if eval_res.get("wm_retrieval") is not None and base_eval.get("wm_retrieval") is not None:
        rows = eval_res["wm_retrieval"]
        brows = {r["id"]: r for r in base_eval["wm_retrieval"]}
        n = len(rows)
        k = sum(r["correct"] for r in rows)
        kb = sum(brows[r["id"]]["correct"] for r in rows if r["id"] in brows)
        glp = float(np.mean([r["gold_mean_logprob"] for r in rows]))
        glpb = float(np.mean([brows[r["id"]]["gold_mean_logprob"] for r in rows if r["id"] in brows]))
        up = sum(1 for r in rows if r["correct"] > brows[r["id"]]["correct"])
        dn = sum(1 for r in rows if r["correct"] < brows[r["id"]]["correct"])
        out["wm_retrieval"] = {
            "n": n, "k": k, "top1": round(k / max(n, 1), 4),
            "base_k": kb, "base_top1": round(kb / max(n, 1), 4),
            "top1_delta": round((k - kb) / max(n, 1), 4),
            "gold_mean_logprob": round(glp, 4), "base_gold_mean_logprob": round(glpb, 4),
            "gold_logprob_delta": round(glp - glpb, 4),
            "flips_up": up, "flips_down": dn,
            "mcnemar_p": round(gs.mcnemar_exact(up, dn), 4),
            "top1_wilson": gs.wilson(k, n),
        }
    return out


def _cluster_boot_paired(ra, rb, common, field, n_boot: int = 2000, seed: int = 99):
    """Book-cluster bootstrap of mean(ra[field] - rb[field]) over paired task rows."""
    pairs_by_book = {}
    for k in common:
        if ra[k].get(field) is None or rb[k].get(field) is None:
            continue
        b = str(ra[k].get("book") or "?")
        pairs_by_book.setdefault(b, []).append(float(ra[k][field]) - float(rb[k][field]))
    if not pairs_by_book:
        return None, None
    books = sorted(pairs_by_book)
    rng = random.Random(seed)
    vals = []
    for _ in range(int(n_boot)):
        sample = [rng.choice(books) for _ in books]
        diffs = []
        for b in sample:
            diffs.extend(pairs_by_book[b])
        if diffs:
            vals.append(float(np.mean(diffs)))
    all_diffs = [x for b in books for x in pairs_by_book[b]]
    mean = float(np.mean(all_diffs))
    if not vals:
        return round(mean, 4), None
    return round(mean, 4), [round(float(np.quantile(vals, 0.025)), 4),
                            round(float(np.quantile(vals, 0.975)), 4)]


def paired_vs_control(eval_a, eval_bp, fam):
    """Paired accuracy / NLL differences of two model states on the same frozen rows."""
    ra = {r["id"]: r for r in eval_a["families"].get(fam, [])}
    rb = {r["id"]: r for r in eval_bp["families"].get(fam, [])}
    common = [k for k in ra if k in rb]
    if not common:
        return None
    if fam == "lm_block":
        def agg(side):
            nll = sum(side[k]["nll"] for k in common)
            ntok = sum(side[k]["n_tokens"] for k in common)
            nbytes = sum(side[k]["n_bytes"] for k in common)
            return {"bpb": round(nll / max(nbytes, 1) / math.log(2), 4),
                    "nll_per_token": round(nll / max(ntok, 1), 4)}
        a, b = agg(ra), agg(rb)
        # book-cluster bootstrap over the 12 blocks
        books = sorted({str(ra[k].get("book")) for k in common})
        rng = random.Random(99)
        bpb_d, nll_d = [], []
        for _ in range(2000):
            sample = [rng.choice(books) for _ in books]
            ks = [k for k in common if str(ra[k].get("book")) in set(sample)]
            # weight by book sampling multiplicity
            mult = {bk: sample.count(bk) for bk in set(sample)}
            nll_a = sum(ra[k]["nll"] * mult.get(str(ra[k].get("book")), 0) for k in common)
            nll_b = sum(rb[k]["nll"] * mult.get(str(rb[k].get("book")), 0) for k in common)
            nb_a = sum(ra[k]["n_bytes"] * mult.get(str(ra[k].get("book")), 0) for k in common)
            nb_b = sum(rb[k]["n_bytes"] * mult.get(str(rb[k].get("book")), 0) for k in common)
            nt_a = sum(ra[k]["n_tokens"] * mult.get(str(ra[k].get("book")), 0) for k in common)
            nt_b = sum(rb[k]["n_tokens"] * mult.get(str(rb[k].get("book")), 0) for k in common)
            bpb_d.append(nll_a / max(nb_a, 1) / math.log(2) - nll_b / max(nb_b, 1) / math.log(2))
            nll_d.append(nll_a / max(nt_a, 1) - nll_b / max(nt_b, 1))
        def ci(x):
            return [round(float(np.quantile(x, 0.025)), 4), round(float(np.quantile(x, 0.975)), 4)]
        return {"n": len(common), "a": a, "b": b,
                "delta_a_minus_b": {k: round(a[k] - b[k], 4) for k in a},
                "bpb_delta_ci": ci(bpb_d), "nll_delta_ci": ci(nll_d)}
    d_acc = [float(ra[k]["correct"]) - float(rb[k]["correct"]) for k in common
             if ra[k].get("correct") is not None and rb[k].get("correct") is not None]
    up = sum(1 for x in d_acc if x > 0)
    dn = sum(1 for x in d_acc if x < 0)
    acc_mean, acc_ci = _cluster_boot_paired(ra, rb, common, "correct", seed=99)
    nll_mean, nll_ci = _cluster_boot_paired(ra, rb, common, "nll_per_token", seed=101)
    return {"n": len(common),
            "acc_delta_a_minus_b": acc_mean, "acc_delta_ci": acc_ci,
            "nll_delta_a_minus_b": nll_mean, "nll_delta_ci": nll_ci,
            "flips_up": up, "flips_down": dn,
            "mcnemar_p": round(gs.mcnemar_exact(up, dn), 4)}


def summarize_all(args):
    t0 = time.time()
    base = json.loads(Path(args.base_eval).read_text(encoding="utf-8"))
    states = {"base": base}
    for spec in args.evals:
        name, path = spec.split("=", 1)
        states[name] = json.loads(Path(path).read_text(encoding="utf-8"))
    train_meta = {}
    for spec in args.trains:
        name, path = spec.split("=", 1)
        train_meta[name] = json.loads(Path(path).read_text(encoding="utf-8"))
    summaries = {name: summarize_one(res, base) for name, res in states.items() if name != "base"}

    # verify base reproduces the frozen baseline summary
    frozen = json.loads((ROOT / "general_semantics_baseline_results.json").read_text(encoding="utf-8"))
    base_check = {}
    for fam in ("cloze_open", "cloze_mc", "paraphrase", "lm_block"):
        fr = frozen["baselines"][fam]["baselines"]["base_lm"]
        mine = summarize_one(base, base)["families"].get(fam)
        if not mine:
            continue
        if fam == "lm_block":
            base_check[fam] = {"frozen": {"bpb": fr["bpb"], "nll_per_token": fr["nll_per_token"],
                                          "top1": fr["top1"]},
                               "rerun": {"bpb": mine["bpb"], "nll_per_token": mine["nll_per_token"],
                                         "top1": mine["top1"]},
                               "matches": abs(mine["bpb"] - fr["bpb"]) <= 0.002}
        else:
            base_check[fam] = {"frozen_k": fr.get("k"), "frozen_acc": fr.get("acc"),
                               "frozen_nll": fr.get("nll_per_token_mean"),
                               "rerun_k": mine.get("k"), "rerun_acc": mine.get("acc"),
                               "rerun_nll": mine.get("nll_per_token_mean"),
                               "matches": (mine.get("k") == fr.get("k")
                                           and abs((mine.get("nll_per_token_mean") or 0)
                                                   - (fr.get("nll_per_token_mean") or 0)) <= 0.002)}

    controls = [c for c in states if c != "base" and (c.startswith("shuffled") or c.startswith("replay_only"))]
    comparisons = {}
    for name, res in states.items():
        if name == "base":
            continue
        cps = {"vs_base": summarize_one(res, base)}
        for c in controls:
            if c == name:
                continue
            cps[f"vs_{c}"] = {}
            for fam in res["families"]:
                if fam in states[c]["families"]:
                    pv = paired_vs_control(res, states[c], fam)
                    if pv:
                        cps[f"vs_{c}"][fam] = pv
        comparisons[name] = cps

    # matched controls per condition (shuffled control with the same trace format + replay-only)
    def matched_controls(name):
        out = []
        cycle = "c" + name.rsplit("_c", 1)[-1] if "_c" in name else "c2"
        if "qa_mixed" in name and not name.startswith("shuffled"):
            out.append("shuffled_qa_mixed_" + cycle)
        elif name.startswith("natural"):
            out.append("shuffled_" + cycle)
        out.append("replay_only_" + cycle)
        return [c for c in out if c in states and c != name]

    # pre-registered verdict logic (a generic NLL calibration shift is NOT semantic progress)
    verdicts = {}
    for name, summ in summaries.items():
        if name in controls:
            verdicts[name] = {"role": "control", "accepted": False,
                              "verdict": "CONTROL state (diagnostic only; not an acceptance candidate)"}
            continue
        tr = train_meta.get(name, {})
        guard = tr.get("retention_guard", {})
        retention_ok = bool(guard.get("accepted", False))
        lb = summ["families"].get("lm_block")
        lb_ok = True
        if lb:
            lb_ok = lb["deltas"]["bpb"] <= 0.01
        wm = summ.get("wm_retrieval")
        wm_ok = True
        if wm:
            wm_ok = (wm["top1_delta"] >= -0.02 and wm["gold_logprob_delta"] >= -0.05)
        gains = {}
        any_nll_shift = False
        any_nll_signal = False
        any_acc_signal = False
        content_specific_gain = False
        generic_nll_only = False
        mcs = matched_controls(name)
        for fam in ("cloze_open", "cloze_mc", "paraphrase"):
            f = summ["families"].get(fam)
            if not f or not f.get("base"):
                continue
            d_acc = round((f.get("acc") or 0) - f["base"].get("acc", 0), 4)
            ci = f.get("paired_diff_ci")
            d_nll = f.get("nll_delta_vs_base")
            nci = f.get("nll_delta_ci")
            base_nll = float(f["base"].get("nll_per_token_mean") or 0.0)
            acc_gain = bool(ci is not None and ci[0] > 0)
            nll_shift = bool(nci is not None and nci[1] < -0.01 and d_nll is not None and d_nll <= -0.01)
            # material NLL gain: >= 0.10 nats AND >= 2% relative, and never NLL-only on the
            # paraphrase floor (where accuracy is 0/144 and any NLL drop is calibration).
            nll_gain = bool(nll_shift and fam != "paraphrase"
                            and d_nll <= -0.10
                            and base_nll > 0 and abs(d_nll) / base_nll >= 0.02)
            any_acc_signal = any_acc_signal or (d_acc > 0)
            any_nll_shift = any_nll_shift or nll_shift
            any_nll_signal = any_nll_signal or nll_gain
            ctrl_check = {}
            content_ok = True
            if acc_gain or nll_gain:
                for c in mcs:
                    pv = comparisons[name][f"vs_{c}"].get(fam)
                    if not pv:
                        content_ok = False
                        continue
                    ctrl_check[c] = {"acc_delta": pv.get("acc_delta_a_minus_b"),
                                     "acc_ci": pv.get("acc_delta_ci"),
                                     "nll_delta": pv.get("nll_delta_a_minus_b"),
                                     "nll_ci": pv.get("nll_delta_ci")}
                    if nll_gain:
                        # material NLL gain must be clearly larger than the matched control's shift
                        ok_n = (pv.get("nll_delta_a_minus_b") is not None
                                and pv["nll_delta_a_minus_b"] <= -0.05
                                and pv.get("nll_delta_ci") is not None
                                and pv["nll_delta_ci"][1] < -0.02)
                        if not ok_n:
                            content_ok = False
                    if acc_gain:
                        ok_a = (pv.get("acc_delta_a_minus_b") is not None
                                and pv["acc_delta_a_minus_b"] > 0
                                and pv.get("acc_delta_ci") is not None
                                and pv["acc_delta_ci"][0] > 0)
                        if not ok_a:
                            content_ok = False
            gains[fam] = {"acc_delta": d_acc, "paired_diff_ci": ci, "nll_delta": d_nll,
                          "nll_delta_ci": nci, "nll_shift_detected": nll_shift,
                          "acc_gain_sig": acc_gain, "nll_gain_sig": nll_gain,
                          "control_check": ctrl_check,
                          "content_specific": bool((acc_gain or nll_gain) and content_ok)}
            if gains[fam]["content_specific"]:
                content_specific_gain = True
        lb_gain = bool(lb and lb["deltas"]["bpb"] <= -0.01
                       and lb.get("bpb_delta_ci") and lb["bpb_delta_ci"][1] < 0)
        lb_content = False
        lb_ctrl = {}
        if lb_gain:
            for c in mcs:
                pv = comparisons[name][f"vs_{c}"].get("lm_block")
                if pv:
                    lb_ctrl[c] = pv.get("delta_a_minus_b")
                    if not (pv["delta_a_minus_b"].get("bpb", 0) <= -0.01):
                        lb_gain_ok = False
            lb_content = lb_gain and all(v.get("bpb", 0) <= -0.01 for v in lb_ctrl.values())
            content_specific_gain = content_specific_gain or bool(lb_content)
        if (any_nll_shift or any_acc_signal) and not content_specific_gain:
            generic_nll_only = True
        accepted = bool(retention_ok and lb_ok and wm_ok and content_specific_gain)
        verdicts[name] = {
            "retention_guard_accepted": retention_ok,
            "old_text_lm_block_ok": bool(lb_ok),
            "wm_retrieval_ok": bool(wm_ok),
            "any_acc_signal": bool(any_acc_signal),
            "any_nll_shift": bool(any_nll_shift),
            "any_material_nll_gain": bool(any_nll_signal),
            "content_specific_gain": bool(content_specific_gain),
            "generic_nll_shift_only": bool(generic_nll_only),
            "matched_controls": mcs,
            "gains": gains,
            "lm_block_gain": {"bpb_delta": lb["deltas"]["bpb"] if lb else None,
                              "bpb_delta_ci": lb.get("bpb_delta_ci") if lb else None,
                              "content_specific": bool(lb_content), "control_check": lb_ctrl},
            "accepted": accepted,
            "verdict": ("ACCEPT: material content-specific heldout natural gain, retention-safe"
                        if accepted else
                        ("NULL/NEGATIVE: generic NLL shift only (no content-specific top-1 or NLL gain over controls), retention-safe"
                         if retention_ok and lb_ok and wm_ok and generic_nll_only else
                         "NULL/NEGATIVE: no material heldout natural gain meeting pre-registered bar"
                         if retention_ok and lb_ok and wm_ok else
                         "REJECTED: retention/old-text/retrieval guard failure")),
        }

    out = {
        "schema": "natural_trace_consolidation_results_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen_tasks_sha256": gs.sha256_file(gs.TASKS_PATH),
        "frozen_tasks_untouched": (base.get("frozen_tasks_untouched")
                                   and gs.sha256_file(gs.TASKS_PATH)
                                   == json.loads(gs.TASKS_META_PATH.read_text(encoding="utf-8")).get("tasks_sha256")),
        "base_reproduces_frozen_baseline": base_check,
        "train": {k: {kk: v[kk] for kk in ("condition", "cycle", "elapsed_seconds", "traces",
                                           "lora", "retention_guard", "trace_loss_first",
                                           "trace_loss_last10", "replay_loss_first",
                                           "replay_loss_last10", "adapter_path", "adapter_sha256",
                                           "trace_source") if kk in v}
                  for k, v in train_meta.items()},
        "state_summaries": summaries,
        "paired_comparisons": comparisons,
        "verdicts": verdicts,
        "preregistered_bar": {
            "retention_guard": "val.bin (first 2048 tokens) NLL delta <= +0.01, else rollback",
            "old_text_retention": "lm_block BPB delta <= +0.01",
            "retrieval_retention": "fixed WM hard-test subset (72 tasks) top1 delta >= -0.02 and "
                                   "gold mean logprob delta >= -0.05",
            "material_gain": "any family accuracy paired-CI lower bound > 0; or a material NLL-per-token gain "
                             "(delta <= -0.10 nats AND <= -2% relative, CI upper < -0.02) on cloze_open/cloze_mc "
                             "(never NLL-only on the 0/144 paraphrase floor); or lm_block BPB <= -0.01 with CI < 0",
            "content_specific": "every material gain must survive matched shuffled/replay-only controls: "
                                "natural-vs-control NLL delta <= -0.05 with CI upper < -0.02 (or accuracy delta > 0 "
                                "with CI lower > 0); a generic NLL calibration shift seen in shuffled traces is NOT progress",
        },
        "notes": [
            "Natural traces are mined only from corpus_v2/v2_16k/train.bin; frozen unseen books are eval-only.",
            "Base evaluation uses the same cortex as the frozen baseline (checkpoint + sibling sleep_lora).",
            "Reported CIs: Wilson for single accuracies, exact McNemar, 2,000-resample book-cluster bootstrap "
            "for paired accuracy/NLL deltas; lm_block bootstrap resamples books.",
            "Any adapter rejected by the retention guard is rolled back to zero; its evaluation equals base.",
        ],
    }
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[ntc-sum] wrote {args.out} ({time.time()-t0:.1f}s)")
    for name, v in verdicts.items():
        print(f"[ntc-sum] {name}: {v['verdict']}")
        for fam in ("cloze_open", "cloze_mc", "paraphrase"):
            f = summaries[name]["families"].get(fam)
            if f and f.get("base"):
                print(f"    {fam:11s} acc {f['base'].get('acc')}->{f.get('acc')} "
                      f"delta={round((f.get('acc') or 0)-(f['base'].get('acc') or 0),4)} "
                      f"ci={f.get('paired_diff_ci')} nll_delta={f.get('nll_delta_vs_base')} "
                      f"nci={f.get('nll_delta_ci')}")
        if summaries[name]["families"].get("lm_block"):
            lb = summaries[name]["families"]["lm_block"]
            print(f"    lm_block    bpb {lb['base']['bpb']}->{lb['bpb']} delta={lb['deltas']['bpb']} "
                  f"ci={lb.get('bpb_delta_ci')} top1_delta={lb['deltas']['top1']}")
        if summaries[name].get("wm_retrieval"):
            wm = summaries[name]["wm_retrieval"]
            print(f"    wm_retrieval top1 {wm['base_top1']}->{wm['top1']} delta={wm['top1_delta']} "
                  f"glp_delta={wm['gold_logprob_delta']} p={wm['mcnemar_p']}")
    return out


# ================================================================ CLI

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    tp = sub.add_parser("train")
    tp.add_argument("--condition", required=True,
                    choices=["natural", "qa_mixed", "shuffled", "shuffled_qa_mixed", "replay_only"])
    tp.add_argument("--cycle", type=int, default=1)
    tp.add_argument("--trace-pool", type=int, default=700)
    tp.add_argument("--steps", type=int, default=60)
    tp.add_argument("--lr", type=float, default=1e-4)
    tp.add_argument("--anchor", type=float, default=0.01)
    tp.add_argument("--batch-trace", type=int, default=3)
    tp.add_argument("--batch-replay", type=int, default=2)
    tp.add_argument("--replay-weight", type=float, default=0.5)
    tp.add_argument("--rank", type=int, default=16)
    tp.add_argument("--layers", type=int, default=2)
    tp.add_argument("--ret-tol", type=float, default=RET_TOL_DEFAULT)
    tp.add_argument("--time-cap", type=float, default=95.0)
    tp.add_argument("--init-adapter", default=None)
    tp.add_argument("--save-rejected", action="store_true",
                    help="diagnostic only: save the guard-rejected raw adapter (never counted as accepted)")
    tp.add_argument("--adapter-out", default=None)
    tp.add_argument("--out", default=None)
    tp.set_defaults(func=train_condition)

    ep = sub.add_parser("eval")
    ep.add_argument("--name", required=True)
    ep.add_argument("--adapter", default="base")
    ep.add_argument("--families", default="cloze_open,cloze_mc,paraphrase,lm_block")
    ep.add_argument("--rank", type=int, default=16)
    ep.add_argument("--layers", type=int, default=2)
    ep.add_argument("--wm-per-kind", type=int, default=12)
    ep.add_argument("--skip-wm", action="store_true")
    ep.add_argument("--out", required=True)
    ep.set_defaults(func=eval_state)

    sp = sub.add_parser("summarize")
    sp.add_argument("--base-eval", required=True)
    sp.add_argument("--evals", nargs="+", default=[], help="name=path ...")
    sp.add_argument("--trains", nargs="+", default=[], help="name=path ...")
    sp.add_argument("--out", default=str(OUT_JSON))
    sp.set_defaults(func=summarize_all)

    args = ap.parse_args()
    if args.cmd == "train" and args.out is None:
        args.out = str(RESULTS_DIR / f"train_{args.condition}_c{args.cycle}.json")
    args.func(args)


if __name__ == "__main__":
    main()
