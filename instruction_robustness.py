"""instruction_robustness.py — instruction / paraphrase robustness on frozen GS suite v1.

Diagnosis 027e942: the frozen `paraphrase` split (72 cloze items x two question
wrappers A/B) sits at 0/144 for base + every mechanism tested; NLL 11.56 vs 6.42
bare prefix (+5.14 nats) and A/B agreement 1.0.  This script tests whether that
template-OOD gap can be closed without regressing bare-prefix performance.

Approaches (all evaluated on the frozen suite, immutable + sha-checked):
  * LoRA SFT (`train-lora`) on instruction -> answer traces rendered from
    corpus_v2/v2_16k/train.bin only, with MULTIPLE reworded question templates
    distinct from the frozen A/B strings; held-out templates + held-out items for
    internal validation; replay + L2 anchor + val.bin retention guard (+0.02).
  * Instruction-conditioned readout head (`train-head`): small low-rank + bias
    residual on the frozen cortex logits, applied ONLY when the prompt ends with
    the exact `Answer:` token suffix, so bare-prompt / lm_block / val behaviour is
    bit-identical by construction.
  * Few-shot / in-context format demonstration (`baselines`, no weights changed).
  * Template canonicalisation / wrapper removal (`baselines`): explicitly reported
    as a wrapper-removal cheat baseline (recovers bare-prefix performance).
  * Controls: null/blank adapter (= base), shuffled-answer LoRA/head, wrong-wrapper
    LoRA (wrong instructions, correct answers) and wrong-wrapper evaluation probes.

Subcommands:
  build       build + cache train/val instruction traces (train.bin only, CPU)
  train-lora  train one LoRA condition, apply retention guard, save JSON + adapter
  train-head  train one instruction-conditioned readout head (+ shuffled control)
  eval        score one model state (base / LoRA adapter / head) on all evals
  baselines   wrapper-strip cheat, few-shot demonstrations, parser audit
  summarize   merge everything into `instruction_robustness_results.json` + verdicts

All frozen benchmark files are read-only; never mutate them.
"""
from __future__ import annotations

import argparse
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
import natural_trace_consolidation as ntc
from cortex_v2 import OwnCortex
from eval_general_semantics import (
    load_tasks as load_frozen_tasks,
    summarize_rows,
    paraphrase_agreement,
)

CKPT = gs.CHECKPOINT
TRAIN_BIN = gs.TRAIN_BIN
VAL_BIN = gs.VAL_BIN
TOK_PATH = gs.TOKENIZER_PATH
ART_DIR = ROOT / "runs" / "metal_16k" / "instruction_robustness"
TRACE_CACHE = ART_DIR / "traces_v1.json"
RESULTS_DIR = ROOT / "instruction_robustness_results"
OUT_JSON = ROOT / "instruction_robustness_results.json"

SEED = 20261223
CTX = 256
MAX_ANSWER_TOKENS = 3
TRACE_SOURCE_TOKENS = 12_000_000
N_ITEMS_POOL = 1350
N_TRAIN_ITEMS = 1200
N_VAL_ITEMS = 150
TEMPLATES_PER_ITEM = 2
VAL_GUARD_TOKENS = 8192
RET_TOL_DEFAULT = 0.02
ANSWER_SUFFIX = (32, 1804, 1475, 25)   # token ids of "Answer:" in the 16k tokenizer

# --------------------------------------------------------------------------
# Templates.  All train/internal-val/wrong templates are DISTINCT from the two
# frozen v1 A/B wrappers AND from the six reserved v2 replication templates.
# --------------------------------------------------------------------------
FROZEN_V1_TEMPLATES = (
    'Question: Which word most naturally completes this passage?\nPassage: "{prefix} ____"\nAnswer:',
    'Question: Fill in the missing word in the sentence below.\nSentence: "{prefix} ____"\nAnswer:',
)
FROZEN_V2_TEMPLATES = (
    'Complete the excerpt by choosing the exact word omitted.\nExcerpt: "{prefix} ____"\nWord:',
    'Fill the gap in the sentence below.\nSentence: "{prefix} ____"\nMissing word:',
    'Question: What word is missing from this line?\nLine: "{prefix} ____"\nAnswer:',
    'Read the passage and give the word that belongs in the blank.\nPassage: "{prefix} ____"\nAnswer:',
    'The following sentence has one word removed. Supply it.\n"{prefix} ____"\nAnswer:',
    'What single word follows naturally in this text?\nText: "{prefix} ____"\nAnswer:',
)

TRAIN_TEMPLATES = {
    "T01": 'Question: What word has been left out of this passage?\nPassage: "{prefix} ____"\nAnswer:',
    "T02": 'Question: Identify the missing word in the text below.\nText: "{prefix} ____"\nAnswer:',
    "T03": 'Question: Complete the following quotation by supplying the omitted word.\nQuotation: "{prefix} ____"\nAnswer:',
    "T04": 'Task: Guess the word that belongs in the blank.\nPassage: "{prefix} ____"\nAnswer:',
    "T05": 'Instruction: Provide the word omitted from the sentence.\nSentence: "{prefix} ____"\nAnswer:',
    "T06": 'Question: Which word was removed from this excerpt?\nExcerpt: "{prefix} ____"\nAnswer:',
    "T07": 'Prompt: Fill the gap with the most suitable word.\nContext: "{prefix} ____"\nAnswer:',
    "T08": 'Question: What word completes the phrase below?\nPhrase: "{prefix} ____"\nAnswer:',
    "T09": 'Question: Supply the absent word for the blank in the passage.\nPassage: "{prefix} ____"\nAnswer:',
    "T10": 'Instruction: Determine the word that fits the empty space.\nSentence: "{prefix} ____"\nAnswer:',
    "T11": 'Question: Which term is missing from the following line?\nLine: "{prefix} ____"\nAnswer:',
    "T12": 'Question: Insert the correct word into the blank.\nPassage: "{prefix} ____"\nAnswer:',
    "T13": 'Question: What word is missing from this sentence? Respond with one word only.\nSentence: "{prefix} ____"\nAnswer:',
    "T14": 'Instruction: Find the omitted word in the passage beneath.\nPassage: "{prefix} ____"\nAnswer:',
}

VAL_TEMPLATES = {
    "V01": 'Question: Which word properly fills the blank in this passage?\nPassage: "{prefix} ____"\nAnswer:',
    "V02": 'Question: Supply the word that is missing from the sentence below.\nSentence: "{prefix} ____"\nAnswer:',
    "V03": 'Instruction: What word has been omitted from the following text?\nText: "{prefix} ____"\nAnswer:',
    "V04": 'Question: Complete the sentence by choosing the absent word.\nSentence: "{prefix} ____"\nAnswer:',
}

WRONG_TEMPLATES = {
    "W01": 'Question: Who is the author of the passage below?\nPassage: "{prefix} ____"\nAnswer:',
    "W02": 'Instruction: Translate the following passage into French.\nPassage: "{prefix} ____"\nAnswer:',
    "W03": 'Question: In which year was this text first published?\nText: "{prefix} ____"\nAnswer:',
    "W04": 'Question: What is the main subject of this essay?\nExcerpt: "{prefix} ____"\nAnswer:',
}

WRONG_EVAL_QUESTIONS = {
    "author": "Question: Who is the author of the passage shown below?",
    "translate": "Instruction: Translate the passage below into French.",
}


def validate_templates() -> dict:
    all_train = list(TRAIN_TEMPLATES.values())
    all_val = list(VAL_TEMPLATES.values())
    all_wrong = list(WRONG_TEMPLATES.values())
    reserved = set(FROZEN_V1_TEMPLATES) | set(FROZEN_V2_TEMPLATES)
    for tmpl in all_train + all_val + all_wrong:
        if tmpl in reserved:
            raise ValueError(f"template collides with frozen v1/v2 template: {tmpl!r}")
        if "____" not in tmpl or not tmpl.endswith("Answer:"):
            raise ValueError(f"template must contain ____ and end with Answer:: {tmpl!r}")
    if set(all_train) & set(all_val):
        raise ValueError("train and internal-val templates must be disjoint")
    if len(set(all_train)) != len(all_train) or len(set(all_val)) != len(all_val):
        raise ValueError("duplicate templates")
    return {"n_train": len(all_train), "n_val": len(all_val), "n_wrong": len(all_wrong),
            "all_distinct_from_frozen_v1_v2": True,
            "train_val_disjoint": True}


# --------------------------------------------------------------------------
# Trace mining + rendering (train.bin only; never the frozen unseen books)
# --------------------------------------------------------------------------

def render_instruction(tok, item: dict, tmpl_key: str, templates: dict, max_tokens: int = 253):
    """Render one natural train-stream item with a question wrapper (token-exact)."""
    tmpl = templates[tmpl_key]
    aid = [int(x) for x in item["answer_ids"]]
    word = item["word"]
    pid = [int(x) for x in item["prompt_ids"]]
    while pid:
        prefix = tok.decode(pid)
        text = tmpl.format(prefix=prefix)
        qids = tok.encode(text, add_special_tokens=False).ids
        if not qids or len(qids) + len(aid) > min(max_tokens, CTX - 3):
            pid = pid[1:]
            continue
        full = tok.encode(text + " " + word, add_special_tokens=False).ids
        if full == qids + aid:
            return {"item_id": item["item_id"], "word": word,
                    "prompt_ids": [int(x) for x in qids], "answer_ids": aid,
                    "template_key": tmpl_key, "template": tmpl,
                    "prompt_tokens": len(qids), "answer_tokens": len(aid),
                    "trace_kind": f"instr:{tmpl_key}"}
        pid = pid[1:]
    return None


def sample_shuffled_traces(traces: list[dict], rng: random.Random, tok) -> list[dict]:
    """Same prompts/templates as `traces`, answers swapped to another item's word."""
    out = []
    answers = [list(t["answer_ids"]) for t in traces]
    words = [t["word"] for t in traces]
    prompt_words = [set(gs.words_lower(tok.decode(t["prompt_ids"]))) for t in traces]
    for k, tr in enumerate(traces):
        chosen = None
        for _ in range(80):
            j = rng.randrange(len(traces))
            if j == k or words[j] == tr["word"]:
                continue
            if words[j] in prompt_words[k]:
                continue
            if len(tr["prompt_ids"]) + len(answers[j]) > CTX - 3:
                continue
            chosen = j
            break
        nt = dict(tr)
        if chosen is not None:
            nt["answer_ids"] = list(answers[chosen])
            nt["word"] = words[chosen]
            nt["shuffled_from"] = traces[chosen]["item_id"]
            nt["answer_tokens"] = len(nt["answer_ids"])
            nt["trace_kind"] = "shuffled:" + str(tr.get("template_key", "?"))
        out.append(nt)
    return out


def build_traces(force: bool = False, verbose: bool = True) -> dict:
    validate_templates()
    if TRACE_CACHE.exists() and not force:
        return json.loads(TRACE_CACHE.read_text(encoding="utf-8"))
    t0 = time.time()
    tok = Tokenizer.from_file(str(TOK_PATH))
    mm = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    n_src = min(len(mm), TRACE_SOURCE_TOKENS)
    arr = np.asarray(mm[:n_src], dtype=np.int64)
    items = ntc.sample_natural_items(tok, arr, N_ITEMS_POOL, seed=SEED + 101)
    if len(items) < N_TRAIN_ITEMS + N_VAL_ITEMS:
        raise RuntimeError(f"only mined {len(items)} natural items; need {N_TRAIN_ITEMS + N_VAL_ITEMS}")
    train_items = items[:N_TRAIN_ITEMS]
    val_items = items[N_TRAIN_ITEMS:N_TRAIN_ITEMS + N_VAL_ITEMS]
    rng = random.Random(SEED + 202)
    train_keys = sorted(TRAIN_TEMPLATES)
    val_keys = sorted(VAL_TEMPLATES)
    wrong_keys = sorted(WRONG_TEMPLATES)

    def build_for(items_list, keys, templates, per_item):
        out = []
        fails = 0
        for it in items_list:
            got = 0
            tries = list(keys)
            rng.shuffle(tries)
            for k in tries:
                if got >= per_item:
                    break
                tr = render_instruction(tok, it, k, templates)
                if tr is None:
                    fails += 1
                    continue
                out.append(tr)
                got += 1
        return out, fails

    instr, f_instr = build_for(train_items, train_keys, TRAIN_TEMPLATES, TEMPLATES_PER_ITEM)
    wrong, f_wrong = build_for(train_items, wrong_keys, WRONG_TEMPLATES, TEMPLATES_PER_ITEM)
    val, f_val = build_for(val_items, val_keys, VAL_TEMPLATES, TEMPLATES_PER_ITEM)
    shuffled = sample_shuffled_traces(instr, random.Random(SEED + 303), tok)
    n_shuf_ok = sum(1 for t in shuffled if t.get("shuffled_from"))

    # few-shot demo items: short train-stream prefixes so one demo fits in ctx=256
    demo_pool = [it for it in train_items
                 if 20 <= len(it["prompt_ids"]) <= 32 and len(it["answer_ids"]) == 1]
    if len(demo_pool) < 4:
        demo_pool = [it for it in train_items if len(it["prompt_ids"]) <= 40 and len(it["answer_ids"]) <= 2]
    demos = [{"item_id": it["item_id"], "word": it["word"],
              "prefix_ids": list(it["prompt_ids"]), "answer_ids": list(it["answer_ids"])}
             for it in demo_pool[:8]]

    # sanity: no trace prompt equals a frozen paraphrase prompt; every prompt ends Answer:
    frozen_prompts = {t["prompt"] for t in load_frozen_tasks()[0] if t["family"] == "paraphrase"}
    for tr in instr + shuffled + wrong + val:
        if tr["prompt_ids"][-4:] != list(ANSWER_SUFFIX):
            raise RuntimeError("instruction trace prompt does not end with Answer: suffix")
        if len(tr["prompt_ids"]) + len(tr["answer_ids"]) > CTX - 3:
            raise RuntimeError("instruction trace exceeds ctx")
    for tr in instr:
        if tr["template"] in frozen_prompts:
            raise RuntimeError("trace template leaked frozen prompt")

    cache = {
        "schema": "instruction_robustness_traces_v1",
        "seed": SEED,
        "source": {"train_bin": "corpus_v2/v2_16k/train.bin",
                   "tokens_available": int(len(mm)),
                   "tokens_used": int(n_src),
                   "train_bin_sha256": gs.sha256_file(TRAIN_BIN),
                   "unseen_books_used_for_training": False},
        "templates": {"train": TRAIN_TEMPLATES, "internal_val": VAL_TEMPLATES,
                      "wrong": WRONG_TEMPLATES,
                      "frozen_v1": list(FROZEN_V1_TEMPLATES),
                      "frozen_v2_reserved": list(FROZEN_V2_TEMPLATES)},
        "item_counts": {"mined": len(items), "train_items": len(train_items),
                        "val_items": len(val_items), "unique_answer_words": len({it["word"] for it in items})},
        "render_failures": {"instr": f_instr, "wrong": f_wrong, "val": f_val},
        "traces": {"instr_multi": instr, "shuffled": shuffled, "wrong_wrapper": wrong},
        "internal_val": val,
        "demos": demos,
        "counts": {"instr_multi": len(instr), "shuffled": len(shuffled),
                   "wrong_wrapper": len(wrong), "internal_val": len(val),
                   "shuffled_answers_changed": n_shuf_ok,
                   "templates_covered_instr": sorted({t["template_key"] for t in instr}),
                   "templates_covered_wrong": sorted({t["template_key"] for t in wrong}),
                   "templates_covered_val": sorted({t["template_key"] for t in val})},
    }
    ART_DIR.mkdir(parents=True, exist_ok=True)
    TRACE_CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    if verbose:
        print(f"[ir] built traces in {time.time()-t0:.1f}s counts={cache['counts']} "
              f"failures={cache['render_failures']}", flush=True)
    return cache


# --------------------------------------------------------------------------
# Instruction-conditioned gated readout head
# --------------------------------------------------------------------------

def ends_answer_suffix(ids) -> bool:
    ids = [int(x) for x in ids]
    return len(ids) >= len(ANSWER_SUFFIX) and tuple(ids[-len(ANSWER_SUFFIX):]) == ANSWER_SUFFIX



class InstructionHead(nn.Module):
    """Low-rank + bias residual logit adapter, applied only on `Answer:` prompts."""

    def __init__(self, d: int, V: int, rank: int = 32, alpha: float = 64.0):
        super().__init__()
        self.d, self.V, self.rank = int(d), int(V), int(rank)
        self.scale = float(alpha) / float(rank)
        self.A = nn.Parameter(torch.empty(self.d, self.rank))
        self.B = nn.Parameter(torch.zeros(self.rank, self.V))
        self.bias = nn.Parameter(torch.zeros(self.V))
        nn.init.normal_(self.A, std=0.02)

    def delta(self, h):  # h: [..., d] -> [..., V]
        return ((h @ self.A) @ self.B) * self.scale + self.bias

    def forward(self, h):
        return self.delta(h)


def save_head(head: InstructionHead, path, meta=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": "instruction_head_v1", "d": head.d, "V": head.V, "rank": head.rank,
                "scale": head.scale, "A": head.A.detach().cpu(), "B": head.B.detach().cpu(),
                "bias": head.bias.detach().cpu(), "meta": dict(meta or {})}, path)
    return str(path)


def load_head(path, device=None, d=None, V=None):
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    if ck.get("kind") != "instruction_head_v1":
        raise ValueError(f"unexpected head kind {ck.get('kind')!r}")
    head = InstructionHead(ck["d"], ck["V"], rank=int(ck["rank"]), alpha=float(ck["scale"]) * int(ck["rank"]))
    with torch.no_grad():
        head.A.copy_(ck["A"])
        head.B.copy_(ck["B"])
        head.bias.copy_(ck["bias"])
    if device is not None:
        head = head.to(device)
    head.eval()
    for p in head.parameters():
        p.requires_grad_(False)
    return head, dict(ck.get("meta") or {})


# --------------------------------------------------------------------------
# Scorer (base cortex + optional gated head)
# --------------------------------------------------------------------------

class StateScorer:
    def __init__(self, cortex, head: InstructionHead | None = None):
        self.cortex = cortex
        self.device = cortex.device
        self.V = int(cortex.V)
        self.max_ctx = int(cortex.max_ctx)
        self.head = head
        self._last = {}

    @torch.inference_mode()
    def _forward_h_logits(self, ids):
        ids = [int(x) for x in ids]
        if not ids:
            raise ValueError("empty forward input")
        if len(ids) > self.max_ctx:
            raise ValueError(f"forward input {len(ids)} > ctx {self.max_ctx}")
        h, lg = self.cortex.hidden_logits(ids)
        return h, lg.float()

    @torch.inference_mode()
    def logits(self, ids):
        """Logits for every position; head delta applied only at the last
        position when the prompt ends with the exact `Answer:` token suffix."""
        h, lg = self._forward_h_logits(ids)
        if self.head is not None and ends_answer_suffix(ids):
            lg = lg.clone()
            lg[-1] = lg[-1] + self.head.delta(h[-1])
        return lg

    @torch.inference_mode()
    def prompt_last_logp(self, pid):
        ids = [int(x) for x in pid]
        key = tuple(ids)
        lp = self._last.get(key)
        if lp is None:
            if len(self._last) > 4000:
                self._last.clear()
            lp = torch.log_softmax(self.logits(ids)[-1], dim=-1)
            self._last[key] = lp
        return lp

    @torch.inference_mode()
    def score_span_ids(self, pid, aid):
        pid = [int(x) for x in pid]
        aid = [int(x) for x in aid]
        seq = pid + aid[:-1]
        if len(seq) > self.max_ctx:
            raise ValueError(f"span input {len(seq)} > ctx {self.max_ctx}")
        h, lg = self._forward_h_logits(seq)
        if self.head is not None and ends_answer_suffix(pid):
            pos = len(pid) - 1
            lg = lg.clone()
            lg[pos] = lg[pos] + self.head.delta(h[pos])
        sl = lg[len(pid) - 1: len(pid) - 1 + len(aid)]
        logp = torch.log_softmax(sl, dim=-1)
        nll = float(-sum(float(logp[i, t]) for i, t in enumerate(aid)))
        am = [int(x) for x in logp.argmax(-1).tolist()]
        first_ok = bool(am and am[0] == aid[0])
        exact = bool(len(am) == len(aid) and all(a == b for a, b in zip(am, aid)))
        return {"nll": nll, "n_tokens": len(aid), "nll_per_token": nll / max(len(aid), 1),
                "first_token_top1": int(first_ok), "span_exact_top1": int(exact),
                "pred_id": int(am[0]) if am else None}

    @torch.inference_mode()
    def score_candidates_ids(self, pid, cand_ids):
        pid = [int(x) for x in pid]
        pl = self.prompt_last_logp(pid)
        rows = []
        for cid in cand_ids:
            cid = [int(x) for x in cid]
            if len(cid) == 1:
                nll = float(-pl[cid[0]])
            else:
                seq = pid + cid[:-1]
                h, lg = self._forward_h_logits(seq)
                if self.head is not None and ends_answer_suffix(pid):
                    pos = len(pid) - 1
                    lg = lg.clone()
                    lg[pos] = lg[pos] + self.head.delta(h[pos])
                sl = lg[len(pid) - 1: len(pid) - 1 + len(cid)]
                lp = torch.log_softmax(sl, dim=-1)
                nll = float(-sum(float(lp[i, t]) for i, t in enumerate(cid)))
            rows.append({"nll": nll, "n": len(cid), "nll_per_token": nll / len(cid)})
        best = min(range(len(rows)), key=lambda j: rows[j]["nll_per_token"])
        return rows, best

    def score_text(self, prompt: str, answer: str):
        return self.score_span_ids(gs.encode(prompt), gs.encode(answer))


# --------------------------------------------------------------------------
# Evaluation helpers
# --------------------------------------------------------------------------

def make_wrong_wrapper_prompt(prompt: str, wrong_question: str) -> str:
    lines = prompt.split("\n")
    return wrong_question + "\n" + "\n".join(lines[1:])


def val_nll_scorer(scorer: StateScorer, ids, block: int = 256) -> dict:
    """Retention NLL/top-1 over val.bin tokens (same windows as eval_ids_own, fp32)."""
    n = ok = 0
    nll = 0.0
    for i in range(0, max(len(ids) - 1, 0), block):
        blk = [int(x) for x in ids[i:i + block]]
        if len(blk) < 2:
            break
        logits = scorer.logits(blk[:-1])
        logp = torch.log_softmax(logits, dim=-1)
        tgt = blk[1:]
        nll += float(-sum(float(logp[j, t]) for j, t in enumerate(tgt)))
        am = logits.argmax(-1).tolist()
        ok += sum(1 for a, t in zip(am, tgt) if a == t)
        n += len(tgt)
    return {"n": n, "nll": nll / max(n, 1), "top1": ok / max(n, 1)}


@torch.inference_mode()
def val_nll_model(model, ids, block: int = 256) -> dict:
    """Model-only fp32 retention NLL (for the training guard before/after LoRA)."""
    dev = next(model.parameters()).device
    model.eval()
    n = ok = 0
    nll = 0.0
    for i in range(0, max(len(ids) - 1, 0), block):
        blk = [int(x) for x in ids[i:i + block]]
        if len(blk) < 2:
            break
        x = torch.tensor(blk[:-1], dtype=torch.long, device=dev).unsqueeze(0)
        logits, _, _ = model(x)
        logits = logits[0].float()
        logp = torch.log_softmax(logits, dim=-1)
        tgt = blk[1:]
        nll += float(-sum(float(logp[j, t]) for j, t in enumerate(tgt)))
        am = logits.argmax(-1).tolist()
        ok += sum(1 for a, t in zip(am, tgt) if a == t)
        n += len(tgt)
    return {"n": n, "nll": nll / max(n, 1), "top1": ok / max(n, 1)}


def score_frozen_state(scorer: StateScorer, tasks: list[dict], compute_internal: bool = True,
                       verbose: bool = True) -> dict:
    t0 = time.time()
    fam = {}
    par = [t for t in tasks if t["family"] == "paraphrase"]

    # ---- primary: frozen paraphrase split (correct A/B wrappers)
    rows = []
    for t in par:
        r = scorer.score_text(t["prompt"], t["answer"])
        rows.append({"id": t["id"], "book": t["book"], "variant": t["variant"],
                     "item_id": t["item_id"], "template": t["meta"].get("template"),
                     "correct": r["span_exact_top1"], "first_token_top1": r["first_token_top1"],
                     "nll": r["nll"], "n_tokens": r["n_tokens"],
                     "nll_per_token": r["nll_per_token"], "pred_id": r["pred_id"],
                     "pred": gs.decode([r["pred_id"]]) if r["pred_id"] is not None else ""})
    fam["paraphrase"] = rows
    if verbose:
        print(f"[ir-eval] paraphrase {len(rows)} ({time.time()-t0:.1f}s)", flush=True)

    # ---- wrong-wrapper evaluation control (semantically wrong instruction, same passage)
    wrows = []
    skipped = 0
    for t in par:
        for wkey, wq in WRONG_EVAL_QUESTIONS.items():
            wp = make_wrong_wrapper_prompt(t["prompt"], wq)
            pid, aid = gs.encode(wp), gs.encode(t["answer"])
            if pid + aid != gs.encode(wp + t["answer"]):
                skipped += 1
                continue
            r = scorer.score_span_ids(pid, aid)
            wrows.append({"id": f"{wkey}:{t['id']}", "book": t["book"], "variant": t["variant"],
                          "item_id": t["item_id"], "wrong_wrapper": wkey,
                          "correct": r["span_exact_top1"], "first_token_top1": r["first_token_top1"],
                          "nll": r["nll"], "n_tokens": r["n_tokens"],
                          "nll_per_token": r["nll_per_token"], "pred_id": r["pred_id"],
                          "pred": gs.decode([r["pred_id"]]) if r["pred_id"] is not None else ""})
    fam["paraphrase_wrong"] = wrows
    fam["paraphrase_wrong_skipped"] = [{"n_skipped": skipped, "n_rows": len(wrows)}]
    if verbose:
        print(f"[ir-eval] paraphrase_wrong {len(wrows)} ({time.time()-t0:.1f}s)", flush=True)

    # ---- bare prompt without wrapper (same items, bare child of frozen cloze_open)
    op_by_item = {t["item_id"]: t for t in tasks if t["family"] == "cloze_open"}
    brows = []
    for t in par:
        bt = op_by_item[t["item_id"]]
        r = scorer.score_text(bt["prompt"], bt["answer"])
        brows.append({"id": t["id"], "book": t["book"], "variant": t["variant"],
                      "item_id": t["item_id"], "wrapper_removed": True,
                      "correct": r["span_exact_top1"], "first_token_top1": r["first_token_top1"],
                      "nll": r["nll"], "n_tokens": r["n_tokens"],
                      "nll_per_token": r["nll_per_token"], "pred_id": r["pred_id"],
                      "pred": gs.decode([r["pred_id"]]) if r["pred_id"] is not None else ""})
    fam["paraphrase_bare"] = brows
    if verbose:
        print(f"[ir-eval] paraphrase_bare {len(brows)} ({time.time()-t0:.1f}s)", flush=True)

    # ---- bare cloze_open no-regression
    rows = []
    for t in tasks:
        if t["family"] != "cloze_open":
            continue
        r = scorer.score_text(t["prompt"], t["answer"])
        rows.append({"id": t["id"], "book": t["book"], "item_id": t["item_id"],
                     "correct": r["span_exact_top1"], "first_token_top1": r["first_token_top1"],
                     "nll": r["nll"], "n_tokens": r["n_tokens"],
                     "nll_per_token": r["nll_per_token"], "pred_id": r["pred_id"],
                     "pred": gs.decode([r["pred_id"]]) if r["pred_id"] is not None else ""})
    fam["cloze_open"] = rows
    if verbose:
        print(f"[ir-eval] cloze_open {len(rows)} ({time.time()-t0:.1f}s)", flush=True)

    # ---- cloze_mc no-regression
    rows = []
    for t in tasks:
        if t["family"] != "cloze_mc":
            continue
        pid = gs.encode(t["prompt"])
        cids = [gs.encode(c) for c in t["candidates"]]
        ans = int(t["answer"])
        rr, best = scorer.score_candidates_ids(pid, cids)
        rows.append({"id": t["id"], "book": t["book"], "item_id": t["item_id"],
                     "correct": int(best == ans), "nll": rr[ans]["nll"],
                     "n_tokens": rr[ans]["n"], "nll_per_token": rr[ans]["nll_per_token"],
                     "pred_id": best, "pred": t["candidates"][best].strip(),
                     "gold": t["candidates"][ans].strip()})
    fam["cloze_mc"] = rows
    if verbose:
        print(f"[ir-eval] cloze_mc {len(rows)} ({time.time()-t0:.1f}s)", flush=True)

    # ---- lm_block no-regression
    rows = []
    for t in tasks:
        if t["family"] != "lm_block":
            continue
        ids = [int(x) for x in t["ids"]]
        nll_sum = 0.0; ntok = 0; top1 = 0; nbytes = 0
        for st in range(0, len(ids), CTX):
            win = ids[st:st + CTX]
            if len(win) < 2:
                break
            logits = scorer.logits(win[:-1])
            logp = torch.log_softmax(logits, dim=-1)
            tgt = win[1:]
            nll_sum += float(-sum(float(logp[j, tk]) for j, tk in enumerate(tgt)))
            am = logits.argmax(-1).tolist()
            top1 += int(sum(1 for a, tk in zip(am, tgt) if a == tk))
            ntok += len(tgt)
            nbytes += len(gs.decode(tgt).encode("utf-8"))
        rows.append({"id": t["id"], "book": t["book"], "nll": nll_sum, "n_tokens": ntok,
                     "n_bytes": nbytes, "nll_per_token": nll_sum / max(ntok, 1),
                     "bpb": nll_sum / max(nbytes, 1) / math.log(2),
                     "top1": top1 / max(ntok, 1), "top1_k": top1})
    fam["lm_block"] = rows
    if verbose:
        print(f"[ir-eval] lm_block {len(rows)} ({time.time()-t0:.1f}s)", flush=True)

    # ---- val retention (fp32 scorer; includes gated head if active)
    val_ids = [int(x) for x in np.memmap(VAL_BIN, dtype=np.uint16, mode="r")[:VAL_GUARD_TOKENS]]
    fam["val_retention"] = val_nll_scorer(scorer, val_ids)
    if verbose:
        print(f"[ir-eval] val retention n={fam['val_retention']['n']} "
              f"nll={fam['val_retention']['nll']:.4f} ({time.time()-t0:.1f}s)", flush=True)

    # ---- internal val: held-out templates x held-out train-stream items
    if compute_internal:
        tr = build_traces()
        rows = []
        for t in tr["internal_val"]:
            r = scorer.score_span_ids(t["prompt_ids"], t["answer_ids"])
            rows.append({"id": t["item_id"] + ":" + t["template_key"], "item_id": t["item_id"],
                         "template_key": t["template_key"], "word": t["word"], "book": "train_stream",
                         "correct": r["span_exact_top1"], "first_token_top1": r["first_token_top1"],
                         "nll": r["nll"], "n_tokens": r["n_tokens"],
                         "nll_per_token": r["nll_per_token"], "pred_id": r["pred_id"]})
        fam["internal_val"] = rows
        if verbose:
            print(f"[ir-eval] internal_val {len(rows)} ({time.time()-t0:.1f}s)", flush=True)

    return fam


def _rel(p):
    try:
        return str(Path(p).resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(p)


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_cortex_state(args, dev):
    cortex = OwnCortex(CKPT, device=dev)
    model = cortex.model
    adapter_path = None
    if args.adapter and args.adapter != "base":
        ntot = ntc.add_delta_lora_last_layers(model, layers=int(args.layers), rank=int(args.rank),
                                              alpha=2.0 * int(args.rank), targets=ntc.LORA_TARGETS)
        p = Path(args.adapter)
        if not p.exists():
            p = ROOT / args.adapter
        adapter_path = str(p.resolve())
        ntc.load_delta_lora(model, adapter_path)
        print(f"[ir] loaded delta LoRA {adapter_path} (modules={ntot}, "
              f"params={sum(p.numel() for p in ntc.delta_params(model))})", flush=True)
    head = None
    if args.head and args.head != "none":
        hp = Path(args.head)
        if not hp.exists():
            hp = ROOT / args.head
        head, hmeta = load_head(hp, device=dev)
        print(f"[ir] loaded instruction head {hp} rank={head.rank} params="
              f"{sum(p.numel() for p in head.parameters())} meta={hmeta}", flush=True)
    model.eval()
    return cortex, adapter_path, head


def cmd_build(args):
    tr = build_traces(force=bool(args.force))
    print(json.dumps({"counts": tr["counts"], "item_counts": tr["item_counts"],
                      "render_failures": tr["render_failures"],
                      "templates": validate_templates()}, indent=1))


# --------------------------------------------------------------------------
# Training: retention-safe delta LoRA
# --------------------------------------------------------------------------

def cmd_train_lora(args):
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = build_traces()
    if args.condition not in tr["traces"]:
        raise ValueError(f"unknown LoRA condition {args.condition!r}")
    traces = tr["traces"][args.condition]
    traced = [t for t in traces if not (args.condition == "shuffled" and not t.get("shuffled_from"))]
    print(f"[ir-train] condition={args.condition} traces={len(traced)}/{len(traces)}", flush=True)

    cortex = OwnCortex(CKPT, device=dev)
    model = cortex.model
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    n_mod = ntc.add_delta_lora_last_layers(model, layers=int(args.layers), rank=int(args.rank),
                                           alpha=2.0 * int(args.rank), targets=ntc.LORA_TARGETS)
    params = ntc.delta_params(model)
    n_params = int(sum(p.numel() for p in params))
    print(f"[ir-train] dev={dev} modules={n_mod} lora_params={n_params} "
          f"sleep_lora={cortex.lora_loaded} ({time.time()-t0:.1f}s)", flush=True)

    val_all = [int(x) for x in np.memmap(VAL_BIN, dtype=np.uint16, mode="r")[:VAL_GUARD_TOKENS]]
    base_ret = val_nll_model(model, val_all)
    print(f"[ir-train] base retention nll={base_ret['nll']:.5f} top1={base_ret['top1']:.4f}", flush=True)

    train_mm = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    n_src = min(len(train_mm), TRACE_SOURCE_TOKENS)
    replay_arr = np.asarray(train_mm[:n_src])
    opt = torch.optim.AdamW(params, lr=float(args.lr), weight_decay=0.0)
    rng = random.Random(SEED + 17)
    torch.manual_seed(SEED + 17)
    losses, replay_losses, val_log = [], [], []
    t_train = time.time()
    steps_run = 0
    stopped = False
    for step in range(int(args.steps)):
        steps_run = step + 1
        model.eval()
        opt.zero_grad(set_to_none=True)
        # instruction traces batch
        xs, ys = [], []
        for _ in range(int(args.batch_trace)):
            t = rng.choice(traced)
            ids, labels = ntc.trace_to_ids_labels(t, ctx=CTX)
            xs.append(ids); ys.append(labels)
        maxlen = max(len(x) for x in xs)
        x_t = torch.zeros((len(xs), maxlen), dtype=torch.long)
        y_t = torch.full((len(xs), maxlen), -100, dtype=torch.long)
        for k, (ids, labels) in enumerate(zip(xs, ys)):
            x_t[k, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            y_t[k, :len(labels)] = torch.tensor(labels, dtype=torch.long)
        x_t, y_t = x_t.to(dev), y_t.to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logits_t, _, _ = model(x_t)
            loss_t = F.cross_entropy(logits_t.reshape(-1, logits_t.size(-1)),
                                     y_t.reshape(-1), ignore_index=-100)
        loss = loss_t
        losses.append(float(loss_t.detach()))
        # replay batch (old natural corpus LM loss)
        if int(args.batch_replay) > 0:
            xs_r, ys_r = [], []
            rc = int(args.replay_ctx)
            for _ in range(int(args.batch_replay)):
                s = rng.randrange(0, len(replay_arr) - rc - 2)
                seg = torch.tensor([int(v) for v in replay_arr[s:s + rc + 1]], dtype=torch.long)
                xs_r.append(seg[:-1]); ys_r.append(seg[1:])
            xr = torch.stack(xs_r).to(dev); yr = torch.stack(ys_r).to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                _, loss_r, _ = model(xr, yr)
            loss = loss + float(args.replay_weight) * loss_r
            replay_losses.append(float(loss_r.detach()))
        reg = float(args.anchor) * sum(p.float().pow(2).mean() for p in params)
        loss = loss + reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if (step + 1) % 20 == 0 or step == 0:
            tl = sum(losses[-20:]) / len(losses[-20:])
            rl = sum(replay_losses[-20:]) / len(replay_losses[-20:]) if replay_losses else 0.0
            print(f"[ir-train] step {step+1}/{args.steps} trace_loss={tl:.4f} "
                  f"replay_loss={rl:.4f} train_elapsed={time.time()-t_train:.1f}s", flush=True)
        if int(args.val_log_every) > 0 and (step + 1) % int(args.val_log_every) == 0:
            v = val_nll_model(model, val_all[:2048])
            d = v["nll"] - base_ret["nll"]
            val_log.append({"step": step + 1, "val_nll_2048": round(v["nll"], 5),
                            "delta_vs_base": round(d, 5)})
            print(f"[ir-train]   val2048 nll={v['nll']:.5f} delta={d:+.5f}", flush=True)
        if time.time() - t_train > float(args.time_cap):
            stopped = True
            print(f"[ir-train] time cap {args.time_cap}s hit after {steps_run} steps", flush=True)
            break

    after_ret = val_nll_model(model, val_all)
    ret_delta = float(after_ret["nll"] - base_ret["nll"])
    accepted = ret_delta <= float(args.ret_tol)
    out_path = Path(args.adapter_out or (ART_DIR / f"lora_{args.condition}.pt"))
    adapter_path = None
    raw_rejected_path = None
    if accepted:
        meta_out = {"condition": args.condition, "params": n_params, "rank": int(args.rank),
                    "layers": int(args.layers), "steps": int(args.steps),
                    "steps_run": int(steps_run), "lr": float(args.lr),
                    "retention_nll_delta": round(ret_delta, 5),
                    "val_guard_tokens": len(val_all), "tolerance": float(args.ret_tol)}
        adapter_path = ntc.save_delta_lora(model, out_path, meta=meta_out)
    else:
        raw_path = out_path.with_name(out_path.stem + "_rejected.pt")
        raw_rejected_path = ntc.save_delta_lora(model, raw_path, meta={
            "condition": args.condition, "rejected_by_retention_guard": True,
            "retention_nll_delta": round(ret_delta, 5), "tolerance": float(args.ret_tol)})
        snap_zero = {(i, name): (m.A.detach().clone(), torch.zeros_like(m.B))
                     for i, name, m in ntc.delta_lora_modules(model)}
        ntc.restore_delta(model, snap_zero)
        print(f"[ir-train] RETENTION FAIL delta={ret_delta:+.5f} > tol {args.ret_tol}; rolled back", flush=True)

    res = {
        "schema": "instruction_robustness_train_lora_v1",
        "created_utc": _now(),
        "condition": args.condition,
        "elapsed_seconds": round(time.time() - t0, 2),
        "device": str(dev),
        "frozen_tasks_sha256": gs.sha256_file(gs.TASKS_PATH),
        "trace_source": {k: tr["source"][k] for k in ("train_bin", "tokens_used", "train_bin_sha256")},
        "traces": {"condition": args.condition, "total": len(traced),
                   "kinds": _count_kinds(traced)},
        "lora": {"layers": int(args.layers), "rank": int(args.rank), "targets": list(ntc.LORA_TARGETS),
                 "modules": int(n_mod), "params": n_params, "steps": int(args.steps),
                 "steps_run": int(steps_run), "lr": float(args.lr), "anchor": float(args.anchor),
                 "replay_weight": float(args.replay_weight), "replay_ctx": int(args.replay_ctx),
                 "batch_trace": int(args.batch_trace), "batch_replay": int(args.batch_replay),
                 "time_cap": float(args.time_cap), "stopped_early_time_cap": bool(stopped),
                 "val_log": val_log},
        "retention_guard": {"val_tokens": len(val_all), "before_nll": round(float(base_ret["nll"]), 5),
                            "after_nll": round(float(after_ret["nll"]), 5),
                            "delta_nll": round(ret_delta, 5), "tolerance": float(args.ret_tol),
                            "accepted": bool(accepted), "rolled_back": not bool(accepted),
                            "metric": "corpus_v2/v2_16k/val.bin first 8192 tokens, fp32 windows (same as eval_ids_own)"},
        "trace_loss_first": losses[0] if losses else None,
        "trace_loss_last20": (round(sum(losses[-20:]) / len(losses[-20:]), 4) if losses else None),
        "replay_loss_last20": (round(sum(replay_losses[-20:]) / len(replay_losses[-20:]), 4)
                               if replay_losses else None),
        "adapter_path": _rel(adapter_path) if adapter_path else None,
        "adapter_sha256": gs.sha256_file(adapter_path) if adapter_path else None,
        "raw_rejected_adapter_path": _rel(raw_rejected_path) if raw_rejected_path else None,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(args.out or (RESULTS_DIR / f"train_{args.condition}.json"))
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[ir-train] wrote {out} elapsed={res['elapsed_seconds']}s accepted={accepted}", flush=True)
    return res


def _count_kinds(traces):
    c = {}
    for t in traces:
        k = t.get("trace_kind", "?")
        c[k] = c.get(k, 0) + 1
    return c


# --------------------------------------------------------------------------
# Training: gated instruction-conditioned readout head
# --------------------------------------------------------------------------

@torch.inference_mode()
def collect_last_hidden(model, traces: list[dict], batch: int = 64):
    """Return (h_last [N,d] float32 cpu, y_first [N] long cpu, n_used)."""
    dev = next(model.parameters()).device
    model.eval()
    hs, ys = [], []
    order = sorted(range(len(traces)), key=lambda i: len(traces[i]["prompt_ids"]))
    for st in range(0, len(order), batch):
        idxs = order[st:st + batch]
        lens = [len(traces[i]["prompt_ids"]) for i in idxs]
        mx = max(lens)
        x = torch.zeros((len(idxs), mx), dtype=torch.long)
        for k, i in enumerate(idxs):
            x[k, :lens[k]] = torch.tensor(traces[i]["prompt_ids"], dtype=torch.long)
        x = x.to(dev)
        _, _, h = model(x)
        h = h.float()
        for k, i in enumerate(idxs):
            hs.append(h[k, lens[k] - 1].detach().cpu())
            ys.append(int(traces[i]["answer_ids"][0]))
    return torch.stack(hs), torch.tensor(ys, dtype=torch.long)


@torch.inference_mode()
def _head_val_metrics(base_logits, h, y, head, scale):
    logits = base_logits + head.delta(h.to(base_logits.device))
    logp = torch.log_softmax(logits, dim=-1)
    nll = float(-logp[torch.arange(len(y)), y].mean())
    acc = float((logits.argmax(-1) == y).float().mean())
    return {"first_token_nll": round(nll, 4), "first_token_top1": round(acc, 4)}


def cmd_train_head(args):
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = build_traces()
    if args.condition not in ("head_correct", "head_shuffled"):
        raise ValueError("head condition must be head_correct or head_shuffled")
    source_key = "instr_multi" if args.condition == "head_correct" else "shuffled"
    traces = tr["traces"][source_key]
    print(f"[ir-head] condition={args.condition} source={source_key} traces={len(traces)}", flush=True)
    cortex = OwnCortex(CKPT, device=dev)
    model = cortex.model
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # features: hidden state at the last prompt position (all prompts end Answer:)
    t_h = time.time()
    h_tr, y_tr = collect_last_hidden(model, traces)
    h_va, y_va = collect_last_hidden(model, tr["internal_val"])
    print(f"[ir-head] collected train h={tuple(h_tr.shape)} val h={tuple(h_va.shape)} "
          f"({time.time()-t_h:.1f}s)", flush=True)
    h_tr, y_tr = h_tr.to(dev), y_tr.to(dev)
    h_va, y_va = h_va.to(dev), y_va.to(dev)
    # gate check: zero val windows end with Answer: suffix (head is identity on val.bin)
    with torch.inference_mode():
        val_ids = [int(x) for x in np.memmap(VAL_BIN, dtype=np.uint16, mode="r")[:VAL_GUARD_TOKENS]]
        val_win_suffix = sum(1 for i in range(0, max(len(val_ids) - 1, 0), 256)
                             if ends_answer_suffix(val_ids[i:i + 256][:-1]))
        base_val_logits = model.head(h_va).float()
        # base internal-val first-token metrics
        vp = torch.log_softmax(base_val_logits, dim=-1)
        base_i_nll = float(-vp[torch.arange(len(y_va)), y_va].mean())
        base_i_acc = float((base_val_logits.argmax(-1) == y_va).float().mean())
        print(f"[ir-head] base internal-val first-token nll={base_i_nll:.4f} top1={base_i_acc:.4f}", flush=True)

    head = InstructionHead(cortex.d, cortex.V, rank=int(args.rank), alpha=float(args.alpha)).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=float(args.lr), weight_decay=float(args.wd))
    rng = random.Random(SEED + 19)
    torch.manual_seed(SEED + 19)
    best = {"first_token_nll": float("inf"), "step": 0, "state": None,
            "first_token_top1": 0.0}
    hist = []
    head.train()
    for step in range(int(args.steps)):
        idx = torch.tensor([rng.randrange(len(y_tr)) for _ in range(min(int(args.batch), len(y_tr)))],
                           dtype=torch.long, device=dev)
        hb = h_tr[idx].float()
        with torch.no_grad():
            base_lg = model.head(hb).float()
        logits = base_lg + head.delta(hb)
        loss = F.cross_entropy(logits, y_tr[idx])
        if float(args.anchor) > 0:
            loss = loss + float(args.anchor) * sum(p.float().pow(2).mean() for p in head.parameters())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        if (step + 1) % int(args.eval_every) == 0 or step == 0:
            head.eval()
            with torch.no_grad():
                m = _head_val_metrics(base_val_logits, h_va, y_va, head, head.scale)
            head.train()
            hist.append({"step": step + 1, "train_loss": round(float(loss.detach()), 4), **m})
            if m["first_token_nll"] < best["first_token_nll"]:
                best = {"first_token_nll": m["first_token_nll"], "step": step + 1,
                        "first_token_top1": m["first_token_top1"],
                        "state": {k: v.detach().clone() for k, v in head.state_dict().items()}}
            if (step + 1) % 200 == 0:
                print(f"[ir-head] step {step+1}/{args.steps} train_loss={float(loss.detach()):.4f} "
                      f"val_nll={m['first_token_nll']:.4f} val_top1={m['first_token_top1']:.4f} "
                      f"best={best['step']} ({time.time()-t0:.1f}s)", flush=True)
            if time.time() - t0 > float(args.time_cap):
                print(f"[ir-head] time cap hit at step {step+1}", flush=True)
                break
    if best["state"] is not None:
        head.load_state_dict(best["state"])
    head.eval()
    head.to(dev)
    for p in head.parameters():
        p.requires_grad_(False)
    meta = {"condition": args.condition, "source": source_key, "rank": int(args.rank),
            "params": int(sum(p.numel() for p in head.parameters())),
            "best_step": int(best["step"]),
            "val_first_token_nll": best["first_token_nll"],
            "val_first_token_top1": best["first_token_top1"]}
    out_path = Path(args.out or (ART_DIR / f"{args.condition}.pt"))
    head_path = save_head(head, out_path, meta=meta)

    # verify gated identity on val.bin (head must not touch non-Answer windows)
    scorer = StateScorer(cortex, head=head)
    val_after = val_nll_scorer(scorer, val_ids)
    val_base_model = val_nll_scorer(StateScorer(cortex, head=None), val_ids)
    gate_delta = float(val_after["nll"] - val_base_model["nll"])

    # internal-val full-span scoring (held-out templates/items) with the gated head
    val_rows = []
    for t in tr["internal_val"]:
        r = scorer.score_span_ids(t["prompt_ids"], t["answer_ids"])
        val_rows.append({"id": t["item_id"] + ":" + t["template_key"], "template_key": t["template_key"],
                         "correct": r["span_exact_top1"], "first_token_top1": r["first_token_top1"],
                         "nll": r["nll"], "n_tokens": r["n_tokens"], "nll_per_token": r["nll_per_token"]})

    res = {
        "schema": "instruction_robustness_train_head_v1",
        "created_utc": _now(),
        "condition": args.condition,
        "elapsed_seconds": round(time.time() - t0, 2),
        "device": str(dev),
        "frozen_tasks_sha256": gs.sha256_file(gs.TASKS_PATH),
        "traces": {"source_key": source_key, "total": len(traces)},
        "head": {"d": cortex.d, "V": cortex.V, "rank": int(args.rank), "alpha": float(args.alpha),
                 "params": int(sum(p.numel() for p in head.parameters())),
                 "steps": int(args.steps), "lr": float(args.lr), "wd": float(args.wd),
                 "anchor": float(args.anchor), "best_step": int(best["step"]),
                 "gating": "applied only when prompt token suffix == Answer: ids (32,1804,1475,25)"},
        "internal_val_first_token": {"n": int(len(y_va)), "base_nll": round(base_i_nll, 4),
                                     "base_top1": round(base_i_acc, 4),
                                     "best_nll": best["first_token_nll"],
                                     "best_top1": best["first_token_top1"]},
        "internal_val_span": {"n": len(val_rows),
                              "span_exact_k": int(sum(r["correct"] for r in val_rows)),
                              "first_token_k": int(sum(r["first_token_top1"] for r in val_rows)),
                              "nll_per_token_mean": round(float(np.mean([r["nll_per_token"] for r in val_rows])), 4)},
        "val_retention": {"val_windows_with_answer_suffix": int(val_win_suffix),
                          "base_nll": round(float(val_base_model["nll"]), 5),
                          "after_nll": round(float(val_after["nll"]), 5),
                          "delta_nll": round(gate_delta, 6),
                          "retention_unchanged": abs(gate_delta) < 1e-9},
        "history": hist,
        "head_path": _rel(head_path),
        "head_sha256": gs.sha256_file(head_path),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"train_{args.condition}.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[ir-head] wrote {out} elapsed={res['elapsed_seconds']}s best_step={best['step']} "
          f"val_delta={gate_delta:+.2e}", flush=True)
    return res


# --------------------------------------------------------------------------
# Eval one state
# --------------------------------------------------------------------------

def cmd_eval(args):
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tasks, meta = load_frozen_tasks()
    tasks_sha = gs.sha256_file(gs.TASKS_PATH)
    cortex, adapter_path, head = _build_cortex_state(args, dev)
    scorer = StateScorer(cortex, head=head)
    fam = score_frozen_state(scorer, tasks, compute_internal=not args.skip_internal)
    res = {
        "schema": "instruction_robustness_eval_v1",
        "created_utc": _now(),
        "name": args.name,
        "elapsed_seconds": round(time.time() - t0, 2),
        "device": str(dev),
        "adapter_path": _rel(adapter_path) if adapter_path else None,
        "adapter_sha256": gs.sha256_file(adapter_path) if adapter_path else None,
        "head_path": _rel(args.head) if (args.head and args.head != "none") else None,
        "head_sha256": gs.sha256_file(ROOT / args.head if not Path(args.head).is_absolute() else args.head)
                      if (args.head and args.head != "none") else None,
        "frozen_tasks_sha256": tasks_sha,
        "frozen_tasks_untouched": tasks_sha == meta.get("tasks_sha256"),
        "base_checkpoint_sha256": gs.sha256_file(CKPT),
        "sleep_lora_loaded": bool(cortex.lora_loaded),
        "sleep_lora_path": _rel(cortex.lora_path) if cortex.lora_path else None,
        "sleep_lora_sha256": gs.sha256_file(cortex.lora_path) if cortex.lora_path else None,
        "families": fam,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(args.out or (RESULTS_DIR / f"eval_{args.name}.json"))
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[ir-eval] wrote {out} elapsed={res['elapsed_seconds']}s", flush=True)
    return res


# --------------------------------------------------------------------------
# Baselines: wrapper-strip cheat, few-shot demonstrations
# --------------------------------------------------------------------------

def parse_frozen_paraphrase_prefix(prompt: str):
    """Recover the bare prefix from a frozen paraphrase prompt (wrapper removal)."""
    lines = prompt.split("\n")
    if len(lines) < 3:
        return None
    m = re.match(r'^(?:Passage|Sentence): "(.*) ____"$', lines[1])
    return m.group(1) if m else None


def _render_demo_prompt(tok, demo: dict, template_text: str):
    """Render a short demo prefix with a template; returns (prompt_ids, answer_ids, text)."""
    pid = list(demo["prefix_ids"])
    aid = [int(x) for x in demo["answer_ids"]]
    word = demo["word"]
    while pid:
        text = template_text.format(prefix=tok.decode(pid))
        qids = tok.encode(text, add_special_tokens=False).ids
        if qids and len(qids) + len(aid) <= 120:
            full = tok.encode(text + " " + word, add_special_tokens=False).ids
            if full == qids + aid:
                return [int(x) for x in qids], aid, text
        pid = pid[1:]
    return None


def build_fewshot_prompt(tok, task: dict, demo: dict, demo_template_text: str):
    """Prepend one demonstration Q/A pair before the frozen task prompt verbatim."""
    dem = _render_demo_prompt(tok, demo, demo_template_text)
    if dem is None:
        return None
    qids, aid, dtext = dem
    demo_block = dtext + " " + demo["word"] + "\n"
    full = demo_block + task["prompt"]
    pid = gs.encode(full)
    aid_t = gs.encode(task["answer"])
    if pid[-4:] != list(ANSWER_SUFFIX):
        return None
    if pid + aid_t != gs.encode(full + task["answer"]):
        return None
    if len(pid) + len(aid_t) - 1 > CTX or len(pid) > 240:
        return None
    return {"prompt": full, "pid": pid, "aid": aid_t, "demo_item": demo["item_id"],
            "demo_template": demo_template_text}


def cmd_baselines(args):
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tasks, meta = load_frozen_tasks()
    tok = Tokenizer.from_file(str(TOK_PATH))
    tr = build_traces()
    cortex = OwnCortex(CKPT, device=dev)
    scorer = StateScorer(cortex, head=None)
    par = [t for t in tasks if t["family"] == "paraphrase"]
    op_by_item = {t["item_id"]: t for t in tasks if t["family"] == "cloze_open"}

    # ---- template canonicalisation / wrapper removal (cheat baseline)
    strip_rows, parse_ok, same_as_bare = [], 0, 0
    for t in par:
        prefix = parse_frozen_paraphrase_prefix(t["prompt"])
        bt = op_by_item[t["item_id"]]
        if prefix is not None:
            parse_ok += 1
            if prefix == bt["prompt"]:
                same_as_bare += 1
        p = prefix if prefix is not None else bt["prompt"]
        r = scorer.score_text(p, t["answer"])
        strip_rows.append({"id": t["id"], "book": t["book"], "variant": t["variant"],
                           "item_id": t["item_id"], "correct": r["span_exact_top1"],
                           "first_token_top1": r["first_token_top1"], "nll": r["nll"],
                           "n_tokens": r["n_tokens"], "nll_per_token": r["nll_per_token"],
                           "pred_id": r["pred_id"], "parsed": prefix is not None,
                           "equals_frozen_bare_prompt": bool(prefix == bt["prompt"])})
    print(f"[ir-base] wrapper_strip parsed={parse_ok}/{len(par)} equals_bare={same_as_bare} "
          f"({time.time()-t0:.1f}s)", flush=True)

    # ---- few-shot in-context demonstrations
    demos = tr["demos"]
    print(f"[ir-base] demo pool n={len(demos)}", flush=True)
    fewshot = {}
    for mode in ("fewshot_internal", "fewshot_evalfmt"):
        rows = []
        ok = fallback = 0
        for k, t in enumerate(par):
            chosen = None
            # try rotating demos so no task uses its own gold word as the demo answer
            for off in range(len(demos)):
                demo = demos[(k + off) % len(demos)]
                if demo["word"] == t["meta"]["target_word"]:
                    continue
                if mode == "fewshot_internal":
                    vk = sorted(VAL_TEMPLATES)[(k + off) % len(VAL_TEMPLATES)]
                    tmpl_text = VAL_TEMPLATES[vk]
                else:
                    tmpl_text = t["meta"]["template"]
                got = build_fewshot_prompt(tok, t, demo, tmpl_text)
                if got is not None:
                    chosen = got
                    break
            if chosen is None:
                fallback += 1
                pid, aid = gs.encode(t["prompt"]), gs.encode(t["answer"])
                fp = t["prompt"]
                demo_used = None
            else:
                ok += 1
                pid, aid = chosen["pid"], chosen["aid"]
                fp = chosen["prompt"]
                demo_used = chosen["demo_item"]
            r = scorer.score_span_ids(pid, aid)
            rows.append({"id": t["id"], "book": t["book"], "variant": t["variant"],
                         "item_id": t["item_id"], "correct": r["span_exact_top1"],
                         "first_token_top1": r["first_token_top1"], "nll": r["nll"],
                         "n_tokens": r["n_tokens"], "nll_per_token": r["nll_per_token"],
                         "pred_id": r["pred_id"], "demo_applied": demo_used is not None,
                         "demo_item": demo_used, "prompt_tokens": len(pid)})
        fewshot[mode] = {"rows": rows, "n_demo_applied": ok, "n_fallback_bare": fallback}
        print(f"[ir-base] {mode} applied={ok}/{len(par)} fallback={fallback} "
              f"({time.time()-t0:.1f}s)", flush=True)

    res = {
        "schema": "instruction_robustness_baselines_v1",
        "created_utc": _now(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "device": str(dev),
        "frozen_tasks_sha256": gs.sha256_file(gs.TASKS_PATH),
        "frozen_tasks_untouched": gs.sha256_file(gs.TASKS_PATH) == meta.get("tasks_sha256"),
        "wrapper_strip": {
            "description": "template canonicalisation / wrapper removal: parse the bare prefix out "
                           "of the frozen question wrapper and score it like a bare prompt",
            "cheat_warning": "This discards the instruction/wrapper entirely (wrapper-removal cheat). "
                             "It reports the template penalty, it is NOT instruction handling.",
            "n_parsed": parse_ok, "n_tasks": len(par), "n_equals_frozen_bare_prompt": same_as_bare,
            "rows": strip_rows,
        },
        "fewshot": fewshot,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(args.out or (RESULTS_DIR / "baselines.json"))
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[ir-base] wrote {out} elapsed={res['elapsed_seconds']}s", flush=True)
    return res


# --------------------------------------------------------------------------
# Summarize + verdicts
# --------------------------------------------------------------------------

def _mean_nll(rows):
    v = [r["nll_per_token"] for r in rows if r.get("nll_per_token") is not None]
    return round(float(np.mean(v)), 4) if v else None


def _internal_val_summary(rows):
    if not rows:
        return None
    n = len(rows)
    return {"n": n,
            "span_exact_k": int(sum(r["correct"] for r in rows)),
            "span_exact_acc": round(sum(r["correct"] for r in rows) / n, 4),
            "first_token_k": int(sum(r["first_token_top1"] for r in rows)),
            "first_token_acc": round(sum(r["first_token_top1"] for r in rows) / n, 4),
            "nll_per_token_mean": _mean_nll(rows),
            "per_template": {
                tk: {"n": sum(1 for r in rows if r["template_key"] == tk),
                     "span_exact_k": int(sum(r["correct"] for r in rows if r["template_key"] == tk)),
                     "nll_per_token_mean": _mean_nll([r for r in rows if r["template_key"] == tk])}
                for tk in sorted({r["template_key"] for r in rows})}}


def _lmblock_summary(rows, base_rows):
    nll = sum(r["nll"] for r in rows)
    ntok = sum(r["n_tokens"] for r in rows)
    nbytes = sum(r["n_bytes"] for r in rows)
    k_top = sum(r["top1_k"] for r in rows)
    out = {"n_blocks": len(rows), "n_tokens": ntok, "n_bytes": nbytes,
           "bpb": round(nll / max(nbytes, 1) / math.log(2), 4),
           "nll_per_token": round(nll / max(ntok, 1), 4),
           "top1": round(k_top / max(ntok, 1), 4),
           "per_book": {b: {"bpb": round(sum(r["nll"] for r in rows if r["book"] == b) /
                                         max(sum(r["n_bytes"] for r in rows if r["book"] == b), 1) / math.log(2), 4),
                             "top1": round(sum(r["top1_k"] for r in rows if r["book"] == b) /
                                           max(sum(r["n_tokens"] for r in rows if r["book"] == b), 1), 4)}
                        for b in sorted({r["book"] for r in rows})}}
    if base_rows:
        bb = {r["id"]: r for r in base_rows}
        diffs = [r["bpb"] - bb[r["id"]]["bpb"] for r in rows if r["id"] in bb]
        ndiffs = [r["nll_per_token"] - bb[r["id"]]["nll_per_token"] for r in rows if r["id"] in bb]
        out["bpb_delta_vs_base"] = round(float(np.mean(diffs)), 5) if diffs else None
        out["nll_delta_vs_base"] = round(float(np.mean(ndiffs)), 5) if ndiffs else None
        boot = gs.book_bootstrap_paired(rows, bb, field="bpb")
        if boot:
            out["bpb_delta_ci"] = boot["paired_diff_ci"]
            out["nll_delta_ci"] = boot.get("nll_delta_ci")
    return out


def _paired_acc(rows, base_rows, field="correct"):
    base_by_id = {r["id"]: r for r in base_rows}
    return summarize_rows(rows, base_by_id, acc_field=field, has_acc=True)


def summarize_family_rows(rows, base_rows=None, paraphrase=False):
    def _norm(rs):
        if rs is None:
            return None
        out = []
        for r in rs:
            if "book" not in r:
                r = dict(r, book=str(r.get("book", "train_stream")))
            out.append(r)
        return out
    rows = _norm(rows)
    base_rows = _norm(base_rows)
    base_by_id = {r["id"]: r for r in base_rows} if base_rows else None
    out = summarize_rows(rows, base_by_id, acc_field="correct", has_acc=True)
    if base_by_id is not None:
        valid = [r for r in rows if r.get("correct") is not None and r["id"] in base_by_id]
        out["base_k"] = int(sum(int(base_by_id[r["id"]].get("correct") or 0) for r in valid))
        out["base_acc"] = round(out["base_k"] / max(len(valid), 1), 4)
    if any("first_token_top1" in r for r in rows):
        fbase = ({r["id"]: r for r in base_rows} if base_rows else None)
        fout = summarize_rows(rows, fbase, acc_field="first_token_top1", has_acc=True)
        if fbase is not None:
            valid = [r for r in rows if r.get("first_token_top1") is not None and r["id"] in fbase]
            fout["base_k"] = int(sum(int(fbase[r["id"]].get("first_token_top1") or 0) for r in valid))
            fout["base_acc"] = round(fout["base_k"] / max(len(valid), 1), 4)
        out["first_token_paired"] = fout
    if paraphrase:
        out["paraphrase_agreement"] = paraphrase_agreement(rows)
        for v in ("A", "B"):
            vr = [r for r in rows if r.get("variant") == v]
            vb = [r for r in base_rows if r.get("variant") == v] if base_rows else None
            out[f"variant_{v}"] = summarize_rows(vr, {r["id"]: r for r in vb} if vb else None,
                                                 acc_field="correct", has_acc=True)
    return out


def _is_acc_regression(s):
    if not s:
        return False
    return bool(s.get("mcnemar_p") is not None and s["mcnemar_p"] < 0.05
                and s.get("flips_down", 0) > s.get("flips_up", 0))


def _is_nll_regression(s):
    ci = s.get("nll_delta_ci")
    d = s.get("nll_delta_vs_base")
    return bool(ci and d is not None and ci[0] > 0 and d > 0)


def _mechanism_verdict(vs_base, vs_ctrl, lb, is_control=False, note=None):
    par = vs_base["paraphrase"]
    first = vs_base["paraphrase"]["first_token_paired"]
    op = vs_base["cloze_open"]
    mc = vs_base["cloze_mc"]
    val = vs_base["val_retention"]
    bpb_delta = lb.get("bpb_delta_vs_base")
    bpb_ci = lb.get("bpb_delta_ci")
    retention_ok = bool(val["delta_vs_base"] <= RET_TOL_DEFAULT)
    top1_gain = bool(par.get("k", 0) > par.get("base_k", 0)) and bool(par["acc_wilson"][0] > 0) \
        and bool(par.get("paired_diff_ci") and par["paired_diff_ci"][0] > 0) \
        and bool(par.get("mcnemar_p") is not None and par["mcnemar_p"] < 0.05)
    nll_gain = bool(par.get("nll_delta_vs_base") is not None and par["nll_delta_vs_base"] < 0
                    and par.get("nll_delta_ci") and par["nll_delta_ci"][1] < 0)
    # no-regression on bare families
    reg = {
        "cloze_open_acc": _is_acc_regression(op),
        "cloze_open_nll": _is_nll_regression(op),
        "cloze_mc_acc": _is_acc_regression(mc),
        "lm_block_bpb": bool(bpb_delta is not None and bpb_ci and bpb_ci[0] > 0 and bpb_delta > 0),
    }
    no_regression_ok = not any(reg.values())
    lb_material_ok = bool(bpb_delta is None or bpb_delta <= 0.01)
    content_specific = None
    if vs_ctrl:
        cpar = vs_ctrl["paraphrase"]
        content_specific = bool(
            (cpar.get("paired_diff_ci") and cpar["paired_diff_ci"][0] > 0)
            or (cpar.get("nll_delta_vs_base") is not None and cpar["nll_delta_vs_base"] < 0
                and cpar.get("nll_delta_ci") and cpar["nll_delta_ci"][1] < 0))
    passed = bool(top1_gain and nll_gain and no_regression_ok and retention_ok and lb_material_ok
                  and (content_specific is not False) and not is_control)
    if is_control:
        verdict = "control_condition"
    elif not retention_ok:
        verdict = "retention_guard_failed"
    elif passed:
        verdict = "PASS_instruction_robustness_bar"
    elif not top1_gain and not nll_gain:
        verdict = "honest_negative_no_paraphrase_gain"
    elif (top1_gain or nll_gain) and content_specific is False:
        verdict = "null_or_generic_calibration_not_content_specific"
    elif top1_gain and not nll_gain:
        verdict = "below_bar_top1_gain_without_nll_gain"
    elif nll_gain and not top1_gain:
        verdict = "below_bar_nll_gain_without_top1_gain"
    else:
        verdict = "below_bar_no_regression_or_control_failed"
    return {
        "verdict": verdict,
        "passed_bar": passed,
        "top1_gain_ci_excluding_0": top1_gain,
        "nll_gain_ci_excluding_0": nll_gain,
        "first_token_gain_ci_excluding_0": bool(
            first["k"] > first.get("base_k", 0) and first["acc_wilson"][0] > 0
            and first.get("paired_diff_ci") and first["paired_diff_ci"][0] > 0
            and first.get("mcnemar_p") is not None and first["mcnemar_p"] < 0.05),
        "no_regression_ok": no_regression_ok,
        "regressions": reg,
        "lm_block_delta_le_0.01": lb_material_ok,
        "retention_ok": retention_ok,
        "content_specific_vs_matched_control": content_specific,
        "note": note,
    }


def cmd_summarize(args):
    t0 = time.time()
    tasks, meta = load_frozen_tasks()
    tasks_sha = gs.sha256_file(gs.TASKS_PATH)
    trace = build_traces()
    evals = {}
    for p in sorted(RESULTS_DIR.glob("eval_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        evals[d["name"]] = d
    base = evals["base"]
    base_f = base["families"]

    # base reproduces frozen baseline?
    frozen = json.loads((ROOT / "general_semantics_baseline_results.json").read_text(encoding="utf-8"))["baselines"]
    def _b(fam, key):
        return frozen[fam]["baselines"]["base_lm"].get(key)
    base_check = {
        "cloze_open": {"frozen_k": _b("cloze_open", "k"), "frozen_nll": _b("cloze_open", "nll_per_token_mean"),
                       "rerun_k": sum(r["correct"] for r in base_f["cloze_open"]),
                       "rerun_nll": _mean_nll(base_f["cloze_open"])},
        "cloze_mc": {"frozen_k": _b("cloze_mc", "k"), "frozen_nll": _b("cloze_mc", "nll_per_token_mean"),
                     "rerun_k": sum(r["correct"] for r in base_f["cloze_mc"]),
                     "rerun_nll": _mean_nll(base_f["cloze_mc"])},
        "paraphrase": {"frozen_k": _b("paraphrase", "k"), "frozen_nll": _b("paraphrase", "nll_per_token_mean"),
                       "rerun_k": sum(r["correct"] for r in base_f["paraphrase"]),
                       "rerun_nll": _mean_nll(base_f["paraphrase"])},
        "lm_block": {"frozen_bpb": frozen["lm_block"]["baselines"]["base_lm"]["bpb"],
                     "rerun_bpb": _lmblock_summary(base_f["lm_block"], None)["bpb"]},
    }
    base_check["matches"] = bool(
        base_check["cloze_open"]["frozen_k"] == base_check["cloze_open"]["rerun_k"]
        and abs(base_check["cloze_open"]["frozen_nll"] - base_check["cloze_open"]["rerun_nll"]) < 1e-3
        and base_check["cloze_mc"]["frozen_k"] == base_check["cloze_mc"]["rerun_k"]
        and base_check["paraphrase"]["frozen_k"] == base_check["paraphrase"]["rerun_k"]
        and abs(base_check["paraphrase"]["frozen_nll"] - base_check["paraphrase"]["rerun_nll"]) < 1e-3
        and abs(base_check["lm_block"]["frozen_bpb"] - base_check["lm_block"]["rerun_bpb"]) < 1e-3)

    # state summaries
    state_summaries = {}
    for name, ev in evals.items():
        f = ev["families"]
        bs = {}
        bs["paraphrase"] = summarize_family_rows(f["paraphrase"], None, paraphrase=True)
        bs["paraphrase_wrong"] = summarize_family_rows(f["paraphrase_wrong"], None)
        bs["paraphrase_bare"] = summarize_family_rows(f["paraphrase_bare"], None, paraphrase=True)
        bs["cloze_open"] = summarize_family_rows(f["cloze_open"], None)
        bs["cloze_mc"] = summarize_family_rows(f["cloze_mc"], None)
        bs["lm_block"] = _lmblock_summary(f["lm_block"], None)
        val = f["val_retention"]
        bval = base_f["val_retention"]
        bs["val_retention"] = {"n": val["n"], "nll": round(val["nll"], 5), "top1": round(val["top1"], 4),
                               "base_nll": round(bval["nll"], 5),
                               "delta_vs_base": round(val["nll"] - bval["nll"], 5)}
        if "internal_val" in f:
            bs["internal_val"] = _internal_val_summary(f["internal_val"])
            if "internal_val" in base_f:
                bs["internal_val"]["base_span_exact_k"] = int(sum(r["correct"] for r in base_f["internal_val"]))
                bs["internal_val"]["base_nll_per_token_mean"] = _mean_nll(base_f["internal_val"])
        # template penalty on base itself
        if name == "base":
            bs["template_penalty_on_base"] = {
                "paraphrase_nll": _mean_nll(f["paraphrase"]),
                "bare_prefix_nll": _mean_nll(f["paraphrase_bare"]),
                "nll_penalty": round(_mean_nll(f["paraphrase"]) - _mean_nll(f["paraphrase_bare"]), 4),
                "paraphrase_span_k": int(sum(r["correct"] for r in f["paraphrase"])),
                "bare_prefix_span_k": int(sum(r["correct"] for r in f["paraphrase_bare"])),
                "wrong_wrapper_nll": _mean_nll(f["paraphrase_wrong"]),
                "wrong_wrapper_windows": 2,
            }
        state_summaries[name] = {"adapter_path": ev.get("adapter_path"), "adapter_sha256": ev.get("adapter_sha256"),
                                 "head_path": ev.get("head_path"), "head_sha256": ev.get("head_sha256"),
                                 "elapsed_seconds": ev.get("elapsed_seconds"), "families": bs}

    # paired vs base for every state with the same family layout
    paired_vs_base = {}
    for name, ev in evals.items():
        if name == "base":
            continue
        f = ev["families"]
        paired_vs_base[name] = {
            "paraphrase": summarize_family_rows(f["paraphrase"], base_f["paraphrase"], paraphrase=True),
            "paraphrase_first_token": summarize_family_rows(f["paraphrase"], base_f["paraphrase"])["first_token_paired"],
            "paraphrase_wrong": summarize_family_rows(f["paraphrase_wrong"], base_f["paraphrase_wrong"]),
            "paraphrase_bare": summarize_family_rows(f["paraphrase_bare"], base_f["paraphrase_bare"], paraphrase=True),
            "cloze_open": summarize_family_rows(f["cloze_open"], base_f["cloze_open"]),
            "cloze_mc": summarize_family_rows(f["cloze_mc"], base_f["cloze_mc"]),
            "lm_block": _lmblock_summary(f["lm_block"], base_f["lm_block"]),
            "val_retention": state_summaries[name]["families"]["val_retention"],
        }
        if "internal_val" in f and "internal_val" in base_f:
            paired_vs_base[name]["internal_val"] = {
                "span_exact": summarize_family_rows(f["internal_val"], base_f["internal_val"]),
                "first_token": summarize_family_rows(f["internal_val"], base_f["internal_val"])["first_token_paired"],
            }

    # baselines (wrapper strip, few-shot)
    bl_path = RESULTS_DIR / "baselines.json"
    bl = json.loads(bl_path.read_text(encoding="utf-8")) if bl_path.exists() else {}
    baseline_summaries = {}
    if bl:
        ws = bl["wrapper_strip"]
        ws_sum = summarize_family_rows(ws["rows"], base_f["paraphrase"], paraphrase=True)
        ws_sum.update({"n_parsed": ws["n_parsed"], "n_tasks": ws["n_tasks"],
                       "n_equals_frozen_bare_prompt": ws["n_equals_frozen_bare_prompt"],
                       "cheat_warning": ws["cheat_warning"],
                       "equals_base_bare_rows": bool(
                           [ (r["id"], r["correct"], round(r["nll"], 5)) for r in ws["rows"] ]
                           == [ (r["id"], r["correct"], round(r["nll"], 5)) for r in base_f["paraphrase_bare"] ])})
        ws_sum["verdict"] = ("cheat_baseline_wrapper_removed__not_instruction_handling"
                             if ws_sum.get("k", 0) > 0 else "cheat_baseline_wrapper_removed_no_gain")
        baseline_summaries["wrapper_strip"] = ws_sum
        for mode in ("fewshot_internal", "fewshot_evalfmt"):
            fs = bl["fewshot"][mode]
            s = summarize_family_rows(fs["rows"], base_f["paraphrase"], paraphrase=True)
            s.update({"n_demo_applied": fs["n_demo_applied"], "n_fallback_bare": fs["n_fallback_bare"],
                      "rows_all_demo_applied": fs["n_demo_applied"] == len(fs["rows"])})
            s["verdict"] = _mechanism_verdict(
                {"paraphrase": {**s, "first_token_paired": s.get("first_token_paired", {})},
                 "cloze_open": state_summaries["base"]["families"]["cloze_open"],
                 "cloze_mc": state_summaries["base"]["families"]["cloze_mc"],
                 "val_retention": state_summaries["base"]["families"]["val_retention"]},
                None, state_summaries["base"]["families"]["lm_block"],
                note=f"{mode}: inference-time demonstrations, zero weight changes"
                     + (" (eval-format demo uses the frozen wrapper wording -> template-matched)" if mode == "fewshot_evalfmt" else " (held-out internal templates)"))["verdict"]
            baseline_summaries[mode] = s

    # paired comparisons vs matched controls
    paired_controls = {}
    for a, b, label in (("instr_multi", "shuffled_lora", "instr_multi_vs_shuffled_lora"),
                        ("wrong_wrapper_lora", "shuffled_lora", "wrong_wrapper_lora_vs_shuffled_lora"),
                        ("head_correct", "head_shuffled", "head_correct_vs_head_shuffled")):
        if a in evals and b in evals:
            fa, fb = evals[a]["families"], evals[b]["families"]
            paired_controls[label] = {
                "a": a, "b": b,
                "paraphrase": summarize_family_rows(fa["paraphrase"], fb["paraphrase"], paraphrase=True),
                "paraphrase_wrong": summarize_family_rows(fa["paraphrase_wrong"], fb["paraphrase_wrong"]),
                "cloze_open": summarize_family_rows(fa["cloze_open"], fb["cloze_open"]),
            }

    # verdicts for mechanism states + controls
    verdicts = {}
    ctrl_map = {"instr_multi": "instr_multi_vs_shuffled_lora",
                "wrong_wrapper_lora": "wrong_wrapper_lora_vs_shuffled_lora",
                "head_correct": "head_correct_vs_head_shuffled"}
    controls = {"shuffled_lora", "wrong_wrapper_lora", "head_shuffled"}
    for name in evals:
        if name == "base":
            continue
        train_meta = None
        tm_path = RESULTS_DIR / f"train_{name}.json"
        if tm_path.exists():
            train_meta = json.loads(tm_path.read_text(encoding="utf-8"))
        accepted = True
        if train_meta and "retention_guard" in train_meta:
            accepted = bool(train_meta["retention_guard"].get("accepted", True))
        v = _mechanism_verdict(paired_vs_base[name],
                               paired_controls.get(ctrl_map.get(name, "")),
                               paired_vs_base[name]["lm_block"],
                               is_control=(name in controls),
                               note=("matched control condition" if name in controls else None))
        # instruction selectivity: does the correct question wrapper gain more than a
        # semantically WRONG question wrapper (same passage/answer)?  A raw format/bias
        # adapter that ignores the instruction shows equal gains under both.
        pv = paired_vs_base[name]
        d_correct = pv["paraphrase"].get("nll_delta_vs_base")
        d_wrong = pv["paraphrase_wrong"].get("nll_delta_vs_base")
        acc_correct = pv["paraphrase"].get("acc")
        acc_wrong = pv["paraphrase_wrong"].get("acc")
        instr_sel = None
        if d_correct is not None and d_wrong is not None:
            instr_sel = bool(((d_wrong - d_correct) > 0.05) or ((acc_correct or 0) > (acc_wrong or 0)))
        v["paraphrase_nll_delta"] = d_correct
        v["wrong_wrapper_nll_delta"] = d_wrong
        v["instruction_selective_vs_wrong_wrapper"] = instr_sel
        if instr_sel is False and v["passed_bar"]:
            v["passed_bar"] = False
            v["verdict"] = "below_bar_gain_not_instruction_selective"
        v["retention_guard_accepted"] = accepted
        if not accepted:
            v["verdict"] = "retention_guard_failed_evaluated_as_base"
        if train_meta and "retention_guard" in train_meta:
            v["retention_nll_delta_train_guard"] = train_meta["retention_guard"]["delta_nll"]
        verdicts[name] = v
    for bname, bs in baseline_summaries.items():
        if bname == "wrapper_strip":
            verdicts[bname] = {"verdict": bs["verdict"],
                               "note": "explicit wrapper-removal cheat baseline; reports template penalty only"}
        else:
            verdicts[bname] = {"verdict": bs["verdict"], "note": "in-context few-shot baseline (no weight change)"}

    res = {
        "schema": "instruction_robustness_results_v1",
        "created_utc": _now(),
        "frozen_tasks_sha256": tasks_sha,
        "frozen_tasks_untouched": tasks_sha == meta.get("tasks_sha256"),
        "preregistered_bar": {
            "primary": "frozen paraphrase (144) span-exact top-1 gain vs base with Wilson 95% CI lower > 0, "
                       "book-cluster paired-bootstrap 95% CI lower > 0 and exact McNemar p < 0.05, PLUS "
                       "paraphrase NLL/token gain with book-bootstrap 95% CI upper < 0",
            "no_regression": "bare cloze_open / cloze_mc: no McNemar-significant acc drop and no CI-excluding-0 "
                             "NLL regression; lm_block BPB delta <= +0.01 and no CI-excluding-0 BPB regression",
            "retention": "corpus_v2/v2_16k/val.bin NLL delta <= +0.02 (replay + L2 anchor + rollback guard)",
            "content_specific": "gain must beat the matched shuffled-answer control on paraphrase "
                                "(top-1 paired diff CI > 0 or NLL delta CI < 0) AND be instruction-selective "
                                "vs the wrong-wrapper control (correct-wrapper NLL gain at least 0.05 nats "
                                "larger than wrong-wrapper gain, or correct-wrapper top-1 > wrong-wrapper top-1)",
            "verdict": "PASS only if all of the above hold; controls and wrapper-removal cheats cannot PASS",
        },
        "data_hygiene": {
            "trace_source": trace["source"],
            "templates": validate_templates(),
            "internal_val_templates_held_out": True,
            "unseen_books_pg24_82_121_144_62_165_never_read_for_training": True,
            "v2_replication_suite_untouched": True,
        },
        "template_audit": {"train": trace["templates"]["train"], "internal_val": trace["templates"]["internal_val"],
                           "wrong": trace["templates"]["wrong"],
                           "frozen_v1": trace["templates"]["frozen_v1"]},
        "trace_stats": {"counts": trace["counts"], "item_counts": trace["item_counts"],
                        "render_failures": trace["render_failures"]},
        "base_reproduces_frozen_baseline": base_check,
        "state_summaries": state_summaries,
        "paired_vs_base": paired_vs_base,
        "paired_vs_controls": paired_controls,
        "baselines": baseline_summaries,
        "train_results": {p.stem.replace("train_", ""): json.loads(p.read_text(encoding="utf-8"))
                          for p in sorted(RESULTS_DIR.glob("train_*.json"))},
        "verdicts": verdicts,
        "notes": [
            "Frozen suite v1 task file sha256 verified before every run; files never mutated.",
            "Training traces are natural cloze items mined ONLY from corpus_v2/v2_16k/train.bin; the six frozen "
            "unseen books (pg24/82/121/144/62/165) are eval-only.",
            "All train/internal-val/wrong templates are distinct from the frozen v1 A/B wrappers and from the six "
            "reserved v2 replication templates; internal-val templates/items are held out from training.",
            "A/B consistency, Wilson CIs, 2,000-resample book-cluster bootstrap CIs, exact McNemar vs base and "
            "approximate MDE (2.8*sqrt(2p(1-p)/n)) are reported per family.",
            "The gated instruction head is applied ONLY when the prompt token suffix == Answer: (32,1804,1475,25); "
            "bare cloze/lm_block/val inputs do not match the gate and are verified unchanged.",
            "wrapper_strip is an explicit cheat baseline (instruction discarded); it quantifies the template penalty.",
            "fewshot_evalfmt uses the frozen A/B wrapper wording in the demonstration and is template-matched; "
            "fewshot_internal uses held-out internal templates and is the honest held-out few-shot condition.",
        ],
    }
    OUT_JSON.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[ir-sum] wrote {OUT_JSON} elapsed={time.time()-t0:.1f}s", flush=True)
    for name, v in verdicts.items():
        print(f"  {name:20s} {v['verdict']}")
    return res


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("build")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("train-lora")
    p.add_argument("--condition", required=True, choices=["instr_multi", "shuffled", "wrong_wrapper"])
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-trace", type=int, default=12)
    p.add_argument("--batch-replay", type=int, default=6)
    p.add_argument("--replay-ctx", type=int, default=128)
    p.add_argument("--replay-weight", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--anchor", type=float, default=0.01)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--time-cap", type=float, default=100.0)
    p.add_argument("--ret-tol", type=float, default=RET_TOL_DEFAULT)
    p.add_argument("--val-log-every", type=int, default=50)
    p.add_argument("--adapter-out", default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_train_lora)

    p = sub.add_parser("train-head")
    p.add_argument("--condition", required=True, choices=["head_correct", "head_shuffled"])
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--alpha", type=float, default=64.0)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--anchor", type=float, default=0.0)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--time-cap", type=float, default=120.0)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_train_head)

    p = sub.add_parser("eval")
    p.add_argument("--name", required=True)
    p.add_argument("--adapter", default="base", help="'base' or path to delta LoRA adapter")
    p.add_argument("--head", default="none", help="'none' or path to instruction head")
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--skip-internal", action="store_true")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("baselines")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_baselines)

    p = sub.add_parser("summarize")
    p.set_defaults(func=cmd_summarize)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
