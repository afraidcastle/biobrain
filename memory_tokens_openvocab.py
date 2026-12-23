"""memory_tokens_openvocab.py — open-vocabulary natural-context memory-token bank.

Trains the K-memory-token writer (MemoryTokenBank, <1M params) on frozen 16k
CortexLMv2 using natural context->answer pairs from the corpus_v2 TRAIN stream
with ARBITRARY next-token answers (full 16k-vocab cross entropy; no answer pool,
no candidate list, no vocabulary readout).  At inference a previously unseen
book's earlier context (the 512 tokens before a cloze prompt) is compressed into
K=8 memory embeddings prepended to the prompt; the frozen cortex's tied head
produces open-vocabulary predictions.

Evaluated on the FROZEN general-semantics suite v1 (tasks file read-only, sha
verified): cloze_open (span-exact / first-token top-1 / NLL/token), cloze_mc
(4-way candidate NLL), and paraphrase (A/B wrappers).  Baselines/controls:
  base_prompt_only            frozen cortex, prompt only (recomputed + checked
                              against general_semantics_baseline_results.json)
  preceding_context_truncated raw preceding book tokens inside the 256 window
  oracle_note_blanked         full task sentence with target blanked as note
  oracle_note_gold            full task sentence (contains gold) as oracle note
  memory_tokens               trained bank from preceding 512 tokens
  memory_tokens_gold_masked   same bank, gold answer tokens masked out of memory
                              (post-hoc copy-shortcut control)
  memory_tokens_wrongbook     same bank, memory from a different unseen book
  memory_tokens_null          same bank, zero memory content (constant prefix)

Usage: python3.13 memory_tokens_openvocab.py [--train-pairs 2400] [--time-cap 95]
"""
from __future__ import annotations

import argparse
import copy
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
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import general_semantics as gs
from cortex_v2 import OwnCortex
from memory_tokens import (
    MemoryTokenBank,
    load_memory_token_bank,
    save_memory_token_bank,
)
from eval_general_semantics import (
    load_tasks as load_frozen_tasks,
    make_note_prompt_and_ids,
    paraphrase_agreement,
    summarize_rows,
)

BANK_PATH = ROOT / "runs" / "metal_16k" / "memory_token_bank_openvocab.pt"
OUT_PATH = ROOT / "memory_tokens_openvocab_results.json"
BASELINE_RESULTS = gs.RESULTS_PATH
MEM_CTX = 512
MAX_WINDOW = 256
METHODS = (
    "base_prompt_only",
    "preceding_context_truncated",
    "oracle_note_blanked",
    "oracle_note_gold",
    "memory_tokens",
    "memory_tokens_gold_masked",
    "memory_tokens_wrongbook",
    "memory_tokens_null",
)
BANK_METHODS = ("memory_tokens", "memory_tokens_gold_masked",
                "memory_tokens_wrongbook", "memory_tokens_null")


# ------------------------------------------------------------------ utilities

def sha256_file(path) -> str:
    return gs.sha256_file(path)


def norm_rewrite(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def build_book_streams(tok) -> dict:
    """Normalized token streams of the six frozen unseen books (read-only)."""
    out = {}
    for bid in gs.BOOK_IDS:
        text, _ = gs.load_book(bid)
        norm = norm_rewrite(text)
        enc = tok.encode(norm, add_special_tokens=False)
        out[f"pg{bid}"] = np.asarray(enc.ids, dtype=np.int64)
    return out


def locate_prompt_positions(cloze_tasks, streams):
    """Find prompt+answer token start offset in each unseen book stream."""
    out = {}
    multi = 0
    for t in cloze_tasks:
        pid = gs.encode(t["prompt"])
        aid = gs.encode(t["answer"])
        pat = np.asarray(pid + aid, dtype=np.int64)
        arr = streams[t["book"]]
        n = len(pat)
        if n == 0 or n > len(arr):
            raise RuntimeError(f"{t['id']}: prompt+answer longer than book")
        cand = np.flatnonzero(arr[: len(arr) - n + 1] == pat[0])
        occ = [int(i) for i in cand if np.array_equal(arr[i:i + n], pat)]
        if not occ:
            raise RuntimeError(f"{t['id']}: prompt+answer not found in {t['book']} stream")
        if len(occ) > 1:
            multi += 1
        pos = occ[0]
        ctx = arr[max(0, pos - MEM_CTX):pos]
        out[t["item_id"]] = {
            "book": t["book"], "pos": pos, "ctx": ctx,
            "ctx_len": int(len(ctx)), "n_occurrences": len(occ),
            "pid": pid, "aid": aid,
        }
    return out, multi


def wrong_book_context(streams, own_book, item_id, want_len, seed=20261223):
    books = [f"pg{b}" for b in gs.BOOK_IDS]
    idx = books.index(own_book) if own_book in books else 0
    wb = books[(idx + 1) % len(books)]
    arr = streams[wb]
    rng = random.Random(f"{seed}:wrong:{item_id}")
    want = int(min(max(int(want_len), 1), len(arr) - 1))
    hi = len(arr) - 1
    lo = want
    if hi <= lo:
        return arr[-want:].copy()
    off = rng.randrange(lo, hi)
    return arr[off - want:off].copy()


def target_span_from_stream(tok, ids_arr, i):
    """Return (word, answer_ids) if token i starts a complete lowercase word."""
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
    if not (1 <= len(aid) <= gs.MAX_ANSWER_TOKENS):
        return None
    if [int(x) for x in ids_arr[i:i + len(aid)]] != [int(x) for x in aid]:
        return None
    return word, [int(x) for x in aid]


def build_natural_pairs(tok, ids_arr, n_pairs, ctx_len=MEM_CTX, seed=20261223):
    """Natural context->answer pairs with arbitrary lowercase words from stream."""
    rng = random.Random(int(seed))
    n = len(ids_arr)
    pairs = []
    attempts = 0
    max_attempts = max(20000, int(n_pairs) * 80)
    lo_i = ctx_len + 180
    while len(pairs) < int(n_pairs) and attempts < max_attempts:
        attempts += 1
        i = rng.randrange(lo_i, n - 8)
        got = target_span_from_stream(tok, ids_arr, i)
        if got is None:
            continue
        word, aid = got
        u = rng.random()
        if u < 0.60:
            P = rng.randint(20, 40)
        elif u < 0.85:
            P = rng.randint(40, 70)
        else:
            P = rng.randint(70, 160)
        p_start = i - P
        if p_start - ctx_len < 0:
            continue
        pid = [int(x) for x in ids_arr[p_start:i]]
        if set(aid) & set(pid):
            continue
        L = (ctx_len if (rng.random() < 0.70 or ctx_len < 256)
             else rng.randint(256, ctx_len))
        mem = [int(x) for x in ids_arr[p_start - L:p_start]]
        pairs.append({"mem_ids": mem, "prompt_ids": pid, "answer_ids": aid,
                      "word": word})
    return pairs, attempts


# ------------------------------------------------------------- model forward

def write_memories(bank, model, examples, dev):
    """Write K memory tokens for a batch of examples (zero_mem supported)."""
    B = len(examples)
    K = int(bank.n_tokens)
    if B == 0:
        return None
    L = max(1, max(len(ex.get("mem_ids") or []) for ex in examples))
    m_ids = torch.zeros(B, L, dtype=torch.long, device=dev)
    m_mask = torch.zeros(B, L, dtype=torch.bool, device=dev)
    for b, ex in enumerate(examples):
        mem = ex.get("mem_ids") or []
        mask = ex.get("mem_mask")
        if mask is None:
            mask = [True] * len(mem)
        if mem:
            m_ids[b, :len(mem)] = torch.tensor(mem, dtype=torch.long, device=dev)
            m_mask[b, :len(mem)] = torch.tensor([bool(x) for x in mask],
                                                dtype=torch.bool, device=dev)
        if ex.get("zero_mem"):
            m_mask[b, :] = False
            m_mask[b, 0] = True
    with torch.no_grad():
        embs = model.tok_emb(m_ids).detach()
    if any(ex.get("zero_mem") for ex in examples):
        zrows = [b for b, ex in enumerate(examples) if ex.get("zero_mem")]
        embs[zrows] = 0.0
    return bank.write(embs, mask=m_mask)


def target_logits(model, mem, q_ids, positions):
    """Forward frozen cortex on [mem, q_ids] and return logits [B,kmax,V]."""
    B, T = q_ids.shape
    dev = q_ids.device
    K = int(mem.shape[1]) if mem is not None else 0
    if mem is not None:
        x = torch.cat([mem, model.tok_emb(q_ids)], dim=1)
    else:
        x = model.tok_emb(q_ids)
    seq_len = K + T
    if hasattr(model, "use_rope"):
        if model.use_rope:
            cos, sin = model.rope_cos[:seq_len], model.rope_sin[:seq_len]
        else:
            pos = torch.arange(seq_len, device=dev)
            x = x + model.pos_emb(pos)[None, :, :]
            cos = sin = None
        for blk in model.blocks:
            x = blk(x, cos, sin)
    else:
        pos = torch.arange(seq_len, device=dev)
        x = x + model.pos_emb(pos)[None, :, :]
        for blk in model.blocks:
            x = blk(x)
    h = model.ln_f(x)
    # gather hidden states at target positions
    idx = positions.clamp(min=0)
    # advanced gather: [B, kmax] -> [B, kmax, d]
    b_idx = torch.arange(B, device=dev).unsqueeze(1).expand_as(idx)
    g = h[b_idx, idx]
    kmax = idx.shape[1]
    logits = model.head(g.reshape(-1, g.shape[-1])).view(B, kmax, -1)
    return logits.float()


def collate_examples(examples, dev):
    """Right-pad memory/query and compute absolute target positions."""
    B = len(examples)
    T = max(max(len(ex["q_ids"]), 1) for ex in examples)
    kmax = max(max(len(ex["target_ids"]), 1) for ex in examples)
    q_ids = torch.zeros(B, T, dtype=torch.long, device=dev)
    positions = torch.zeros(B, kmax, dtype=torch.long, device=dev)
    targets = torch.full((B, kmax), -100, dtype=torch.long, device=dev)
    valid = torch.zeros(B, kmax, dtype=torch.bool, device=dev)
    for b, ex in enumerate(examples):
        q = ex["q_ids"]
        k = len(ex["target_ids"])
        if q:
            q_ids[b, :len(q)] = torch.tensor(q, dtype=torch.long, device=dev)
        # q = prompt(+candidate prefix) + target[:-1]; base position for target 0
        base = len(q) - k
        for j in range(k):
            positions[b, j] = base + j
            targets[b, j] = int(ex["target_ids"][j])
            valid[b, j] = True
    return q_ids, positions, targets, valid


def score_examples(model, bank, examples, dev, batch_size=24, use_bank=False):
    """Return per-example span scores (teacher-forced, open vocabulary)."""
    out = []
    for st in range(0, len(examples), int(batch_size)):
        batch = examples[st:st + int(batch_size)]
        q_ids, positions, targets, valid = collate_examples(batch, dev)
        mem = write_memories(bank, model, batch, dev) if use_bank else None
        if use_bank:
            positions = positions + int(bank.n_tokens)
        with torch.no_grad():
            logits = target_logits(model, mem, q_ids, positions)  # [B,kmax,V]
            lp = torch.log_softmax(logits, dim=-1)
            tok_lp = lp.gather(-1, targets.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            tok_lp = torch.where(valid, tok_lp, torch.zeros_like(tok_lp))
            nll = -tok_lp.sum(dim=1)
            preds = logits.argmax(dim=-1)
        for b, ex in enumerate(batch):
            k = len(ex["target_ids"])
            tgt = [int(x) for x in ex["target_ids"]]
            pred = [int(x) for x in preds[b, :k].tolist()]
            first_ok = bool(k and pred[0] == tgt[0])
            exact = bool(k and all(p == t for p, t in zip(pred, tgt)))
            nll_f = float(nll[b])
            out.append({
                "nll": nll_f, "n_tokens": k,
                "nll_per_token": nll_f / max(k, 1),
                "first_token_top1": int(first_ok),
                "span_exact_top1": int(exact),
                "pred_ids": pred,
                "pred": gs.decode(pred) if pred else "",
            })
    return out


# --------------------------------------------------------------- training

def train_bank(bank, model, train_pairs, val_pairs, dev, epochs=8,
               batch_size=16, lr=2e-3, time_cap=95.0, t_start=None, seed=20261223):
    t_start = time.time() if t_start is None else float(t_start)
    opt = torch.optim.AdamW(bank.parameters(), lr=float(lr), weight_decay=0.01)
    rng = random.Random(seed)
    best_val = float("inf")
    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in bank.state_dict().items()})
    history = []
    stopped = False
    for epoch in range(1, int(epochs) + 1):
        bank.train()
        order = list(range(len(train_pairs)))
        rng.shuffle(order)
        tot_loss = 0.0
        tot_tok = 0
        tot_top1 = 0
        nsteps = 0
        for st in range(0, len(order), int(batch_size)):
            if time.time() - t_start > float(time_cap):
                stopped = True
                break
            idx = order[st:st + int(batch_size)]
            batch = []
            for ii in idx:
                p = train_pairs[ii]
                batch.append({
                    "mem_ids": p["mem_ids"], "mem_mask": None, "zero_mem": False,
                    "q_ids": p["prompt_ids"] + p["answer_ids"][:-1],
                    "target_ids": p["answer_ids"],
                })
            q_ids, positions, targets, valid = collate_examples(batch, dev)
            opt.zero_grad(set_to_none=True)
            mem = write_memories(bank, model, batch, dev)
            positions = positions + int(bank.n_tokens)
            logits = target_logits(model, mem, q_ids, positions)
            flat_logits = logits.reshape(-1, logits.shape[-1])
            flat_targets = targets.reshape(-1)
            loss = F.cross_entropy(flat_logits, flat_targets, ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bank.parameters(), 1.0)
            opt.step()
            nval = int(valid.sum())
            tot_loss += float(loss.detach()) * nval
            tot_tok += nval
            with torch.no_grad():
                preds = logits.argmax(-1)
                tot_top1 += int(((preds == targets) & valid).sum())
            nsteps += 1
        if nsteps == 0:
            break
        tr_nll = tot_loss / max(tot_tok, 1)
        tr_top1 = tot_top1 / max(tot_tok, 1)
        # validation natural pairs (corpus_v2 val stream; no benchmark access)
        bank.eval()
        val_examples = [{
            "mem_ids": p["mem_ids"], "mem_mask": None, "zero_mem": False,
            "q_ids": p["prompt_ids"] + p["answer_ids"][:-1],
            "target_ids": p["answer_ids"],
        } for p in val_pairs]
        vs = score_examples(model, bank, val_examples, dev, batch_size=24, use_bank=True)
        v_nll = float(np.mean([r["nll_per_token"] for r in vs])) if vs else float("nan")
        v_top1 = float(np.mean([r["span_exact_top1"] for r in vs])) if vs else 0.0
        rec = {"epoch": epoch, "steps": nsteps, "train_nll_per_token": round(tr_nll, 4),
               "train_token_top1": round(tr_top1, 4), "val_nll_per_token": round(v_nll, 4),
               "val_span_exact_top1": round(v_top1, 4),
               "elapsed": round(time.time() - t_start, 1)}
        history.append(rec)
        print(f"[mto] {rec}", flush=True)
        if v_nll < best_val:
            best_val = v_nll
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in bank.state_dict().items()})
        if stopped:
            print("[mto] time cap hit", flush=True)
            break
    bank.load_state_dict(best_state)
    bank.to(dev)
    bank.eval()
    return history, stopped, best_val


# ------------------------------------------------------------- evaluation

def compose_oracle_note(note_text, prompt, answer_texts):
    comp = make_note_prompt_and_ids(note_text, prompt, answer_texts)
    if comp is None:
        return None
    txt, pid = comp
    return txt, pid


def build_open_examples(tasks, method, ctx_info, streams, blanked_by_item=None,
                        sentence_by_item=None):
    """Build per-task scoring examples for one method on cloze_open/paraphrase."""
    examples = []
    flags = []
    sentence_by_item = sentence_by_item or {}
    for t in tasks:
        info = ctx_info[t["item_id"]]
        ctx = info["ctx"]
        pid = gs.encode(t["prompt"])
        aid = gs.encode(t["answer"])
        ex = {"use_bank": False, "mem_ids": None, "mem_mask": None,
              "zero_mem": False, "q_ids": pid + aid[:-1], "target_ids": aid}
        if method == "base_prompt_only":
            pass
        elif method == "preceding_context_truncated":
            room = MAX_WINDOW - len(pid) - (len(aid) - 1)
            prefix = [int(x) for x in ctx[-room:]] if room > 0 else []
            ex["q_ids"] = prefix + pid + aid[:-1]
        elif method in ("oracle_note_blanked", "oracle_note_gold"):
            if method == "oracle_note_blanked":
                note = blanked_by_item.get(t["item_id"])
            else:
                note = (sentence_by_item.get(t["item_id"])
                        or t["meta"].get("sentence")
                        or blanked_by_item.get(t["item_id"]))
            comp = compose_oracle_note(note, t["prompt"], [t["answer"]]) if note else None
            if comp is None:
                flags.append({"id": t["id"], "note_skipped": True})
            else:
                _txt, pid2 = comp
                ex["q_ids"] = pid2 + aid[:-1]
                flags.append({"id": t["id"], "note_skipped": False,
                              "note_len": len(pid2) - len(pid)})
        elif method == "memory_tokens":
            ex.update(use_bank=True, mem_ids=[int(x) for x in ctx],
                      mem_mask=[True] * len(ctx))
        elif method == "memory_tokens_gold_masked":
            gset = set(int(x) for x in aid)
            ex.update(use_bank=True, mem_ids=[int(x) for x in ctx],
                      mem_mask=[int(x) not in gset for x in ctx])
        elif method == "memory_tokens_wrongbook":
            wctx = wrong_book_context(streams, t["book"], t["item_id"], len(ctx))
            ex.update(use_bank=True, mem_ids=[int(x) for x in wctx],
                      mem_mask=[True] * len(wctx))
        elif method == "memory_tokens_null":
            ex.update(use_bank=True, mem_ids=[0], mem_mask=[True], zero_mem=True)
        else:
            raise ValueError(method)
        examples.append(ex)
    return examples, flags


def build_mc_examples(tasks, method, ctx_info, streams, blanked_by_item=None,
                      sentence_by_item=None):
    """Build per-(task,candidate) examples plus task grouping for cloze_mc."""
    examples = []
    groups = []
    flags = []
    sentence_by_item = sentence_by_item or {}
    for t in tasks:
        info = ctx_info[t["item_id"]]
        ctx = info["ctx"]
        pid = gs.encode(t["prompt"])
        gold_aid = gs.encode(t["candidates"][int(t["answer"])])
        cand_ids = [gs.encode(c) for c in t["candidates"]]
        task_start = len(examples)
        note_pid = None
        if method in ("oracle_note_blanked", "oracle_note_gold"):
            if method == "oracle_note_blanked":
                note = blanked_by_item.get(t["item_id"])
            else:
                note = (sentence_by_item.get(t["item_id"])
                        or t["meta"].get("sentence")
                        or blanked_by_item.get(t["item_id"]))
            comp = compose_oracle_note(note, t["prompt"], t["candidates"]) if note else None
            if comp is not None:
                _txt, note_pid = comp
                flags.append({"id": t["id"], "note_skipped": False})
            else:
                flags.append({"id": t["id"], "note_skipped": True})
        gset = set(int(x) for x in gold_aid)
        wctx = None
        if method == "memory_tokens_wrongbook":
            wctx = wrong_book_context(streams, t["book"], t["item_id"], len(ctx))
        for ci, cid in enumerate(cand_ids):
            ex = {"use_bank": False, "mem_ids": None, "mem_mask": None,
                  "zero_mem": False, "q_ids": pid + cid[:-1], "target_ids": cid}
            if method == "base_prompt_only":
                pass
            elif method == "preceding_context_truncated":
                room = MAX_WINDOW - len(pid) - (len(cid) - 1)
                prefix = [int(x) for x in ctx[-room:]] if room > 0 else []
                ex["q_ids"] = prefix + pid + cid[:-1]
            elif method in ("oracle_note_blanked", "oracle_note_gold"):
                if note_pid is not None:
                    ex["q_ids"] = note_pid + cid[:-1]
            elif method == "memory_tokens":
                ex.update(use_bank=True, mem_ids=[int(x) for x in ctx],
                          mem_mask=[True] * len(ctx))
            elif method == "memory_tokens_gold_masked":
                ex.update(use_bank=True, mem_ids=[int(x) for x in ctx],
                          mem_mask=[int(x) not in gset for x in ctx])
            elif method == "memory_tokens_wrongbook":
                ex.update(use_bank=True, mem_ids=[int(x) for x in wctx],
                          mem_mask=[True] * len(wctx))
            elif method == "memory_tokens_null":
                ex.update(use_bank=True, mem_ids=[0], mem_mask=[True], zero_mem=True)
            else:
                raise ValueError(method)
            examples.append(ex)
        groups.append({"task": t, "start": task_start, "n": len(cand_ids),
                       "gold_aid": gold_aid})
    return examples, groups, flags


def eval_open_family(model, bank, tasks, method, ctx_info, streams,
                     blanked_by_item, dev, sentence_by_item=None):
    examples, flags = build_open_examples(tasks, method, ctx_info, streams,
                                          blanked_by_item, sentence_by_item=sentence_by_item)
    use_bank = method in BANK_METHODS
    scores = score_examples(model, bank, examples, dev, batch_size=24, use_bank=use_bank)
    rows = []
    for t, info, sc in zip(tasks, [ctx_info[x["item_id"]] for x in tasks], scores):
        gold_tok = int(gs.encode(t["answer"])[0])
        rows.append({
            "id": t["id"], "book": t["book"], "item_id": t["item_id"],
            "correct": int(sc["span_exact_top1"]),
            "first_token_top1": int(sc["first_token_top1"]),
            "pred_id": sc["pred_ids"][0] if sc["pred_ids"] else None,
            "nll": round(sc["nll"], 5), "n_tokens": sc["n_tokens"],
            "nll_per_token": round(sc["nll_per_token"], 5),
            "pred": sc["pred"], "pred_ids": sc["pred_ids"],
            "gold_token_in_memory_context": int(gold_tok in set(int(x) for x in info["ctx"])),
            "answer_tokens": int(t["answer_tokens"]),
            "prompt_tokens": int(t["prompt_tokens"]),
            **({"variant": t["variant"]} if "variant" in t else {}),
        })
    return rows, flags


def eval_mc_family(model, bank, tasks, method, ctx_info, streams,
                   blanked_by_item, dev, sentence_by_item=None):
    examples, groups, flags = build_mc_examples(tasks, method, ctx_info, streams,
                                                blanked_by_item, sentence_by_item=sentence_by_item)
    use_bank = method in BANK_METHODS
    scores = score_examples(model, bank, examples, dev, batch_size=24, use_bank=use_bank)
    rows = []
    for g in groups:
        t = g["task"]
        rs = scores[g["start"]:g["start"] + g["n"]]
        best = min(range(len(rs)), key=lambda j: rs[j]["nll_per_token"])
        ans = int(t["answer"])
        info = ctx_info[t["item_id"]]
        gold_tok = int(gs.encode(t["candidates"][ans])[0])
        rows.append({
            "id": t["id"], "book": t["book"], "item_id": t["item_id"],
            "correct": int(best == ans),
            "nll": round(rs[ans]["nll"], 5),
            "n_tokens": rs[ans]["n_tokens"],
            "nll_per_token": round(rs[ans]["nll_per_token"], 5),
            "pred": t["candidates"][best].strip(),
            "gold": t["candidates"][ans].strip(),
            "choice_nll": [round(r["nll"], 5) for r in rs],
            "gold_token_in_memory_context": int(gold_tok in set(int(x) for x in info["ctx"])),
            "answer_tokens": int(t["answer_tokens"]),
            "prompt_tokens": int(t["prompt_tokens"]),
            "distractor_source": t["meta"].get("distractor_source"),
        })
    return rows, flags


def summarize_family(rows, base_rows, family):
    base_by_id = {r["id"]: r for r in (base_rows or [])}
    out = {}
    if family == "paraphrase":
        s = summarize_rows(rows, None, has_acc=True)
        s["paraphrase_agreement"] = paraphrase_agreement(rows)
        for v in ("A", "B"):
            s[f"variant_{v}"] = summarize_rows([r for r in rows if r.get("variant") == v],
                                               None, has_acc=True)
    else:
        s = summarize_rows(rows, None, has_acc=True)
    # compact (drop embedded per-book detail duplication if desired; keep)
    return s


def frozen_baseline_snapshot(baselines_json):
    out = {"source_file": "general_semantics_baseline_results.json",
           "sha256": sha256_file(BASELINE_RESULTS),
           "families": {}}
    for fam in ("cloze_open", "cloze_mc", "paraphrase", "lm_block"):
        fo = ((baselines_json.get("baselines") or {}).get(fam) or {})
        fam_out = {}
        for bname, summ in (fo.get("baselines") or {}).items():
            keep = {}
            for k in ("n", "k", "acc", "acc_wilson", "first_token_k", "first_token_acc",
                      "nll_per_token_mean", "mcnemar_p", "paired_diff_ci", "nll_delta_vs_base",
                      "macro_per_book", "bpb", "nll_per_token", "top1", "flips_up", "flips_down",
                      "paraphrase_agreement", "variant_A", "variant_B"):
                if k in summ:
                    keep[k] = summ[k]
            fam_out[bname] = keep
        out["families"][fam] = fam_out
    return out


def compare_base_to_frozen(family, base_rows, baselines_json):
    fro = ((baselines_json.get("baselines") or {}).get(family) or {}).get("baselines", {})
    rows = ((fro.get("base_lm") or {}).get("rows") or [])
    by = {r["id"]: r for r in rows}
    diffs = []
    corr_mismatch = 0
    seen = 0
    for r in base_rows:
        fr = by.get(r["id"])
        if fr is None:
            continue
        seen += 1
        if r.get("correct") != fr.get("correct"):
            corr_mismatch += 1
        if r.get("nll") is not None and fr.get("nll") is not None:
            diffs.append(abs(float(r["nll"]) - float(fr["nll"])))
    return {"matched_rows": seen, "correct_mismatches": corr_mismatch,
            "max_abs_nll_diff": round(max(diffs), 6) if diffs else None}


def add_comparisons(family, methods_out, base_rows):
    base_by_id = {r["id"]: r for r in base_rows}
    for m, s in methods_out.items():
        if m == "base_prompt_only":
            continue
        rows = s.get("rows") or []
        valid = [r for r in rows if r.get("correct") is not None]
        if valid:
            up = sum(1 for r in valid if r.get("correct", 0) > base_by_id[r["id"]].get("correct", 0))
            dn = sum(1 for r in valid if r.get("correct", 0) < base_by_id[r["id"]].get("correct", 0))
            s["flips_up"] = up
            s["flips_down"] = dn
            s["mcnemar_p"] = round(gs.mcnemar_exact(up, dn), 4)
            boot = gs.book_bootstrap_paired(rows, base_by_id, field="correct", n_boot=800)
            if boot:
                s.update(boot)
        nv = [r for r in rows if r.get("nll_per_token") is not None
              and r["id"] in base_by_id]
        if nv:
            s["nll_delta_vs_base"] = round(
                float(np.mean([r["nll_per_token"] for r in nv]) -
                      np.mean([base_by_id[r["id"]]["nll_per_token"] for r in nv])), 4)
    return methods_out


# ------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-pairs", type=int, default=2400)
    ap.add_argument("--val-pairs", type=int, default=240)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--n-tokens", type=int, default=8)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--time-cap", type=float, default=95.0,
                    help="training wall-clock cap in seconds (from script start)")
    ap.add_argument("--skip-train", action="store_true",
                    help="load an existing bank artifact and reuse previous train metadata")
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--bank-out", default=str(BANK_PATH))
    args = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(gs.TOKENIZER_PATH))
    tasks, meta = load_frozen_tasks()
    tasks_sha_before = sha256_file(gs.TASKS_PATH)
    baselines_json = json.loads(BASELINE_RESULTS.read_text(encoding="utf-8"))

    # ---- cortex (same runner/provenance as frozen baseline eval)
    cortex = OwnCortex(gs.CHECKPOINT, device=dev)
    model = cortex.model
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    state_before = sha256_file(gs.CHECKPOINT)
    bank = MemoryTokenBank(cortex.d, n_tokens=int(args.n_tokens),
                           rank=int(args.rank), max_pos=MEM_CTX).to(dev)
    print(f"[mto] cortex={sum(p.numel() for p in model.parameters())} "
          f"bank_params={bank.num_params()} K={args.n_tokens} device={dev} "
          f"lora={cortex.lora_loaded}", flush=True)

    if args.skip_train:
        bank, bmeta = load_memory_token_bank(args.bank_out, device=dev)
        bank.eval()
        prev = (json.loads(Path(args.out).read_text(encoding="utf-8"))
                if Path(args.out).exists() else None)
        prev_train = (prev or {}).get("train") or {}
        history = list(prev_train.get("history") or [])
        stopped = bool((prev or {}).get("config", {}).get("stopped_early_time_cap", False))
        best_val = float(prev_train.get("best_val_nll_per_token") or 0.0)
        train_pairs, val_pairs = [], []
        tr_attempts = va_attempts = 0
        train_hist = dict(prev_train.get("stats") or {"loaded_existing_bank": True})
        bank_path = args.bank_out
        prev_cfg = (prev or {}).get("config") or {}
        cfg_out = dict(prev_cfg) if prev_cfg else {
            "n_tokens": int(args.n_tokens), "rank": int(args.rank),
            "max_pos": MEM_CTX, "epochs": int(args.epochs),
            "epochs_run": len(history), "batch": int(args.batch),
            "lr": float(args.lr), "time_cap": float(args.time_cap),
            "stopped_early_time_cap": bool(stopped)}
        cfg_out["loaded_existing_bank"] = True
        print(f"[mto] skip-train loaded {bank_path} elapsed={time.time()-t0:.1f}s", flush=True)
    else:
        # ---- training stream (corpus_v2 TRAIN split only)
        train_mm = np.memmap(gs.TRAIN_BIN, dtype=np.uint16, mode="r")
        val_mm = np.memmap(gs.VAL_BIN, dtype=np.uint16, mode="r")
        train_ids = np.asarray(train_mm[: min(len(train_mm), 12_000_000)], dtype=np.int64)
        val_ids = np.asarray(val_mm, dtype=np.int64)
        t_pair = time.time()
        train_pairs, tr_attempts = build_natural_pairs(tok, train_ids, args.train_pairs,
                                                       ctx_len=MEM_CTX, seed=gs.SEED + 17)
        val_pairs, va_attempts = build_natural_pairs(tok, val_ids, args.val_pairs,
                                                     ctx_len=MEM_CTX, seed=gs.SEED + 29)
        print(f"[mto] pairs train={len(train_pairs)} (attempts {tr_attempts}) "
              f"val={len(val_pairs)} (attempts {va_attempts}) in {time.time()-t_pair:.1f}s", flush=True)
        assert len(train_pairs) > 100 and len(val_pairs) > 20

        # ---- train open-vocab memory-token bank
        history, stopped, best_val = train_bank(
            bank, model, train_pairs, val_pairs, dev, epochs=int(args.epochs),
            batch_size=int(args.batch), lr=float(args.lr), time_cap=float(args.time_cap),
            t_start=t0, seed=gs.SEED + 31)
        bank_path = save_memory_token_bank(args.bank_out, bank, meta={
            "cortex": str(gs.CHECKPOINT.relative_to(ROOT)),
            "params": int(bank.num_params()), "n_tokens": int(args.n_tokens),
            "rank": int(args.rank), "max_pos": MEM_CTX,
            "train_pairs": len(train_pairs), "val_pairs": len(val_pairs),
            "epochs_run": len(history), "open_vocab": True,
            "train_stream": "corpus_v2/v2_16k/train.bin (first 12M tokens)",
        })
        bank, _meta = load_memory_token_bank(bank_path, device=dev)
        bank.eval()
        cfg_out = {"n_tokens": int(args.n_tokens), "rank": int(args.rank),
                   "max_pos": MEM_CTX, "epochs": int(args.epochs),
                   "epochs_run": len(history), "batch": int(args.batch),
                   "lr": float(args.lr), "time_cap": float(args.time_cap),
                   "stopped_early_time_cap": bool(stopped)}
        train_hist = {
            "pairs": len(train_pairs), "val_pairs": len(val_pairs),
            "answer_token_hist": {str(k): sum(1 for p in train_pairs if len(p["answer_ids"]) == k)
                                  for k in (1, 2, 3)},
            "prompt_len_mean": round(float(np.mean([len(p["prompt_ids"]) for p in train_pairs])), 2),
            "memory_len_mean": round(float(np.mean([len(p["mem_ids"]) for p in train_pairs])), 2),
            "attempts_train": tr_attempts, "attempts_val": va_attempts,
            "distinct_answer_tokens": len({int(p["answer_ids"][0]) for p in train_pairs}),
            "distinct_answers": len({tuple(p["answer_ids"]) for p in train_pairs}),
            "answer_words": [p["word"] for p in train_pairs[:40]],
        }
        print(f"[mto] saved {bank_path} elapsed={time.time()-t0:.1f}s", flush=True)

    # ---- evaluation contexts from unseen books (read-only)
    streams = build_book_streams(tok)
    cloze_open = [t for t in tasks if t["family"] == "cloze_open"]
    cloze_mc = [t for t in tasks if t["family"] == "cloze_mc"]
    paraphrase = [t for t in tasks if t["family"] == "paraphrase"]
    ctx_info, multi_occ = locate_prompt_positions(cloze_open, streams)
    blanked_by_item = {}
    sentence_by_item = {}
    for t in cloze_open:
        w = t["meta"]["target_word"]
        sentence_by_item[t["item_id"]] = t["meta"]["sentence"]
        blanked_by_item[t["item_id"]] = re.sub(rf"\b{re.escape(w)}\b", "____",
                                               t["meta"]["sentence"], count=1)
    gold_in_ctx = sum(1 for t in cloze_open
                      if int(gs.encode(t["answer"])[0]) in set(int(x) for x in ctx_info[t["item_id"]]["ctx"]))
    print(f"[mto] eval contexts n={len(ctx_info)} multi_occ={multi_occ} "
          f"gold_token_in_ctx={gold_in_ctx}/{len(cloze_open)} "
          f"elapsed={time.time()-t0:.1f}s", flush=True)

    families = {
        "cloze_open": (cloze_open, eval_open_family),
        "cloze_mc": (cloze_mc, eval_mc_family),
        "paraphrase": (paraphrase, eval_open_family),
    }
    results = {}
    base_checks = {}
    for fam, (fam_tasks, fn) in families.items():
        fam_out = {}
        for method in METHODS:
            tm = time.time()
            rows, flags = fn(model, bank, fam_tasks, method, ctx_info, streams,
                             blanked_by_item, dev, sentence_by_item=sentence_by_item)
            fam_out[method] = {"rows": rows, "flags": flags}
            print(f"[mto] {fam:10s} {method:30s} done ({time.time()-tm:.1f}s, "
                  f"elapsed {time.time()-t0:.1f}s)", flush=True)
        base_rows = fam_out["base_prompt_only"]["rows"]
        for m, s in fam_out.items():
            summ = summarize_family(s["rows"], base_rows, fam)
            summ["rows"] = s["rows"]
            if s["flags"]:
                summ["note_skipped"] = sum(1 for f in s["flags"] if f.get("note_skipped"))
            fam_out[m] = summ
        add_comparisons(fam, fam_out, base_rows)
        base_checks[fam] = compare_base_to_frozen(fam, base_rows, baselines_json)
        results[fam] = fam_out

    # stratified bank diagnostics (gold-in-context and answer length)
    strat = {}
    for fam in ("cloze_open", "cloze_mc", "paraphrase"):
        strat[fam] = {}
        for method in ("base_prompt_only", "preceding_context_truncated",
                       "memory_tokens", "memory_tokens_gold_masked",
                       "memory_tokens_wrongbook"):
            rows = results[fam][method]["rows"]
            st = {}
            for key in ("gold_token_in_memory_context", "answer_tokens"):
                buckets = {}
                for r in rows:
                    b = str(r.get(key))
                    buckets.setdefault(b, []).append(r)
                st[key] = {b: {"n": len(v),
                               "acc": round(sum(int(x["correct"]) for x in v) / len(v), 4),
                               "nll_per_token": round(float(np.mean([x["nll_per_token"] for x in v])), 4)}
                           for b, v in buckets.items()}
            strat[fam][method] = st

    # ---- content-specificity controls: memory vs wrongbook / null / gold-masked
    def compare_row_sets(rows_a, rows_b):
        by = {r["id"]: r for r in rows_b}
        valid = [r for r in rows_a if r.get("correct") is not None and r["id"] in by]
        up = sum(1 for r in valid if r["correct"] > by[r["id"]]["correct"])
        dn = sum(1 for r in valid if r["correct"] < by[r["id"]]["correct"])
        boot = gs.book_bootstrap_paired(rows_a, by, field="correct", n_boot=800)
        nv = [r for r in rows_a if r.get("nll_per_token") is not None and r["id"] in by]
        nll_delta = (round(float(np.mean([r["nll_per_token"] for r in nv]) -
                                 np.mean([by[r["id"]]["nll_per_token"] for r in nv])), 4)
                     if nv else None)
        return {"n": len(valid), "flips_up": up, "flips_down": dn,
                "mcnemar_p": round(gs.mcnemar_exact(up, dn), 4),
                "paired_diff_ci": (boot or {}).get("paired_diff_ci"),
                "nll_delta": nll_delta,
                "nll_delta_ci": (boot or {}).get("nll_delta_ci")}

    controls = {}
    content_specific = {}
    for fam in ("cloze_open", "cloze_mc", "paraphrase"):
        rows_m = results[fam]["memory_tokens"]["rows"]
        controls[fam] = {}
        for cm, label in (("memory_tokens_wrongbook", "vs_wrongbook"),
                          ("memory_tokens_null", "vs_null"),
                          ("memory_tokens_gold_masked", "vs_gold_masked")):
            controls[fam][label] = compare_row_sets(rows_m, results[fam][cm]["rows"])
        wb = controls[fam]["vs_wrongbook"]
        nl = controls[fam]["vs_null"]
        # content-specific gain requires memory to beat the wrong-book AND null
        # controls on accuracy (CI lower > 0) or NLL (CI upper < 0).
        acc_sig = bool(wb["paired_diff_ci"] and nl["paired_diff_ci"]
                       and wb["paired_diff_ci"][0] > 0 and nl["paired_diff_ci"][0] > 0)
        nll_sig = bool(wb["nll_delta_ci"] and nl["nll_delta_ci"]
                       and wb["nll_delta_ci"][1] < 0 and nl["nll_delta_ci"][1] < 0)
        content_specific[fam] = {"acc_ci_vs_controls": acc_sig,
                                 "nll_ci_vs_controls": nll_sig}

    # ---- key-test verdict (paired 95% CI vs base + content controls)
    key = {}
    verdict_bits = []
    for fam in ("cloze_open", "cloze_mc", "paraphrase"):
        b = results[fam]["base_prompt_only"]
        m = results[fam]["memory_tokens"]
        d_acc = round(float(m.get("acc", 0.0)) - float(b.get("acc", 0.0)), 4)
        d_nll = round(float(m.get("nll_per_token_mean", 0.0)) -
                      float(b.get("nll_per_token_mean", 0.0)), 4)
        key[fam] = {
            "base_acc": b.get("acc"), "memory_acc": m.get("acc"),
            "delta_acc": d_acc, "base_nll": b.get("nll_per_token_mean"),
            "memory_nll": m.get("nll_per_token_mean"), "delta_nll": d_nll,
            "paired_diff_ci": m.get("paired_diff_ci"),
            "nll_delta_ci": m.get("nll_delta_ci"), "mcnemar_p": m.get("mcnemar_p"),
            "wrongbook_acc": results[fam]["memory_tokens_wrongbook"].get("acc"),
            "null_acc": results[fam]["memory_tokens_null"].get("acc"),
        }
        ci = m.get("paired_diff_ci")
        nci = m.get("nll_delta_ci")
        pos = bool(ci and ci[0] > 0)
        neg_nll = bool(nci and nci[1] < 0)
        if d_acc > 0 and pos:
            verdict_bits.append(f"{fam}:positive-acc")
        elif d_acc < 0 and ci and ci[1] < 0:
            verdict_bits.append(f"{fam}:negative-acc")
        else:
            verdict_bits.append(f"{fam}:null-acc")
        key[fam]["nll_improved_ci"] = neg_nll
        key[fam]["content_specific"] = content_specific[fam]
    key["verdict_vs_base"] = ("positive" if all(v.endswith("positive-acc") for v in verdict_bits)
                              else "negative" if all(v.endswith("negative-acc") for v in verdict_bits)
                              else "null_or_mixed")
    any_content = any(content_specific[f]["acc_ci_vs_controls"] or
                      content_specific[f]["nll_ci_vs_controls"]
                      for f in content_specific)
    key["verdict"] = ("positive_content_specific" if any_content
                      else "negative_null_no_content_specific_gain")
    key["verdict_bits"] = verdict_bits

    tasks_sha_after = sha256_file(gs.TASKS_PATH)
    if tasks_sha_after != tasks_sha_before:
        raise RuntimeError("frozen tasks file changed during run")
    if sha256_file(gs.CHECKPOINT) != state_before:
        raise RuntimeError("frozen cortex checkpoint changed during run")

    res = {
        "schema": "memory_tokens_openvocab_gs_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "device": str(dev),
        "cortex_checkpoint": str(gs.CHECKPOINT.relative_to(ROOT)),
        "cortex_params": int(sum(p.numel() for p in model.parameters())),
        "cortex_sha256": sha256_file(gs.CHECKPOINT),
        "lora_loaded": bool(cortex.lora_loaded),
        "bank_params": int(bank.num_params()),
        "bank_path": str(Path(args.bank_out).relative_to(ROOT)),
        "bank_sha256": sha256_file(bank_path),
        "config": cfg_out,
        "frozen_protocol": {"suite": gs.SUITE_NAME,
                            "tasks_sha256": tasks_sha_after,
                            "frozen_tasks_unchanged": True,
                            "frozen_cortex_unchanged": True,
                            "multi_occurrence_prompts": multi_occ,
                            "gold_token_in_preceding_512": gold_in_ctx},
        "train": {"history": history, "best_val_nll_per_token": round(float(best_val), 4),
                  "stats": train_hist},
        "base_recompute_vs_frozen": base_checks,
        "frozen_baselines": frozen_baseline_snapshot(baselines_json),
        "results": results,
        "content_controls": controls,
        "content_specificity": content_specific,
        "stratified": strat,
        "key_test": key,
        "notes": [
            "MemoryTokenBank (K=8, rank=64, max_pos=512, <1M params) writes memory tokens from the 512 preceding tokens of the same unseen book before the cloze prompt; frozen 16k cortex self-attention reads them; no vocabulary readout head.",
            "Trained open-vocabulary with full 16k-vocab cross entropy on natural context->answer pairs from corpus_v2 train.bin (first 12M tokens); arbitrary target words, no shared answer pool, no generic query template; validation on corpus_v2 val.bin natural pairs.",
            "Evaluation on frozen general-semantics suite v1 (tasks file read-only, sha verified before/after); base_prompt_only recomputed and checked against frozen base_lm rows.",
            "preceding_context_truncated is a raw-token last-256 context baseline (uses actual earlier book tokens); oracle_note_gold leaks the answer-bearing sentence by construction (oracle control); memory_tokens_gold_masked and wrongbook/null are post-hoc copy/content controls.",
            "Paraphrase split is template-OOD for the raw-text cortex (frozen baseline 0/144); reported as a negative control.",
            "lm_block not re-run: cortex and tied head are frozen (no weight changes), so frozen lm_block baseline BPB 1.3507 is unchanged; this card tests prepended memory tokens on cloze/QA/paraphrase.",
        ],
    }
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n",
                              encoding="utf-8")
    print(f"[mto] wrote {args.out} elapsed={res['elapsed_seconds']}s key={key['verdict']}", flush=True)
    for fam in ("cloze_open", "cloze_mc", "paraphrase"):
        print(f"[mto] {fam}:")
        for m in METHODS:
            s = results[fam][m]
            print(f"   {m:30s} acc={s.get('acc')} k={s.get('k')} "
                  f"nll/tok={s.get('nll_per_token_mean')} "
                  f"delta_acc={s.get('paired_diff_ci')} "
                  f"delta_nll={s.get('nll_delta_vs_base')} p={s.get('mcnemar_p')}", flush=True)
    print(f"[mto] key={json.dumps(key, indent=1)}", flush=True)


if __name__ == "__main__":
    main()
