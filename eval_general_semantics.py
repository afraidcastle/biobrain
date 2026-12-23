"""eval_general_semantics.py — baselines & controls for the frozen general-semantics suite v1.

Writes `general_semantics_baseline_results.json`. Baselines (see protocol):
  * base_lm      16k cortex, no memory (context = last <=255 tokens == last-256 truncated)
  * bigram / trigram   interpolated Witten-Bell token n-grams fit on corpus_v2/v2_16k/train.bin
  * bm25_note    top-1 BM25 sentence from the same book prepended as a note (gold-word sentences excluded)
  * shuffled_memory  same slot filled with a random sentence from a different unseen book
  * oracle_context   fill-in-the-blank pseudo-likelihood ceiling (left + right context)

Usage: python3.13 eval_general_semantics.py [--families cloze_open,cloze_mc,...] [--out path]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import general_semantics as gs

CODE_FILES = ("general_semantics.py", "eval_general_semantics.py", "build_general_semantics.py")


# --------------------------------------------------------------------------- io

def load_tasks():
    tasks = [json.loads(l) for l in gs.TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    meta = json.loads(gs.TASKS_META_PATH.read_text(encoding="utf-8"))
    sha = gs.sha256_file(gs.TASKS_PATH)
    if sha != meta.get("tasks_sha256"):
        raise RuntimeError(f"task file sha {sha[:12]} != meta tasks_sha256 {str(meta.get('tasks_sha256'))[:12]}")
    return tasks, meta


def legacy_reference(meta: dict) -> dict:
    """Recorded frozen 10x corrected-natural-cloze baseline (files verified, never mutated)."""
    ref = {
        "suite": "x10 corrected natural cloze v3 (eval_x10_tasks.jsonl)",
        "task_file": "eval_x10_tasks.jsonl",
        "task_file_sha256": gs.sha256_file(ROOT / "eval_x10_tasks.jsonl"),
        "meta_file": "eval_x10_tasks.meta.json",
        "meta_sha256": gs.sha256_file(ROOT / "eval_x10_tasks.meta.json"),
        "splits_file_sha256": gs.sha256_file(ROOT / "configs" / "x10_eval_splits.json"),
        "recorded_result_source": "council/runs/2026-12-22_root_x10/BUILD3.md",
        "recorded": {
            "split": "stream_clean", "n": 280,
            "base_k": 158, "base_acc": 0.5643,
            "mem_gated_k": 158, "mem_gated_acc": 0.5643, "ungated_k": 158,
            "lobo_k": 156, "lobo_acc": 0.5571,
            "changed": 11, "flips_up": 3, "flips_down": 3,
            "wmcnemar_p": 1.0, "paired_diff_ci": [-0.0143, 0.0143],
            "unseen_split": {"base_k": 92, "gated_k": 93, "n": 180},
        },
        "verdict": "NULL: corrected 10x natural cloze memory-gated == base (158/280, p=1.0); kept frozen & untouched",
    }
    # integrity: task file sha must match meta sidecar sha
    try:
        tm = json.loads((ROOT / "eval_x10_tasks.meta.json").read_text(encoding="utf-8"))
        ref["task_file_matches_sidecar"] = bool(tm.get("task_sha256") == ref["task_file_sha256"])
    except Exception as e:
        ref["task_file_matches_sidecar"] = f"error: {e}"
    return ref


# --------------------------------------------------------------- cortex scorer

class LmScorer:
    def __init__(self, cortex):
        self.cortex = cortex
        self.device = cortex.device
        self.V = int(cortex.V)
        self.max_ctx = int(cortex.max_ctx)
        self._last = {}

    def _logits(self, ids):
        ids = [int(x) for x in ids]
        if not ids:
            raise ValueError("empty forward input")
        if len(ids) > self.max_ctx:
            raise ValueError(f"forward input {len(ids)} > ctx {self.max_ctx}")
        _h, lg = self.cortex.hidden_logits(ids)
        return lg.float()

    def prompt_last_logp(self, pid):
        key = tuple(pid)
        if key not in self._last:
            if len(self._last) > 4000:
                self._last.clear()
            self._last[key] = torch_log_softmax(self._logits(pid)[-1])
        return self._last[key]

    def score_span(self, pid, aid):
        """Teacher-forced span NLL / top-1 for an open answer span."""
        pid = [int(x) for x in pid]
        aid = [int(x) for x in aid]
        seq = pid + aid[:-1]
        if len(seq) > self.max_ctx:
            raise ValueError("span context exceeds max_ctx")
        logits = self._logits(seq)
        sl = logits[len(pid) - 1: len(pid) - 1 + len(aid)]
        logp = torch_log_softmax(sl)
        tgt = aid
        nll = float(-sum(float(logp[i, t]) for i, t in enumerate(tgt)))
        am = [int(x) for x in logp.argmax(-1).tolist()]
        first_ok = bool(am and am[0] == aid[0])
        exact = bool(len(am) == len(aid) and all(a == b for a, b in zip(am, aid)))
        return {"nll": nll, "n_tokens": len(aid), "nll_per_token": nll / max(len(aid), 1),
                "first_token_top1": int(first_ok), "span_exact_top1": int(exact),
                "pred_id": int(am[0]) if am else None}

    def score_candidates(self, pid, cand_ids):
        pid = [int(x) for x in pid]
        pl = self.prompt_last_logp(pid)
        rows = []
        for cid in cand_ids:
            cid = [int(x) for x in cid]
            if len(cid) == 1:
                nll = float(-pl[cid[0]])
            else:
                seq = pid + cid[:-1]
                logits = self._logits(seq)[len(pid) - 1: len(pid) - 1 + len(cid)]
                logp = torch_log_softmax(logits)
                nll = float(-sum(float(logp[i, t]) for i, t in enumerate(cid)))
            rows.append({"nll": nll, "n": len(cid), "nll_per_token": nll / len(cid)})
        best = min(range(len(rows)), key=lambda j: rows[j]["nll_per_token"])
        return rows, best

    def oracle_joint(self, pid, cand_ids, sid):
        """logP(cand|prompt) + logP(suffix | prompt+cand) for fill-in-the-blank ceiling."""
        pid = [int(x) for x in pid]
        sid = [int(x) for x in sid]
        if not sid:
            pl = self.prompt_last_logp(pid)
            out = []
            for c in cand_ids:
                nll = float(-pl[c[0]])
                out.append({"nll": nll, "n": 1, "nll_per_token": nll})
            best = min(range(len(out)), key=lambda j: out[j]["nll_per_token"])
            return out, best
        pl = self.prompt_last_logp(pid)
        out = []
        for cid in cand_ids:
            cid = [int(x) for x in cid]
            if len(cid) == 1:
                left = float(-pl[cid[0]])
            else:
                seq_l = pid + cid[:-1]
                lg_l = self._logits(seq_l)[len(pid) - 1: len(pid) - 1 + len(cid)]
                lp_l = torch_log_softmax(lg_l)
                left = float(-sum(float(lp_l[i, t]) for i, t in enumerate(cid)))
            seq = pid + cid + sid[:-1]
            if len(seq) > self.max_ctx:
                out.append({"nll": float("inf"), "n": len(cid) + len(sid),
                            "nll_per_token": float("inf")})
                continue
            logits = self._logits(seq)
            st = len(pid) + len(cid) - 1
            logp = torch_log_softmax(logits[st: st + len(sid)])
            right = float(-sum(float(logp[i, t]) for i, t in enumerate(sid)))
            tot = left + right
            out.append({"nll": tot, "n": len(cid) + len(sid),
                        "nll_per_token": tot / max(len(cid) + len(sid), 1)})
        best = min(range(len(out)), key=lambda j: out[j]["nll_per_token"])
        return out, best


def torch_log_softmax(x):
    import torch
    return torch.log_softmax(x, dim=-1)


# ----------------------------------------------------------- ngram / notes ----

def ngram_open_row(ng, ctx_ids, ans_ids):
    r = ng.score_span(ctx_ids, ans_ids)
    return {"nll": r["nll"], "n_tokens": r["n_tokens"], "nll_per_token": r["nll_per_token"],
            "first_token_top1": r["first_token_top1"], "span_exact_top1": r["span_exact_top1"],
            "pred_id": r["pred_ids"][0] if r["pred_ids"] else None}


def ngram_mc_row(ng, ctx_ids, cand_ids):
    out = []
    for cid in cand_ids:
        r = ng.score_span(ctx_ids, cid)
        out.append({"nll": r["nll"], "n": r["n_tokens"], "nll_per_token": r["nll_per_token"]})
    return out


def _book_sentence_pool(bid):
    """Sentence pool for BM25 notes: (sentences, words-per-sentence, BM25)."""
    text, _ids = gs.load_book(bid)
    sents = gs.sentences_of(text)
    words = [gs.words_lower(s) for s in sents]
    return sents, words, gs.BM25(words)


def _sentence_has_word(sent_lower_words, gold):
    return gold in sent_lower_words


def make_note_prompt_and_ids(note_text, prompt, answer_texts, budget=248):
    """Compose '<note> <prompt>' so the whole thing + longest answer fits in the window."""
    max_a = max(len(gs.encode(a)) for a in answer_texts)
    pid = gs.encode(prompt)
    room = budget - max_a - len(pid) - 2
    if room < 8:
        return None                       # not enough room for a meaningful note
    note_ids = gs.encode(note_text)
    note_ids = note_ids[-room:] if note_ids else []
    note_txt = gs.decode(note_ids).strip() if note_ids else ""
    if not note_txt:
        return None
    nxt = (note_txt + " " + prompt.lstrip()).strip()
    pid2 = gs.encode(nxt)
    if not pid2 or len(pid2) + max_a > 255:
        return None
    for a in answer_texts:
        ok, _p, _a = gs.boundary_exact(nxt, a)
        if not ok:
            return None
    return nxt, pid2


def pick_shuffled_sentence(pools, own_book, gold, rng):
    other_books = [b for b in pools if b != own_book]
    rb = rng.choice(other_books)
    sents, words, _bm = pools[rb]
    cands = [s for s, w in zip(sents, words) if gold not in w and 20 <= len(s) <= 220]
    if not cands:
        cands = sents
    return rng.choice(cands)


def target_suffix(sentence: str, target: str, prompt: str) -> str:
    """Right-context suffix after the target occurrence in the task sentence."""
    occ = [m for m in re.finditer(rf"\b{re.escape(target)}\b", sentence)]
    if not occ:
        return ""
    pstrip = prompt.strip()
    chosen = occ[0]
    for m in occ:
        pre = sentence[:m.start()].strip()
        if pre and pstrip.endswith(pre):
            chosen = m
            break
    return sentence[chosen.end():]


# ------------------------------------------------------------------ eval core

def eval_family_lm(scorer, tasks, pools, ng_bi, ng_tri, family, sent_by_item=None, log=print):
    """Evaluate base_lm + ngram + note controls for cloze_open / cloze_mc / paraphrase."""
    sent_by_item = sent_by_item or {}
    out = {}  # baseline -> list rows
    t0 = time.time()
    if family == "cloze_open":
        base_rows, bi_rows, tri_rows, bm_rows, sh_rows, orc_rows = [], [], [], [], [], []
        for n, t in enumerate(tasks):
            pid = gs.encode(t["prompt"])
            aid = gs.encode(t["answer"])
            r = scorer.score_span(pid, aid)
            base_rows.append({"id": t["id"], "book": t["book"], "correct": r["span_exact_top1"],
                              "first_token_top1": r["first_token_top1"], "nll": r["nll"],
                              "n_tokens": r["n_tokens"], "nll_per_token": r["nll_per_token"],
                              "pred_id": r["pred_id"], "pred": gs.decode([r["pred_id"]]) if r["pred_id"] is not None else ""})
            rb = ngram_open_row(ng_bi, pid, aid)
            rt = ngram_open_row(ng_tri, pid, aid)
            bi_rows.append({"id": t["id"], "book": t["book"], "correct": rb["span_exact_top1"],
                            "first_token_top1": rb["first_token_top1"], "nll": rb["nll"],
                            "n_tokens": rb["n_tokens"], "nll_per_token": rb["nll_per_token"],
                            "pred_id": rb["pred_id"], "pred": gs.decode([rb["pred_id"]]) if rb["pred_id"] is not None else ""})
            tri_rows.append({"id": t["id"], "book": t["book"], "correct": rt["span_exact_top1"],
                             "first_token_top1": rt["first_token_top1"], "nll": rt["nll"],
                             "n_tokens": rt["n_tokens"], "nll_per_token": rt["nll_per_token"],
                             "pred_id": rt["pred_id"], "pred": gs.decode([rt["pred_id"]]) if rt["pred_id"] is not None else ""})
            gold = t["meta"]["target_word"]
            sents, words, bm = pools[t["book"]]
            q = gs.words_lower(t["prompt"])[-24:]
            # retrieval pool excludes the task sentence and every sentence containing the gold word
            excl = {i for i, w in enumerate(words) if gold in w or gs.sha256_text(sents[i])[:16] == t["meta"]["sentence_sha1"]}
            top = bm.top(q, exclude=excl, k=1)
            note = sents[top[0][0]] if top else ""
            comp = make_note_prompt_and_ids(note, t["prompt"], [t["answer"]])
            if comp is None:
                bm_rows.append({"id": t["id"], "book": t["book"], "correct": 0, "first_token_top1": 0,
                                "nll": None, "n_tokens": None, "nll_per_token": None, "pred_id": None,
                                "pred": "", "skipped": "note_budget_or_boundary"})
            else:
                nxt, npid = comp
                r = scorer.score_span(npid, aid)
                bm_rows.append({"id": t["id"], "book": t["book"], "correct": r["span_exact_top1"],
                                "first_token_top1": r["first_token_top1"], "nll": r["nll"],
                                "n_tokens": r["n_tokens"], "nll_per_token": r["nll_per_token"],
                                "pred_id": r["pred_id"], "pred": gs.decode([r["pred_id"]]) if r["pred_id"] is not None else ""})
            rng = random.Random(f"{gs.SEED}:shuffle:{t['id']}")
            snote = pick_shuffled_sentence(pools, t["book"], gold, rng)
            comp2 = make_note_prompt_and_ids(snote, t["prompt"], [t["answer"]])
            if comp2 is None:
                sh_rows.append({"id": t["id"], "book": t["book"], "correct": 0, "first_token_top1": 0,
                                "nll": None, "n_tokens": None, "nll_per_token": None, "pred_id": None,
                                "pred": "", "skipped": "note_budget_or_boundary"})
            else:
                _nxt2, npid2 = comp2
                r = scorer.score_span(npid2, aid)
                sh_rows.append({"id": t["id"], "book": t["book"], "correct": r["span_exact_top1"],
                                "first_token_top1": r["first_token_top1"], "nll": r["nll"],
                                "n_tokens": r["n_tokens"], "nll_per_token": r["nll_per_token"],
                                "pred_id": r["pred_id"], "pred": gs.decode([r["pred_id"]]) if r["pred_id"] is not None else ""})
            # oracle right context: gold pseudo-NLL only (top-1 over V with right context not computed)
            suffix = target_suffix(t["meta"]["sentence"], gold, t["prompt"])
            sid = gs.encode(suffix) if suffix else []
            ok_b = True
            if sid:
                ok_b, _p, _a = gs.boundary_exact(t["prompt"] + t["answer"], suffix)
                if not ok_b or len(pid) + len(aid) + len(sid) - 1 > 255:
                    sid = []
            if sid:
                ll, _ob = scorer.oracle_joint(pid, [aid], sid)
                nll = ll[0]["nll"]; ntok = len(aid) + len(sid)
            else:
                nll = r["nll"]; ntok = len(aid)
            orc_rows.append({"id": t["id"], "book": t["book"], "correct": None,
                             "nll": nll, "n_tokens": ntok, "nll_per_token": nll / max(ntok, 1),
                             "pred_id": None, "pred": "", "note": "pseudo-NLL (gold only)"})
        out = {"base_lm": base_rows, "bigram": bi_rows, "trigram": tri_rows,
               "bm25_note": bm_rows, "shuffled_memory": sh_rows, "oracle_context": orc_rows}
    elif family == "cloze_mc":
        base_rows, bi_rows, tri_rows, bm_rows, sh_rows, orc_rows = [], [], [], [], [], []
        for n, t in enumerate(tasks):
            pid = gs.encode(t["prompt"])
            cids = [gs.encode(c) for c in t["candidates"]]
            ans = int(t["answer"])
            rows, best = scorer.score_candidates(pid, cids)
            gold = t["meta"]["target_word"]
            base_rows.append({"id": t["id"], "book": t["book"], "correct": int(best == ans),
                              "nll": rows[ans]["nll"], "n_tokens": rows[ans]["n"],
                              "nll_per_token": rows[ans]["nll_per_token"],
                              "pred_id": best, "pred": t["candidates"][best].strip(),
                              "gold": t["candidates"][ans].strip(), "choices": t["candidates"],
                              "choice_nll": [r["nll"] for r in rows]})
            rb = ngram_mc_row(ng_bi, pid, cids)
            bt = min(range(len(rb)), key=lambda j: rb[j]["nll_per_token"])
            bi_rows.append({"id": t["id"], "book": t["book"], "correct": int(bt == ans),
                            "nll": rb[ans]["nll"], "n_tokens": rb[ans]["n"],
                            "nll_per_token": rb[ans]["nll_per_token"], "pred_id": bt,
                            "pred": t["candidates"][bt].strip()})
            rt = ngram_mc_row(ng_tri, pid, cids)
            tt = min(range(len(rt)), key=lambda j: rt[j]["nll_per_token"])
            tri_rows.append({"id": t["id"], "book": t["book"], "correct": int(tt == ans),
                             "nll": rt[ans]["nll"], "n_tokens": rt[ans]["n"],
                             "nll_per_token": rt[ans]["nll_per_token"], "pred_id": tt,
                             "pred": t["candidates"][tt].strip()})
            # BM25 note (excludes task sentence + sentences containing gold word)
            sents, words, bm = pools[t["book"]]
            q = gs.words_lower(t["prompt"])[-24:]
            excl = set()
            for i, w in enumerate(words):
                if gold in w:
                    excl.add(i)
            if "sentence_sha1" in t["meta"]:
                for i, s in enumerate(sents):
                    if gs.sha256_text(s)[:16] == t["meta"]["sentence_sha1"]:
                        excl.add(i)
            top = bm.top(q, exclude=excl, k=1)
            note = sents[top[0][0]] if top else ""
            comp = make_note_prompt_and_ids(note, t["prompt"], t["candidates"])
            if comp is None:
                bm_rows.append({"id": t["id"], "book": t["book"], "correct": 0, "nll": None,
                                "n_tokens": None, "nll_per_token": None, "pred_id": None, "pred": "",
                                "skipped": "note_budget_or_boundary"})
            else:
                _nxt, npid = comp
                nr, nb = scorer.score_candidates(npid, cids)
                bm_rows.append({"id": t["id"], "book": t["book"], "correct": int(nb == ans),
                                "nll": nr[ans]["nll"], "n_tokens": nr[ans]["n"],
                                "nll_per_token": nr[ans]["nll_per_token"], "pred_id": nb,
                                "pred": t["candidates"][nb].strip()})
            rng = random.Random(f"{gs.SEED}:shuffle:{t['id']}")
            snote = pick_shuffled_sentence(pools, t["book"], gold, rng)
            comp2 = make_note_prompt_and_ids(snote, t["prompt"], t["candidates"])
            if comp2 is None:
                sh_rows.append({"id": t["id"], "book": t["book"], "correct": 0, "nll": None,
                                "n_tokens": None, "nll_per_token": None, "pred_id": None, "pred": "",
                                "skipped": "note_budget_or_boundary"})
            else:
                _nxt2, npid2 = comp2
                nr, nb = scorer.score_candidates(npid2, cids)
                sh_rows.append({"id": t["id"], "book": t["book"], "correct": int(nb == ans),
                                "nll": nr[ans]["nll"], "n_tokens": nr[ans]["n"],
                                "nll_per_token": nr[ans]["nll_per_token"], "pred_id": nb,
                                "pred": t["candidates"][nb].strip()})
            # oracle fill-in-the-blank ceiling: left + right context pseudo-likelihood
            sentence = t["meta"].get("sentence") or sent_by_item.get(t["item_id"], "")
            suffix = target_suffix(sentence, gold, t["prompt"]) if sentence else ""
            sid = gs.encode(suffix) if suffix else []
            orc_ok = False
            if sid:
                for c in t["candidates"]:
                    if not gs.boundary_exact(t["prompt"] + c, suffix)[0]:
                        orc_ok = False
                        break
                else:
                    orc_ok = True
            if sid and orc_ok:
                orows, obest = scorer.oracle_joint(pid, cids, sid)
                orc_rows.append({"id": t["id"], "book": t["book"], "correct": int(obest == ans),
                                 "nll": orows[ans]["nll"], "n_tokens": orows[ans]["n"],
                                 "nll_per_token": orows[ans]["nll_per_token"], "pred_id": obest,
                                 "pred": t["candidates"][obest].strip(), "oracle_context": True})
            else:
                orc_rows.append({"id": t["id"], "book": t["book"], "correct": None, "nll": None,
                                 "n_tokens": None, "nll_per_token": None, "pred_id": None,
                                 "pred": "", "skipped": "no_right_context"})
        out = {"base_lm": base_rows, "bigram": bi_rows, "trigram": tri_rows,
               "bm25_note": bm_rows, "shuffled_memory": sh_rows, "oracle_context": orc_rows}
    elif family == "paraphrase":
        base_rows, bi_rows, tri_rows = [], [], []
        for t in tasks:
            pid = gs.encode(t["prompt"])
            aid = gs.encode(t["answer"])
            r = scorer.score_span(pid, aid)
            base_rows.append({"id": t["id"], "book": t["book"], "variant": t["variant"],
                              "item_id": t["item_id"], "correct": r["span_exact_top1"],
                              "first_token_top1": r["first_token_top1"], "nll": r["nll"],
                              "n_tokens": r["n_tokens"], "nll_per_token": r["nll_per_token"],
                              "pred_id": r["pred_id"], "pred": gs.decode([r["pred_id"]]) if r["pred_id"] is not None else ""})
            rb = ngram_open_row(ng_bi, pid, aid)
            rt = ngram_open_row(ng_tri, pid, aid)
            bi_rows.append({"id": t["id"], "book": t["book"], "variant": t["variant"],
                            "item_id": t["item_id"], "correct": rb["span_exact_top1"],
                            "first_token_top1": rb["first_token_top1"], "nll": rb["nll"],
                            "n_tokens": rb["n_tokens"], "nll_per_token": rb["nll_per_token"],
                            "pred_id": rb["pred_id"], "pred": gs.decode([rb["pred_id"]]) if rb["pred_id"] is not None else ""})
            tri_rows.append({"id": t["id"], "book": t["book"], "variant": t["variant"],
                             "item_id": t["item_id"], "correct": rt["span_exact_top1"],
                             "first_token_top1": rt["first_token_top1"], "nll": rt["nll"],
                             "n_tokens": rt["n_tokens"], "nll_per_token": rt["nll_per_token"],
                             "pred_id": rt["pred_id"], "pred": gs.decode([rt["pred_id"]]) if rt["pred_id"] is not None else ""})
        out = {"base_lm": base_rows, "bigram": bi_rows, "trigram": tri_rows}
    else:
        raise ValueError(f"eval_family_lm does not handle {family}")
    log(f"[gs-eval] family={family} n={len(tasks)} baselines={list(out)} ({time.time()-t0:.1f}s)")
    return out


def eval_family_lm_block(scorer, tasks, ng_bi, ng_tri, ctx=256):
    """Per-window NLL/BPB/top-1 on contiguous 1024-token held-out blocks."""
    base_rows, bi_rows, tri_rows = [], [], []
    bi_cache, tri_cache = {}, {}

    def ng_row(ng, cache, win):
        row = cache.get(win)
        if row is None:
            ctx_ids = tuple(win)
            row = ng.row(ctx_ids[-(ng.order - 1):]) if len(win) else None
            cache[win] = row
        return row

    for t in tasks:
        ids = [int(x) for x in t["ids"]]
        # ---- base_lm
        nll_sum = 0.0; ntok = 0; top1 = 0; nbytes = 0
        for st in range(0, len(ids), ctx):
            win = ids[st:st + ctx]
            if len(win) < 2:
                break
            logits = scorer._logits(win[:-1])
            logp = torch_log_softmax(logits)
            tgt = win[1:]
            nll_sum += float(-sum(float(logp[i, t]) for i, t in enumerate(tgt)))
            am = logits.argmax(-1).tolist()
            top1 += int(sum(1 for a, t in zip(am, tgt) if a == t))
            ntok += len(tgt)
            nbytes += len(gs.decode(tgt).encode("utf-8"))
        base_rows.append({"id": t["id"], "book": t["book"], "nll": nll_sum, "n_tokens": ntok,
                          "n_bytes": nbytes, "nll_per_token": nll_sum / ntok,
                          "bpb": nll_sum / max(nbytes, 1) / math.log(2), "top1": top1 / ntok,
                          "top1_k": top1})
        # ---- ngrams (context bounded to the window, like the LM)
        for name, ng, cache, bucket in (("bigram", ng_bi, bi_cache, bi_rows), ("trigram", ng_tri, tri_cache, tri_rows)):
            nll_sum = 0.0; ntok = 0; top1 = 0; nbytes = 0
            for st in range(0, len(ids), ctx):
                win = ids[st:st + ctx]
                if len(win) < 2:
                    break
                tgt = win[1:]
                for i in range(1, len(win)):
                    c = tuple(win[max(0, i - (ng.order - 1)):i])
                    if not c:
                        p = ng.p1
                    else:
                        p = cache.get(c)
                        if p is None:
                            p = ng.row(c)
                            cache[c] = p
                    nll_sum += -math.log(max(float(p[win[i]]), 1e-300))
                    top1 += int(int(np.argmax(p)) == win[i])
                    ntok += 1
                nbytes += len(gs.decode(tgt).encode("utf-8"))
            bucket.append({"id": t["id"], "book": t["book"], "nll": nll_sum, "n_tokens": ntok,
                           "n_bytes": nbytes, "nll_per_token": nll_sum / ntok,
                           "bpb": nll_sum / max(nbytes, 1) / math.log(2), "top1": top1 / ntok,
                           "top1_k": top1})
    return {"base_lm": base_rows, "bigram": bi_rows, "trigram": tri_rows}


# --------------------------------------------------------------------- stats

def wilson(k, n):
    return gs.wilson(int(k), int(n))


def summarize_rows(rows, base_by_id, acc_field="correct", has_acc=True):
    rows = list(rows)
    n = len(rows)
    out = {"n": n}
    valid = [r for r in rows if r.get(acc_field) is not None]
    if has_acc and valid:
        k = sum(int(r[acc_field]) for r in valid)
        out.update({"k": k, "acc": round(k / len(valid), 4), "acc_wilson": wilson(k, len(valid)),
                    "mde_pp_approx": gs.mde_pp(k / len(valid), len(valid))})
        if any("first_token_top1" in r for r in valid):
            kf = sum(int(r.get("first_token_top1") or 0) for r in valid)
            out.update({"first_token_k": kf, "first_token_acc": round(kf / len(valid), 4),
                        "first_token_wilson": wilson(kf, len(valid))})
    if any(r.get("nll_per_token") is not None for r in rows):
        nv = [r for r in rows if r.get("nll_per_token") is not None]
        out["n_nll"] = len(nv)
        out["nll_per_token_mean"] = round(float(np.mean([r["nll_per_token"] for r in nv])), 4)
        out["n_tokens_total"] = int(sum(r["n_tokens"] or 0 for r in nv))
    by_book = {}
    for r in rows:
        bk = by_book.setdefault(str(r["book"]), {"n": 0, "k": 0, "nll": []})
        bk["n"] += 1
        if r.get(acc_field) is not None:
            bk["k"] += int(r[acc_field])
        if r.get("nll_per_token") is not None:
            bk["nll"].append(r["nll_per_token"])
    for b, v in by_book.items():
        v["acc"] = round(v["k"] / v["n"], 4) if v["n"] else None
        v["nll_per_token"] = round(float(np.mean(v["nll"])), 4) if v["nll"] else None
        v.pop("nll", None)
    out["per_book"] = by_book
    if has_acc and valid:
        accs = [v["acc"] for v in by_book.values() if v["acc"] is not None]
        out["macro_per_book"] = round(float(np.mean(accs)), 4) if accs else None
    if base_by_id is not None and has_acc and valid:
        up = dn = 0
        for r in valid:
            br = base_by_id.get(r["id"])
            if br is None or br.get(acc_field) is None:
                continue
            if r[acc_field] > br[acc_field]:
                up += 1
            elif r[acc_field] < br[acc_field]:
                dn += 1
        out["flips_up"] = up; out["flips_down"] = dn
        out["mcnemar_p"] = round(gs.mcnemar_exact(up, dn), 4)
        boot = gs.book_bootstrap_paired(rows, base_by_id, field=acc_field)
        if boot:
            out.update({"macro_ci": boot.get("macro_ci"),
                        "paired_diff_ci": boot.get("paired_diff_ci"),
                        "nll_delta_ci": boot.get("nll_delta_ci")})
        if "nll_per_token_mean" in out:
            base_nll = [base_by_id[r["id"]]["nll_per_token"] for r in valid
                        if r["id"] in base_by_id and base_by_id[r["id"]].get("nll_per_token") is not None
                        and r.get("nll_per_token") is not None]
            cur_nll = [r["nll_per_token"] for r in valid
                       if r["id"] in base_by_id and base_by_id[r["id"]].get("nll_per_token") is not None
                       and r.get("nll_per_token") is not None]
            if cur_nll:
                out["nll_delta_vs_base"] = round(float(np.mean(cur_nll) - np.mean(base_nll)), 4)
    return out


def summarize_paraphrase(rows_by_variant):
    out = {}
    for v, rows in rows_by_variant.items():
        out[v] = {"n": len(rows)}
    return out


def paraphrase_agreement(rows):
    by_item = {}
    for r in rows:
        if r.get("pred_id") is None:
            continue
        by_item.setdefault(r["item_id"], {})[r["variant"]] = r["pred_id"]
    both = [d for d in by_item.values() if "A" in d and "B" in d]
    if not both:
        return {"n_items": len(by_item), "agreement": None}
    agree = sum(1 for d in both if d["A"] == d["B"])
    return {"n_items_both": len(both), "agreement": round(agree / len(both), 4),
            "agreement_ci": wilson(agree, len(both))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="cloze_open,cloze_mc,paraphrase,lm_block")
    ap.add_argument("--out", default=str(gs.RESULTS_PATH))
    ap.add_argument("--ngram-tokens", type=int, default=12_000_000)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    t0 = time.time()
    tasks, meta = load_tasks()
    config = json.loads(gs.CONFIG_PATH.read_text(encoding="utf-8"))
    families = [f.strip() for f in args.families.split(",") if f.strip()]

    # ---- n-gram baselines on the frozen train split (never unseen books)
    import torch
    train = np.memmap(gs.TRAIN_BIN, dtype=np.uint16, mode="r")
    n_fit = min(int(args.ngram_tokens), len(train))
    fit_ids = np.asarray(train[:n_fit]).astype(np.int64)
    t_n = time.time()
    ng_bi = gs.TokenNGram(order=2).fit(fit_ids)
    ng_tri = gs.TokenNGram(order=3).fit(fit_ids)
    print(f"[gs-eval] ngram fit on {n_fit} train tokens ({time.time()-t_n:.1f}s)", flush=True)

    # ---- sentence pools (BM25 notes) loaded lazily per book
    pools = {}
    for bid in gs.BOOK_IDS:
        pools[f"pg{bid}"] = _book_sentence_pool(bid)

    # ---- cortex
    from cortex_v2 import OwnCortex
    cortex = OwnCortex(gs.CHECKPOINT, device=args.device)
    scorer = LmScorer(cortex)
    print(f"[gs-eval] cortex params={sum(p.numel() for p in cortex.model.parameters())} ctx={cortex.ctx} "
          f"lora_loaded={cortex.lora_loaded} ({time.time()-t0:.1f}s)", flush=True)

    results = {}
    by_family = {}
    sent_by_item = {t["item_id"]: t["meta"]["sentence"] for t in tasks if t["family"] == "cloze_open"}
    for fam in families:
        ts = [t for t in tasks if t["family"] == fam]
        if fam == "lm_block":
            raw = eval_family_lm_block(scorer, ts, ng_bi, ng_tri)
        else:
            raw = eval_family_lm(scorer, ts, pools, ng_bi, ng_tri, fam, sent_by_item=sent_by_item)
        by_family[fam] = raw

    # ---- summarize
    out_fams = {}
    for fam, raw in by_family.items():
        base_rows = raw.get("base_lm") or []
        base_by_id = {r["id"]: r for r in base_rows}
        fam_out = {"n_tasks": len({t["id"] for t in tasks if t["family"] == fam}), "baselines": {}}
        for bname, rows in raw.items():
            if fam == "lm_block":
                rows = list(rows)
                nll = sum(r["nll"] for r in rows)
                ntok = sum(r["n_tokens"] for r in rows)
                nbytes = sum(r["n_bytes"] for r in rows)
                k_top = sum(r["top1_k"] for r in rows)
                summ = {"n_blocks": len(rows), "n_tokens": ntok, "n_bytes": nbytes,
                        "bpb": round(nll / max(nbytes, 1) / math.log(2), 4),
                        "nll_per_token": round(nll / max(ntok, 1), 4),
                        "top1": round(k_top / max(ntok, 1), 4),
                        "top1_wilson": wilson(k_top, ntok),
                        "per_book": {b: {"bpb": round(sum(r["nll"] for r in rows if r["book"] == b) /
                                                      max(sum(r["n_bytes"] for r in rows if r["book"] == b), 1) / math.log(2), 4),
                                          "top1": round(sum(r["top1_k"] for r in rows if r["book"] == b) /
                                                        max(sum(r["n_tokens"] for r in rows if r["book"] == b), 1), 4)}
                                     for b in sorted({r["book"] for r in rows})},
                        "rows": rows}
                if bname != "base_lm":
                    bb = {r["id"]: r for r in base_rows}
                    d_bpb = [r["bpb"] - bb[r["id"]]["bpb"] for r in rows if r["id"] in bb]
                    d_top = [r["top1"] - bb[r["id"]]["top1"] for r in rows if r["id"] in bb]
                    summ["bpb_delta_vs_base"] = round(float(np.mean(d_bpb)), 4) if d_bpb else None
                    summ["top1_delta_vs_base"] = round(float(np.mean(d_top)), 4) if d_top else None
            else:
                has_acc = any(r.get("correct") is not None for r in rows)
                summ = summarize_rows(rows, base_by_id if bname != "base_lm" else None, has_acc=has_acc)
                summ["rows"] = rows
                if fam == "paraphrase":
                    summ["paraphrase_agreement"] = paraphrase_agreement(rows)
                    for v in ("A", "B"):
                        vrows = [r for r in rows if r.get("variant") == v]
                        summ[f"variant_{v}"] = summarize_rows(vrows, None, has_acc=has_acc)
            fam_out["baselines"][bname] = summ
        out_fams[fam] = fam_out

    # ---- audit + ceiling
    cloze_open = [t for t in tasks if t["family"] == "cloze_open"]
    audit = {
        "n_tasks": len(tasks),
        "counts": {f: sum(1 for t in tasks if t["family"] == f) for f in sorted({t["family"] for t in tasks})},
        "unique_gold_words": len({t["meta"]["target_word"] for t in cloze_open}),
        "answer_token_len_hist": {str(k): sum(1 for t in cloze_open if t["answer_tokens"] == k)
                                  for k in sorted({t["answer_tokens"] for t in cloze_open})},
        "prompt_token_min": min(t["prompt_tokens"] for t in cloze_open),
        "prompt_token_max": max(t["prompt_tokens"] for t in cloze_open),
        "prev_sentence_used": sum(1 for t in cloze_open if t["meta"].get("prev_sentence_used")),
        "books": [b["book"] for b in meta["books"]],
        "leakage_16tok_shingle_rate": (meta.get("leakage") or {}).get("rate"),
        "legacy_x10_task_file_sha": legacy_reference(meta)["task_file_sha256"],
        "baseline_note": "base_lm == last-256 truncated: the 16k cortex context is 256 tokens, so the "
                         "no-memory baseline is by construction last-256 truncated (prompts <= 180 tokens; "
                         "lm_block windows are 256 tokens).",
    }
    mc = out_fams.get("cloze_mc")
    if mc:
        base_acc = mc["baselines"]["base_lm"].get("acc")
        orc = mc["baselines"].get("oracle_context", {})
        orc_acc = orc.get("acc")
        mc["oracle_ceiling"] = {"oracle_context_acc": orc_acc,
                               "oracle_context_k": orc.get("k"), "n_valid": orc.get("n"),
                               "headroom_over_base_pp": (round((orc_acc - base_acc) * 100, 2)
                                                         if orc_acc is not None and base_acc is not None else None),
                               "note": "per-task ceiling = oracle_context correctness (row field "
                                       "'correct' / 'oracle_context'); right-context fill-in-the-blank"}
    results["baselines"] = out_fams
    results["tasks_audit"] = audit
    results["frozen_legacy_reference"] = legacy_reference(meta)
    results["protocol"] = {"suite": gs.SUITE_NAME, "seed": gs.SEED,
                           "tasks_sha256": gs.sha256_file(gs.TASKS_PATH),
                           "meta_sha256": gs.sha256_file(gs.TASKS_META_PATH),
                           "config_sha256": gs.sha256_file(gs.CONFIG_PATH),
                           "families": families, "ngram_tokens_fit": int(n_fit),
                           "ngram_train_bin_sha256": gs.sha256_file(gs.TRAIN_BIN)}
    results["provenance"] = {
        "checkpoint": str(cortex.checkpoint_path),
        "checkpoint_sha256": gs.sha256_file(cortex.checkpoint_path),
        "lora_path": getattr(cortex, "lora_path", None),
        "lora_loaded": bool(getattr(cortex, "lora_loaded", False)),
        "lora_sha256": gs.sha256_file(cortex.lora_path) if getattr(cortex, "lora_path", None) else None,
        "tokenizer_sha256": gs.sha256_file(cortex.tok_path),
        "code_sha256": {f: gs.sha256_file(ROOT / f) for f in CODE_FILES},
        "command": "python3.13 eval_general_semantics.py " + " ".join(sys.argv[1:]),
    }
    results["elapsed_s"] = round(time.time() - t0, 1)
    Path(args.out).write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[gs-eval] wrote {args.out} elapsed={results['elapsed_s']}s")
    for fam, fo in out_fams.items():
        print(f"[{fam}] n={fo['n_tasks']}")
        for b, s in fo["baselines"].items():
            if fam == "lm_block":
                print(f"   {b:16s} bpb={s['bpb']} nll/tok={s['nll_per_token']} top1={s['top1']}")
            else:
                acc = s.get("acc") if s.get("acc") is not None else s.get("first_token_acc")
                print(f"   {b:16s} acc={acc} nll/tok={s.get('nll_per_token_mean')} "
                      f"delta_ci={s.get('paired_diff_ci')} p={s.get('mcnemar_p')}")


if __name__ == "__main__":
    main()
