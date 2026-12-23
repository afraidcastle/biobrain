"""eval_general_semantics_v2.py — FROZEN baseline evaluator & controls for general-semantics suite v2.

Writes `general_semantics_v2_baseline_results.json`. Baselines (pre-registered, see
general_semantics_protocol_v2.md):
  * base_lm          16k cortex, no memory (context = last <=255 tokens == last-256 truncated)
  * bigram / trigram interpolated Witten-Bell token n-grams fit on first 12M tokens of train.bin
  * bm25_note        top-1 BM25 sentence from the SAME book prepended in the note slot
                      (task sentence + any sentence containing the gold word excluded, v1 rule)
  * shuffled_memory  same slot with a random sentence from a DIFFERENT unseen book
  * wrong_book_note  same slot with a deterministic BM25 note retrieved from a DIFFERENT unseen book
  * oracle_context   fill-in-the-blank pseudo-likelihood ceiling (left + right context)

Only frozen baselines are recorded here; NO new mechanism is evaluated or tuned on suite v2.

Usage:
  python3.13 eval_general_semantics_v2.py [--families cloze_open,cloze_mc,...] [--out path]
  python3.13 eval_general_semantics_v2.py --merge-files a.json,b.json --out final.json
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
import general_semantics_v2 as gsv2

CODE_FILES = ("general_semantics.py", "general_semantics_v2.py",
              "build_general_semantics_v2.py", "eval_general_semantics_v2.py")


# --------------------------------------------------------------------------- io

def load_tasks():
    tasks = [json.loads(l) for l in gsv2.TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    meta = json.loads(gsv2.TASKS_META_PATH.read_text(encoding="utf-8"))
    sha = gs.sha256_file(gsv2.TASKS_PATH)
    if sha != meta.get("tasks_sha256"):
        raise RuntimeError(f"v2 task file sha {sha[:12]} != meta tasks_sha256 {str(meta.get('tasks_sha256'))[:12]}")
    return tasks, meta


def v1_reference() -> dict:
    """Verify the frozen v1 files are byte-identical to their recorded shas (never mutated)."""
    files = {}
    ok = True
    for rel, sha in gsv2_v1_shas().items():
        p = ROOT / rel
        cur = gs.sha256_file(p) if p.exists() else None
        files[rel] = {"expected": sha, "actual": cur, "ok": cur == sha}
        ok = ok and (cur == sha)
    return {"v1_files_sha256": files, "all_v1_files_untouched": ok}


def gsv2_v1_shas():
    from build_general_semantics_v2 import V1_FROZEN_FILES
    return V1_FROZEN_FILES


# --------------------------------------------------------------- cortex scorer

def torch_log_softmax(x):
    import torch
    return torch.log_softmax(x, dim=-1)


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
        pid = [int(x) for x in pid]
        aid = [int(x) for x in aid]
        seq = pid + aid[:-1]
        if len(seq) > self.max_ctx:
            raise ValueError("span context exceeds max_ctx")
        logits = self._logits(seq)
        sl = logits[len(pid) - 1: len(pid) - 1 + len(aid)]
        logp = torch_log_softmax(sl)
        nll = float(-sum(float(logp[i, t]) for i, t in enumerate(aid)))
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
    text, _ids = gsv2.load_book(bid)
    sents = gs.sentences_of(text)
    words = [gs.words_lower(s) for s in sents]
    return sents, words, gs.BM25(words)


def make_note_prompt_and_ids(note_text, prompt, answer_texts, budget=248):
    max_a = max(len(gs.encode(a)) for a in answer_texts)
    pid = gs.encode(prompt)
    room = budget - max_a - len(pid) - 2
    if room < 8:
        return None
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


def pick_wrong_book_note(pools, own_book, gold, prompt, sentence_sha1, rng):
    """Top-1 BM25 sentence from a deterministic DIFFERENT unseen book (gold-word sentences excluded)."""
    other_books = [b for b in pools if b != own_book]
    rb = rng.choice(other_books)
    sents, words, bm = pools[rb]
    excl = gsv2.note_exclusion_indices(sents, gold, sentence_sha1)
    q = gs.words_lower(prompt)[-24:]
    top = bm.top(q, exclude=excl, k=1)
    if top and len(top) and top[0][1] > 0:
        return sents[top[0][0]], rb
    cands = [s for i, s in enumerate(sents) if i not in excl and 20 <= len(s) <= 220]
    if not cands:
        cands = sents
    return rng.choice(cands), rb


def target_suffix(sentence: str, target: str, prompt: str) -> str:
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

def _open_row(t, r):
    return {"id": t["id"], "book": t["book"], "correct": r["span_exact_top1"],
            "first_token_top1": r["first_token_top1"], "nll": r["nll"],
            "n_tokens": r["n_tokens"], "nll_per_token": r["nll_per_token"],
            "pred_id": r["pred_id"], "pred": gs.decode([r["pred_id"]]) if r["pred_id"] is not None else ""}


def eval_family_lm(scorer, tasks, pools, ng_bi, ng_tri, family, sent_by_item=None, log=print):
    sent_by_item = sent_by_item or {}
    out = {}
    t0 = time.time()
    if family in ("cloze_open", "paraphrase"):
        names = ["base_lm", "bigram", "trigram", "bm25_note", "shuffled_memory", "wrong_book_note"]
        if family == "cloze_open":
            names.append("oracle_context")
        buckets = {n: [] for n in names}
        for t in tasks:
            pid = gs.encode(t["prompt"])
            aid = gs.encode(t["answer"])
            gold = t["meta"]["target_word"]
            r = scorer.score_span(pid, aid)
            row = _open_row(t, r)
            if family == "paraphrase":
                row["variant"] = t["variant"]; row["item_id"] = t["item_id"]
            buckets["base_lm"].append(row)
            for bname, ng in (("bigram", ng_bi), ("trigram", ng_tri)):
                rb = ngram_open_row(ng, pid, aid)
                rr = _open_row(t, rb)
                if family == "paraphrase":
                    rr["variant"] = t["variant"]; rr["item_id"] = t["item_id"]
                buckets[bname].append(rr)
            # BM25 same-book note (v1 note-exclusion rule)
            sents, words, bm = pools[t["book"]]
            q = gs.words_lower(t["prompt"])[-24:]
            excl = gsv2.note_exclusion_indices(sents, gold, t["meta"].get("sentence_sha1"))
            top = bm.top(q, exclude=excl, k=1)
            note = sents[top[0][0]] if top else ""
            for bname, note_text in (
                ("bm25_note", note),
                ("shuffled_memory", pick_shuffled_sentence(
                    pools, t["book"], gold, random.Random(f"{gsv2.SEED}:shuffle:{t['id']}"))),
                ("wrong_book_note", pick_wrong_book_note(
                    pools, t["book"], gold, t["prompt"], t["meta"].get("sentence_sha1"),
                    random.Random(f"{gsv2.SEED}:wrongbook:{t['id']}"))[0]),
            ):
                comp = make_note_prompt_and_ids(note_text, t["prompt"], [t["answer"]])
                if comp is None:
                    sk = {"id": t["id"], "book": t["book"], "correct": 0,
                          "first_token_top1": 0, "nll": None, "n_tokens": None,
                          "nll_per_token": None, "pred_id": None, "pred": "",
                          "skipped": "note_budget_or_boundary"}
                    if family == "paraphrase":
                        sk["variant"] = t["variant"]; sk["item_id"] = t["item_id"]
                    buckets[bname].append(sk)
                else:
                    nxt, npid = comp
                    rn = scorer.score_span(npid, aid)
                    rr = _open_row(t, rn)
                    if family == "paraphrase":
                        rr["variant"] = t["variant"]; rr["item_id"] = t["item_id"]
                    buckets[bname].append(rr)
            if family == "cloze_open":
                suffix = target_suffix(t["meta"]["sentence"], gold, t["prompt"])
                sid = gs.encode(suffix) if suffix else []
                if sid:
                    ok_b = gs.boundary_exact(t["prompt"] + t["answer"], suffix)[0]
                    if not ok_b or len(pid) + len(aid) + len(sid) - 1 > 255:
                        sid = []
                if sid:
                    ll, _ob = scorer.oracle_joint(pid, [aid], sid)
                    nll = ll[0]["nll"]; ntok = len(aid) + len(sid)
                else:
                    nll = r["nll"]; ntok = len(aid)
                buckets["oracle_context"].append({
                    "id": t["id"], "book": t["book"], "correct": None,
                    "nll": nll, "n_tokens": ntok, "nll_per_token": nll / max(ntok, 1),
                    "pred_id": None, "pred": "", "note": "pseudo-NLL (gold only)"})
        out = buckets
    elif family == "cloze_mc":
        names = ["base_lm", "bigram", "trigram", "bm25_note", "shuffled_memory",
                 "wrong_book_note", "oracle_context"]
        buckets = {n: [] for n in names}
        for t in tasks:
            pid = gs.encode(t["prompt"])
            cids = [gs.encode(c) for c in t["candidates"]]
            ans = int(t["answer"])
            gold = t["meta"]["target_word"]
            rows, best = scorer.score_candidates(pid, cids)
            buckets["base_lm"].append({
                "id": t["id"], "book": t["book"], "correct": int(best == ans),
                "nll": rows[ans]["nll"], "n_tokens": rows[ans]["n"],
                "nll_per_token": rows[ans]["nll_per_token"], "pred_id": best,
                "pred": t["candidates"][best].strip(), "gold": t["candidates"][ans].strip(),
                "choices": t["candidates"], "choice_nll": [r["nll"] for r in rows],
                "answer_index": ans, "distractor_types": t["meta"].get("distractor_types_by_option")})
            for bname, ng in (("bigram", ng_bi), ("trigram", ng_tri)):
                rb = ngram_mc_row(ng, pid, cids)
                bt = min(range(len(rb)), key=lambda j: rb[j]["nll_per_token"])
                buckets[bname].append({
                    "id": t["id"], "book": t["book"], "correct": int(bt == ans),
                    "nll": rb[ans]["nll"], "n_tokens": rb[ans]["n"],
                    "nll_per_token": rb[ans]["nll_per_token"], "pred_id": bt,
                    "pred": t["candidates"][bt].strip()})
            sents, words, bm = pools[t["book"]]
            q = gs.words_lower(t["prompt"])[-24:]
            excl = gsv2.note_exclusion_indices(sents, gold, t["meta"].get("sentence_sha1"))
            top = bm.top(q, exclude=excl, k=1)
            note = sents[top[0][0]] if top else ""
            for bname, note_text in (
                ("bm25_note", note),
                ("shuffled_memory", pick_shuffled_sentence(
                    pools, t["book"], gold, random.Random(f"{gsv2.SEED}:shuffle:{t['id']}"))),
                ("wrong_book_note", pick_wrong_book_note(
                    pools, t["book"], gold, t["prompt"], t["meta"].get("sentence_sha1"),
                    random.Random(f"{gsv2.SEED}:wrongbook:{t['id']}"))[0]),
            ):
                comp = make_note_prompt_and_ids(note_text, t["prompt"], t["candidates"])
                if comp is None:
                    buckets[bname].append({"id": t["id"], "book": t["book"], "correct": 0, "nll": None,
                                           "n_tokens": None, "nll_per_token": None, "pred_id": None,
                                           "pred": "", "skipped": "note_budget_or_boundary"})
                else:
                    _nxt, npid = comp
                    nr, nb = scorer.score_candidates(npid, cids)
                    buckets[bname].append({
                        "id": t["id"], "book": t["book"], "correct": int(nb == ans),
                        "nll": nr[ans]["nll"], "n_tokens": nr[ans]["n"],
                        "nll_per_token": nr[ans]["nll_per_token"], "pred_id": nb,
                        "pred": t["candidates"][nb].strip()})
            sentence = t["meta"].get("sentence") or sent_by_item.get(t["item_id"], "")
            suffix = target_suffix(sentence, gold, t["prompt"]) if sentence else ""
            sid = gs.encode(suffix) if suffix else []
            orc_ok = bool(sid)
            if orc_ok:
                for c in t["candidates"]:
                    if not gs.boundary_exact(t["prompt"] + c, suffix)[0]:
                        orc_ok = False
                        break
            if orc_ok:
                orows, obest = scorer.oracle_joint(pid, cids, sid)
                buckets["oracle_context"].append({
                    "id": t["id"], "book": t["book"], "correct": int(obest == ans),
                    "nll": orows[ans]["nll"], "n_tokens": orows[ans]["n"],
                    "nll_per_token": orows[ans]["nll_per_token"], "pred_id": obest,
                    "pred": t["candidates"][obest].strip(), "oracle_context": True})
            else:
                buckets["oracle_context"].append({
                    "id": t["id"], "book": t["book"], "correct": None, "nll": None,
                    "n_tokens": None, "nll_per_token": None, "pred_id": None, "pred": "",
                    "skipped": "no_right_context"})
        out = buckets
    else:
        raise ValueError(f"eval_family_lm does not handle {family}")
    log(f"[gs2-eval] family={family} n={len(tasks)} baselines={list(out)} ({time.time()-t0:.1f}s)")
    return out


def eval_family_lm_block(scorer, tasks, ng_bi, ng_tri, ctx=256):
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


def summarize_all(tasks, by_family):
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
                    summ["paraphrase_agreement"] = gsv2.paraphrase_agreement(rows)
                    for v in sorted({r.get("variant") for r in rows if r.get("variant")}):
                        vrows = [r for r in rows if r.get("variant") == v]
                        summ[f"variant_{v}"] = summarize_rows(vrows, None, has_acc=has_acc)
            fam_out["baselines"][bname] = summ
        out_fams[fam] = fam_out
    return out_fams


def add_oracle_ceiling(out_fams):
    mc = out_fams.get("cloze_mc")
    if mc:
        base_acc = mc["baselines"]["base_lm"].get("acc")
        orc = mc["baselines"].get("oracle_context", {})
        orc_acc = orc.get("acc")
        mc["oracle_ceiling"] = {
            "oracle_context_acc": orc_acc, "oracle_context_k": orc.get("k"),
            "n_valid": orc.get("n"),
            "headroom_over_base_pp": (round((orc_acc - base_acc) * 100, 2)
                                      if orc_acc is not None and base_acc is not None else None),
            "note": "per-task ceiling = oracle_context correctness (row field 'correct'); right-context fill-in-the-blank",
        }


def build_audit(tasks, meta):
    cloze_open = [t for t in tasks if t["family"] == "cloze_open"]
    audit = {
        "n_tasks": len(tasks),
        "counts": {f: sum(1 for t in tasks if t["family"] == f) for f in sorted({t["family"] for t in tasks})},
        "unique_gold_words": len({t["meta"]["target_word"] for t in cloze_open}),
        "answer_token_len_hist": {str(k): sum(1 for t in cloze_open if t["answer_tokens"] == k)
                                  for k in sorted({t["answer_tokens"] for t in cloze_open})},
        "multi_token_spans": sum(1 for t in cloze_open if t["answer_tokens"] >= 2),
        "prompt_token_min": min(t["prompt_tokens"] for t in cloze_open),
        "prompt_token_max": max(t["prompt_tokens"] for t in cloze_open),
        "prev_sentence_used": sum(1 for t in cloze_open if t["meta"].get("prev_sentence_used")),
        "books": [b["book"] for b in meta["books"]],
        "book_genres": {b["book"]: b["genre"] for b in meta["books"]},
        "leakage_16tok_shingle_rate": (meta.get("leakage") or {}).get("rate"),
        "leakage_total": {"matched": (meta.get("leakage") or {}).get("matched"),
                          "windows": (meta.get("leakage") or {}).get("total_windows")},
        "paraphrase_templates": {k: sum(1 for t in tasks if t["family"] == "paraphrase" and t.get("variant") == k)
                                 for k in gsv2.TEMPLATE_LABELS},
        "distractor_balance": {k: sum(1 for t in tasks if t["family"] == "cloze_mc"
                                      for ty in t["meta"]["distractor_types_by_option"] if ty == k)
                               for k in gsv2.DISTRACTOR_TYPES},
        "blind_freeze": True,
        "baseline_note": "base_lm == last-256 truncated: the 16k cortex context is 256 tokens, so the no-memory "
                         "baseline is by construction last-256 truncated (prompts <= 180 tokens; lm_block windows 256).",
    }
    return audit


def print_summary(out_fams):
    for fam, fo in out_fams.items():
        print(f"[{fam}] n={fo['n_tasks']}")
        for b, s in fo["baselines"].items():
            if fam == "lm_block":
                print(f"   {b:16s} bpb={s['bpb']} nll/tok={s['nll_per_token']} top1={s['top1']}")
            else:
                acc = s.get("acc") if s.get("acc") is not None else s.get("first_token_acc")
                print(f"   {b:16s} acc={acc} nll/tok={s.get('nll_per_token_mean')} "
                      f"delta_ci={s.get('paired_diff_ci')} p={s.get('mcnemar_p')}")


# ---------------------------------------------------------------------- merge

def merge_partials(paths, out_path):
    """Merge partial runs (different families and/or shards of the same family) into one results file."""
    parts = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    base = parts[0]
    tasks, _meta = load_tasks()
    raw_by_fam = {}
    for p in parts:
        for fam, fo in p.get("baselines", {}).items():
            fam_raw = raw_by_fam.setdefault(fam, {})
            for bname, summ in fo.get("baselines", {}).items():
                rows = summ.get("rows")
                if rows is None:
                    raise RuntimeError(f"partial {fam}/{bname} has no rows to merge")
                fam_raw.setdefault(bname, []).extend(rows)
    out_fams = summarize_all(tasks, raw_by_fam)
    add_oracle_ceiling(out_fams)
    out = {
        "suite": gsv2.SUITE_NAME,
        "baselines": out_fams,
        "tasks_audit": base["tasks_audit"],
        "v1_reference": base["v1_reference"],
        "protocol": base["protocol"],
        "provenance": dict(base["provenance"]),
        "elapsed_s": round(sum(p.get("elapsed_s", 0) for p in parts), 1),
        "merged_from": [str(p) for p in paths],
        "partial_commands": [p.get("provenance", {}).get("command") for p in parts],
    }
    out["protocol"]["families"] = sorted(out_fams)
    out["protocol"]["merged_partial_count"] = len(parts)
    out["protocol"]["merged_partial_commands"] = out["partial_commands"]
    Path(out_path).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[gs2-eval] merged {len(parts)} partials -> {out_path} ({sorted(out_fams)})")
    print_summary(out_fams)


# ----------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="cloze_open,cloze_mc,paraphrase,lm_block")
    ap.add_argument("--out", default=str(gsv2.RESULTS_PATH))
    ap.add_argument("--ngram-tokens", type=int, default=12_000_000)
    ap.add_argument("--device", default=None)
    ap.add_argument("--merge-files", default=None, help="comma-separated partial result JSONs to merge")
    ap.add_argument("--shard", default=None, help="i/n: evaluate only task indices j%%n==i of each family (0-based)")
    args = ap.parse_args()
    if args.merge_files:
        merge_partials([x.strip() for x in args.merge_files.split(",") if x.strip()], args.out)
        return
    t0 = time.time()
    tasks, meta = load_tasks()
    config = json.loads(gsv2.CONFIG_PATH.read_text(encoding="utf-8"))
    families = [f.strip() for f in args.families.split(",") if f.strip()]

    import torch
    train = np.memmap(gsv2.TRAIN_BIN, dtype=np.uint16, mode="r")
    n_fit = min(int(args.ngram_tokens), len(train))
    fit_ids = np.asarray(train[:n_fit]).astype(np.int64)
    t_n = time.time()
    ng_bi = gs.TokenNGram(order=2).fit(fit_ids)
    ng_tri = gs.TokenNGram(order=3).fit(fit_ids)
    print(f"[gs2-eval] ngram fit on {n_fit} train tokens ({time.time()-t_n:.1f}s)", flush=True)

    pools = {}
    for bid in gsv2.BOOK_IDS:
        pools[f"pg{bid}"] = _book_sentence_pool(bid)

    from cortex_v2 import OwnCortex
    cortex = OwnCortex(gsv2.CHECKPOINT, device=args.device)
    scorer = LmScorer(cortex)
    print(f"[gs2-eval] cortex params={sum(p.numel() for p in cortex.model.parameters())} ctx={cortex.ctx} "
          f"lora_loaded={cortex.lora_loaded} ({time.time()-t0:.1f}s)", flush=True)

    by_family = {}
    sent_by_item = {t["item_id"]: t["meta"]["sentence"] for t in tasks if t["family"] == "cloze_open"}
    shard_i, shard_n = (None, None)
    if args.shard:
        shard_i, shard_n = (int(x) for x in args.shard.split("/"))
        if shard_n < 1 or not (0 <= shard_i < shard_n):
            raise SystemExit("invalid --shard (expected i/n with 0 <= i < n)")
    for fam in families:
        ts = [t for t in tasks if t["family"] == fam]
        if shard_n is not None:
            ts = [t for j, t in enumerate(ts) if j % shard_n == shard_i]
        if fam == "lm_block":
            raw = eval_family_lm_block(scorer, ts, ng_bi, ng_tri)
        else:
            raw = eval_family_lm(scorer, ts, pools, ng_bi, ng_tri, fam, sent_by_item=sent_by_item)
        by_family[fam] = raw

    out_fams = summarize_all(tasks, by_family)
    add_oracle_ceiling(out_fams)
    results = {
        "suite": gsv2.SUITE_NAME,
        "baselines": out_fams,
        "tasks_audit": build_audit(tasks, meta),
        "v1_reference": v1_reference(),
        "protocol": {"suite": gsv2.SUITE_NAME, "seed": gsv2.SEED,
                     "tasks_sha256": gs.sha256_file(gsv2.TASKS_PATH),
                     "meta_sha256": gs.sha256_file(gsv2.TASKS_META_PATH),
                     "config_sha256": gs.sha256_file(gsv2.CONFIG_PATH),
                     "families": families, "ngram_tokens_fit": int(n_fit),
                     "ngram_train_bin_sha256": gs.sha256_file(gsv2.TRAIN_BIN),
                     "blind_freeze": True},
        "provenance": {
            "checkpoint": str(cortex.checkpoint_path),
            "checkpoint_sha256": gs.sha256_file(cortex.checkpoint_path),
            "lora_path": getattr(cortex, "lora_path", None),
            "lora_loaded": bool(getattr(cortex, "lora_loaded", False)),
            "lora_sha256": gs.sha256_file(cortex.lora_path) if getattr(cortex, "lora_path", None) else None,
            "tokenizer_sha256": gs.sha256_file(cortex.tok_path),
            "code_sha256": {f: gs.sha256_file(ROOT / f) for f in CODE_FILES},
            "command": "python3.13 eval_general_semantics_v2.py " + " ".join(sys.argv[1:]),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[gs2-eval] wrote {args.out} elapsed={results['elapsed_s']}s")
    print_summary(out_fams)


if __name__ == "__main__":
    main()
