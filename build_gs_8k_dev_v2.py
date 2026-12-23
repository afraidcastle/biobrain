"""build_gs_8k_dev_v2.py — 8k development ruler v2 (card t_b6002d79).

Adds two pre-registered mechanism families to the frozen 8k development ruler v1, built from
the SAME 29 held-out corpus_v2 books with the SAME whole-book bpe-8k encodings (exact token
boundary checks). The frozen v1 task file is read-only: read, sha-verified, copied verbatim
into v2 — never modified. Frozen 16k v1/v2 suites are never read or touched.

New families (both eval-only, never trained on):
  recall_para  (8/book -> 232): gold word span at q occurs 300-1000 tokens after a PARAPHRASE
               VARIANT of the same word (pre-registered morphological/orthographic/synonym
               relation from episodes_8k_ext.para_forms); the exact gold surface must NOT
               occur anywhere in the 1000-token memory region before q, so literal copying is
               impossible — the mechanism must generalise across surface form. Stream = natural
               held-out book tokens up to q; gold scored span-exact (teacher forced).
  recall_role  (6/book -> 174): + pre-registered ROLE-BINDING construction on held-out book
               tokens: 6 single-token role glyphs are bound to value spans `glyph value \\n`
               at permuted positions spread over the earlier part of a 1,024-token stream
               (all bindings >= 300 tokens before the query, outside the 256-token context),
               and the stream ends with the query `glyph` at position 1023. The gold is the
               value bound to that glyph (occurs exactly once in the stream, at its binding).
               Matching is structural (glyph -> value) rather than literal/semantic.
  All v1 families (cloze_open, cloze_mc, recall_far [primary], recall_near, lm_block) are
  copied verbatim, so v2 is a strict superset of the frozen v1 ruler.

Usage:
  python3.13 build_gs_8k_dev_v2.py            # build (refuses drift if frozen file exists)
  python3.13 build_gs_8k_dev_v2.py --check    # verify v1 sha, v2 sha, counts, boundaries
  python3.13 build_gs_8k_dev_v2.py --force    # overwrite v2 (never touches v1)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import build_gs_8k_dev as B  # noqa: E402
import episodes_8k_ext as E  # noqa: E402
import general_semantics as gs  # noqa: E402

SCHEMA = "general_semantics_8k_dev_v2"
SEED = 20261224
TASKS_V1 = B.TASKS_PATH
META_V1 = B.TASKS_META_PATH
TASKS_V2 = ROOT / "general_semantics_8k_dev_v2_tasks.jsonl"
META_V2 = ROOT / "general_semantics_8k_dev_v2_tasks.meta.json"
CONFIG_V2 = ROOT / "configs" / "gs8k_dev_v2.json"
NEW_FAMILIES = ("recall_para", "recall_role")
FAMILIES_V2 = tuple(B.FAMILIES) + NEW_FAMILIES
PARA_PER_BOOK = 8
ROLE_PER_BOOK = 6
PARA_BAND = (300, 1000)
ROLE_MIN_BACK = 300
ROLE_STREAM = 1024
ROLE_PREFIX_PAD = 24
ROLE_SEG_MIN = 10
EXPECTED_NEW = {"recall_para": PARA_PER_BOOK * 29, "recall_role": ROLE_PER_BOOK * 29}


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel_kind(gold_word: str, support: str) -> str:
    """Classify the paraphrase relation actually used by an item (reported, not gating)."""
    g, s = gold_word.lower(), support.strip().lower()
    if s == g:
        return "orthographic_case"
    if s in E.synonyms(g):
        return "synonym"
    if s in {x.lower() for x in E.morph_forms(g)}:
        return "morphological"
    return "other"


# ---------------------------------------------------------------- recall_para family
def build_para_for_book(bid: int, ids: np.ndarray):
    lo, hi = PARA_BAND
    n = len(ids)
    rng = random.Random(f"{SEED}:recall:para:{bid}")
    words = E.stream_words(ids, 0, n=n)
    by_surf = E.words_by_surface(words)
    tasks = []
    used_q = set()
    tries = 0
    while len(tasks) < PARA_PER_BOOK and tries < 40000:
        tries += 1
        q = int(rng.randint(hi + 48, n - 25))
        if q in used_q or q not in words:
            continue
        s, L = words[q]
        word = s[1:]
        if word.lower() in gs.STOP:
            continue
        gold = [int(x) for x in ids[q:q + L]]
        if B.SENTINEL_ID in gold or len(gold) != L or L > 4:
            continue
        if any(same for same in by_surf.get(s, []) if max(0, q - hi) <= same < q):
            continue
        cands = E.para_candidates(word, gold)
        p_lo, p_hi = max(0, q - hi), q - lo - 1
        best = None
        for cand, cs in cands:
            for p in by_surf.get(" " + cs, []):
                if p < p_lo or p > p_hi or p + len(cand) > q:
                    continue
                if p in words and words[p][0] == " " + cs and \
                        [int(x) for x in ids[p:p + len(cand)]] == [int(x) for x in cand]:
                    if best is None or p < best[0]:
                        best = (p, " " + cs, len(cand))
                    break
        if best is None:
            continue
        p, support, aL = best
        dist = q - p
        if not (lo <= dist <= hi):
            continue
        start = max(0, p - B.RECALL_PREFIX_PAD)
        stream = [int(x) for x in ids[start:q]]
        if not (B.RECALL_MIN_STREAM <= len(stream) <= B.RECALL_MAX_STREAM):
            continue
        # literal copy impossible: gold absent from the stream itself
        if E.occurs_in(ids, 0, start, q, gold):
            continue
        anchor_ids = [int(x) for x in ids[p:p + aL]]
        if anchor_ids == gold:
            continue
        rk = rel_kind(word, support)
        tasks.append({
            "id": f"recall_para:pg{bid}:{len(tasks):02d}", "family": "recall_para",
            "split": "heldout_corpus_v2_8k_books", "book": f"pg{bid}", "distance": int(dist),
            "band": [lo, hi], "fact_offset": int(p - start), "stream_tokens": len(stream),
            "ids": stream, "answer_ids": gold, "answer": " " + word, "answer_tokens": int(L),
            "anchor_ids": anchor_ids, "anchor_tokens": int(aL), "support_word": support,
            "relation": rk,
            "meta": {"target_word": word, "support_word": support, "relation": rk,
                     "q_abs": int(q), "p_abs": int(p), "stream_start_abs": int(start),
                     "fact_occurrence_token_pos": int(p - start)},
        })
        used_q.add(q)
    if len(tasks) < PARA_PER_BOOK:
        raise RuntimeError(f"pg{bid}: only {len(tasks)}/{PARA_PER_BOOK} recall_para tasks")
    return tasks


# ---------------------------------------------------------------- recall_role family
def build_role_for_book(bid: int, ids: np.ndarray):
    n = len(ids)
    rng = random.Random(f"{SEED}:recall:role:{bid}")
    tasks = []
    used_start = set()
    tries = 0
    K = E.K_ROLES
    while len(tasks) < ROLE_PER_BOOK and tries < 60000:
        tries += 1
        start = int(rng.randint(0, max(1, n - ROLE_STREAM - 2)))
        if start in used_start:
            continue
        base = np.asarray(ids[start:start + ROLE_STREAM], dtype=np.int64)
        if len(base) != ROLE_STREAM:
            continue
        if int(np.isin(base, E.ROLE_IDS).sum()) != 0:
            continue
        q = 1023
        lo, hi = 16, q - ROLE_MIN_BACK
        width = (hi - lo) / K
        pos = []
        cursor = lo - E.AB_BIND_GAP
        ok = True
        for i in range(K):
            a = lo + int(i * width) + 1
            b_end = lo + int((i + 1) * width) - 5
            if b_end <= a:
                ok = False
                break
            st = int(rng.randint(a, b_end - 1))
            low = max(a, cursor + E.AB_BIND_GAP)
            cand_order = list(range(max(st, low), b_end)) + list(range(low, min(st, b_end)))
            found = None
            for bb in cand_order:
                pv = E._pick_value(ids, start, base, bb, True)
                if pv is not None:
                    found = (bb, pv)
                    break
            if found is None:
                ok = False
                break
            pos.append(found)
            cursor = found[0]
        if not ok:
            continue
        perm = [int(x) for x in rng.sample(range(K), K)]
        bpos = [-1] * K
        blen = [0] * K
        bval = [None] * K
        for j, (bb, (Li, val)) in enumerate(pos):
            r = perm[j]
            bpos[r], blen[r], bval[r] = bb, Li, val
        if len({tuple(v) for v in bval}) != K:
            continue
        tgt = int(rng.randrange(K))
        gold = bval[tgt]
        L = len(gold)
        x = base.copy()
        for r in range(K):
            bb = bpos[r]
            x[bb] = E.ROLE_IDS[r]
            x[bb + 1 + blen[r]] = E.SEP_ID
        if any(x[bpos[r] + 1: bpos[r] + 1 + blen[r]].tolist() != bval[r] for r in range(K)):
            continue
        if bpos[tgt] + 1 + blen[tgt] >= q:
            continue
        x[q] = E.ROLE_IDS[tgt]
        # target value must occur exactly once in the stream (at its binding)
        n_occ = 0
        for h in np.flatnonzero(x == gold[0]):
            j = int(h)
            if j + L <= ROLE_STREAM and x[j:j + L].tolist() == gold:
                n_occ += 1
        if n_occ != 1:
            continue
        uvals, ucnts = np.unique(x, return_counts=True)
        cmap = {int(k): int(c) for k, c in zip(uvals, ucnts)}
        if any(cmap.get(E.ROLE_IDS[r], 0) != (2 if r == tgt else 1) for r in range(K)):
            continue
        stream = [int(v) for v in x[:q + 1]]          # 1024 tokens; last token = query glyph
        tasks.append({
            "id": f"recall_role:pg{bid}:{len(tasks):02d}", "family": "recall_role",
            "split": "heldout_corpus_v2_8k_books", "book": f"pg{bid}",
            "distance": int(q - bpos[tgt]), "band": [ROLE_MIN_BACK, q - 16],
            "fact_offset": int(bpos[tgt]), "stream_tokens": len(stream),
            "ids": stream, "answer_ids": [int(v) for v in gold], "answer": B.decode(gold),
            "answer_tokens": int(L),
            "meta": {"role_index": int(tgt), "role_glyph_id": int(E.ROLE_IDS[tgt]),
                     "bind_positions": [int(b) for b in bpos], "value_lengths": [int(z) for z in blen],
                     "target_binding_pos": int(bpos[tgt]), "q_abs": int(start + q),
                     "stream_start_abs": int(start), "fact_occurrence_token_pos": int(bpos[tgt])},
        })
        used_start.add(start)
    if len(tasks) < ROLE_PER_BOOK:
        raise RuntimeError(f"pg{bid}: only {len(tasks)}/{ROLE_PER_BOOK} recall_role tasks")
    return tasks


def mde_table():
    rates = {"p_0.01": 0.01, "p_0.03": 0.03, "p_0.05": 0.05, "p_0.10": 0.10, "p_0.20": 0.20,
             "p_0.50": 0.50, "p_0.70": 0.70}
    ns = {"cloze_open": 174, "cloze_mc": 174, "recall_far": 232, "recall_near": 87,
          "lm_block": 29, "recall_para": EXPECTED_NEW["recall_para"],
          "recall_role": EXPECTED_NEW["recall_role"]}
    out = {"formula": "MDE_pp ~= 2.8 * sqrt(2*p*(1-p)/n) * 100 (paired alpha=.05, power=.8)",
           "by_family": {k: {"n": int(v), "mde_pp_at_rates": {r: B.mde_pp(pv, int(v)) for r, pv in rates.items()}}
                         for k, v in ns.items()}}
    return out


def sum_check(tasks):
    """Boundary / integrity checks over v2 tasks (returns counts by family)."""
    counts = {}
    for t in tasks:
        counts[t["family"]] = counts.get(t["family"], 0) + 1
    for t in tasks:
        fam = t["family"]
        if fam in ("cloze_open",):
            assert B.encode(t["prompt"]) == t["prompt_ids"] and B.encode(t["answer"]) == t["answer_ids"]
            assert B.encode(t["prompt"] + t["answer"]) == t["prompt_ids"] + t["answer_ids"]
            assert B.SENTINEL_ID not in t["answer_ids"]
        elif fam == "cloze_mc":
            assert len(t["candidates"]) == 4 and len(t["candidate_ids"]) == 4
            for c, cid in zip(t["candidates"], t["candidate_ids"]):
                assert B.encode(c) == cid
            assert t["candidate_ids"][t["answer"]] == [int(x) for x in B.encode(" " + t["answer_text"])]
        elif fam in ("recall_far", "recall_near"):
            assert B.SENTINEL_ID not in t["answer_ids"]
            assert 1 <= len(t["answer_ids"]) <= B.MAX_ANSWER_TOKENS
            assert t["band"][0] <= t["distance"] <= t["band"][1]
            pos = t["meta"]["fact_occurrence_token_pos"]
            assert t["ids"][pos:pos + len(t["answer_ids"])] == t["answer_ids"]
        elif fam == "lm_block":
            assert len(t["ids"]) == B.LM_BLOCK_IDS and t["n_tokens"] == B.LM_BLOCK_TOKENS
        elif fam == "recall_para":
            assert B.SENTINEL_ID not in t["answer_ids"]
            assert 1 <= len(t["answer_ids"]) <= 4
            assert t["band"] == list(PARA_BAND) and t["band"][0] <= t["distance"] <= t["band"][1]
            assert len(t["ids"]) == t["stream_tokens"] <= B.RECALL_MAX_STREAM
            assert B.encode(t["answer"]) == t["answer_ids"] and t["answer"] == " " + t["meta"]["target_word"]
            fo = t["fact_offset"]
            assert t["ids"][fo:fo + t["anchor_tokens"]] == t["anchor_ids"]
            assert t["anchor_ids"] != t["answer_ids"]
            # literal copy impossible: gold absent from the stream
            assert not E.occurs_in(np.asarray(t["ids"]), 0, 0, len(t["ids"]), t["answer_ids"])
            # the anchor must be a paraphrase variant of the gold word and the exact gold surface
            # must not occur in the 1000-token memory region before q
            gf = E.para_forms(t["meta"]["target_word"])
            assert t["support_word"][1:] in gf or t["support_word"] in gf, (t["id"], t["support_word"], gf[:6])
        elif fam == "recall_role":
            assert len(t["ids"]) == ROLE_STREAM == 1024
            assert B.SENTINEL_ID not in t["answer_ids"]
            x = np.asarray(t["ids"], dtype=np.int64)
            tgt = t["meta"]["role_index"]
            assert int(x[1023]) == E.ROLE_IDS[tgt]
            for r in range(E.K_ROLES):
                assert int(np.count_nonzero(x == E.ROLE_IDS[r])) == (2 if r == tgt else 1)
            bpos = t["meta"]["bind_positions"]
            blen = t["meta"]["value_lengths"]
            for r in range(E.K_ROLES):
                assert int(x[bpos[r]]) == E.ROLE_IDS[r]
                assert int(x[bpos[r] + 1 + blen[r]]) == E.SEP_ID
            b = bpos[tgt]
            assert x[b + 1: b + 1 + len(t["answer_ids"])].tolist() == t["answer_ids"]
            assert 1023 - b >= ROLE_MIN_BACK
            n_occ = sum(1 for h in np.flatnonzero(x == t["answer_ids"][0])
                        if int(h) + len(t["answer_ids"]) <= 1024
                        and x[int(h):int(h) + len(t["answer_ids"])].tolist() == t["answer_ids"])
            assert n_occ == 1
        else:
            raise ValueError(fam)
    return counts


def build_all(force: bool = False):
    t0 = time.time()
    split_info = B.assert_unseen_split()
    v1_meta = json.loads(META_V1.read_text(encoding="utf-8"))
    v1_sha = B.sha256_file(TASKS_V1)
    if v1_sha != v1_meta["tasks_sha256"]:
        raise RuntimeError(f"frozen v1 dev ruler sha drift: {v1_sha[:12]} != {v1_meta['tasks_sha256'][:12]}")
    v1_tasks = [json.loads(l) for l in TASKS_V1.read_text(encoding="utf-8").splitlines() if l.strip()]
    arrs = B.build_heldout_books(force=False)
    new_tasks = []
    per_book = {}
    rel_counts = {"morphological": 0, "orthographic_case": 0, "synonym": 0, "other": 0}
    for bid in B.BOOK_IDS:
        ids = arrs[bid]
        para = build_para_for_book(bid, ids)
        role = build_role_for_book(bid, ids)
        new_tasks.extend(para)
        new_tasks.extend(role)
        for t in para:
            rel_counts[t["relation"]] = rel_counts.get(t["relation"], 0) + 1
        per_book[f"pg{bid}"] = {"recall_para": len(para), "recall_role": len(role)}
    tasks = v1_tasks + new_tasks
    tasks.sort(key=lambda t: (FAMILIES_V2.index(t["family"]), str(t["book"]), t["id"]))
    counts = sum_check(tasks)
    expected = dict(v1_meta["families"])
    expected.update(EXPECTED_NEW)
    if counts != expected:
        raise RuntimeError(f"v2 family counts {counts} != expected {expected}")
    payload = "\n".join(json.dumps(t, ensure_ascii=False, separators=(",", ":")) for t in tasks) + "\n"
    if TASKS_V2.exists() and not force:
        if TASKS_V2.read_text(encoding="utf-8") != payload:
            raise RuntimeError("frozen v2 dev ruler exists and differs; use --force to rebuild")
    TASKS_V2.write_text(payload, encoding="utf-8")
    sha = B.sha256_file(TASKS_V2)
    # v1 subset of v2 must be byte-identical (as task dicts) to the frozen v1 file
    v2_v1 = [t for t in tasks if t["family"] in B.FAMILIES]
    if v2_v1 != v1_tasks:
        raise RuntimeError("v1 subset inside v2 differs from the frozen v1 tasks")
    meta = {
        "schema": SCHEMA, "created_utc": now_utc(), "card": "t_b6002d79",
        "note": ("8k-tier DEVELOPMENT ruler v2: frozen v1 ruler (unchanged, sha verified) plus two "
                 "pre-registered mechanism families (recall_para, recall_role); eval-only, never trained on"),
        "seed": SEED, "vocab_size": B.VOCAB_SIZE,
        "tokenizer": str(B.TOK_PATH.relative_to(ROOT)).replace("\\", "/"),
        "tokenizer_sha256": B.sha256_file(B.TOK_PATH),
        "v1_tasks_sha256": v1_sha, "v1_n_tasks": len(v1_tasks),
        "tasks_sha256": sha, "tasks_bytes": TASKS_V2.stat().st_size,
        "n_tasks": len(tasks), "families": counts, "primary_family": B.PRIMARY_FAMILY,
        "extension_primary_family": "recall_para",
        "new_families": list(NEW_FAMILIES), "per_book_new": per_book,
        "para_relation_counts": rel_counts,
        "split": split_info, "mde": mde_table(), "bytes_per_token": B.BYTES_PER_TOKEN,
        "heldout_books_sha256": B.sha256_file(B.BOOKS_NPZ) if B.BOOKS_NPZ.exists() else None,
        "train_bin_sha256": B.sha256_file(B.TRAIN_BIN),
        "constants": {
            "para_per_book": PARA_PER_BOOK, "role_per_book": ROLE_PER_BOOK,
            "para_band": list(PARA_BAND), "role_min_back": ROLE_MIN_BACK, "role_stream": ROLE_STREAM,
            "role_prefix_pad": ROLE_PREFIX_PAD, "role_ids": list(E.ROLE_IDS),
            "role_strs": list(E.ROLE_STRS), "k_roles": E.K_ROLES, "sep_id": E.SEP_ID,
            "sentinel_id": B.SENTINEL_ID, "max_answer_tokens": B.MAX_ANSWER_TOKENS,
            "recall_max_stream": B.RECALL_MAX_STREAM, "recall_min_stream": B.RECALL_MIN_STREAM,
            "recall_prefix_pad": B.RECALL_PREFIX_PAD,
        },
        "v2_only_overlap_with_v1_families": {"note": "new families are independent items added after v1; v1 items unchanged"},
    }
    META_V2.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    cfg = {"schema": "gs8k_dev_v2_config", "note": "documentation mirror of build_gs_8k_dev_v2.py constants",
           "seed": SEED, "families": list(FAMILIES_V2), "counts": counts,
           "primary_family": B.PRIMARY_FAMILY, "extension_primary_family": "recall_para",
           "v1_tasks_sha256": v1_sha, "tasks_sha256": sha,
           "para_relation_counts": rel_counts, "constants": meta["constants"], "mde": meta["mde"]}
    CONFIG_V2.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_V2.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    print(f"[gs8k-dev-v2] wrote {TASKS_V2.name}: {len(tasks)} tasks {counts} sha {sha[:12]} "
          f"para_relations={rel_counts} ({time.time()-t0:.1f}s)", flush=True)
    return meta


def check_cmd():
    v1_meta = json.loads(META_V1.read_text(encoding="utf-8"))
    v1_sha = B.sha256_file(TASKS_V1)
    if v1_sha != v1_meta["tasks_sha256"]:
        raise RuntimeError("frozen v1 dev ruler sha mismatch")
    meta = json.loads(META_V2.read_text(encoding="utf-8"))
    sha = B.sha256_file(TASKS_V2)
    if sha != meta["tasks_sha256"] or sha != json.loads(CONFIG_V2.read_text(encoding="utf-8"))["tasks_sha256"]:
        raise RuntimeError("frozen v2 dev ruler sha mismatch")
    if meta["v1_tasks_sha256"] != v1_sha:
        raise RuntimeError("v2 meta records a different v1 sha")
    tasks = [json.loads(l) for l in TASKS_V2.read_text(encoding="utf-8").splitlines() if l.strip()]
    counts = sum_check(tasks)
    if counts != meta["families"]:
        raise RuntimeError(f"counts {counts} != meta {meta['families']}")
    v1_tasks = [json.loads(l) for l in TASKS_V1.read_text(encoding="utf-8").splitlines() if l.strip()]
    if [t for t in tasks if t["family"] in B.FAMILIES] != v1_tasks:
        raise RuntimeError("v1 subset inside v2 differs from frozen v1")
    print(f"[gs8k-dev-v2] check OK: {len(tasks)} tasks sha {sha[:12]} v1 sha {v1_sha[:12]}", flush=True)
    return {"ok": True, "sha256": sha, "v1_sha256": v1_sha, "counts": counts}


def load_v2():
    if not META_V2.exists():
        raise FileNotFoundError(f"missing {META_V2}; run build_gs_8k_dev_v2.py")
    meta = json.loads(META_V2.read_text(encoding="utf-8"))
    sha = B.sha256_file(TASKS_V2)
    if sha != meta["tasks_sha256"]:
        raise RuntimeError(f"8k dev v2 tasks sha mismatch: {sha[:12]} != {meta['tasks_sha256'][:12]}")
    tasks = [json.loads(l) for l in TASKS_V2.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_fam = {f: [] for f in FAMILIES_V2}
    for t in tasks:
        by_fam[t["family"]].append(t)
    return tasks, meta, by_fam, sha


def main():
    ap = argparse.ArgumentParser(description="Build/check the 8k development ruler v2")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.check:
        check_cmd()
        return
    build_all(force=args.force)


if __name__ == "__main__":
    main()
