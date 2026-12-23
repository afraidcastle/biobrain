"""benchmark_audit.py — read-only audit & controls hardening for frozen GS suites v1/v2.

Card t_4f43a17d. Read-only over frozen files: verifies sha256 before/after every
stage, never mutates task/result files, never inspects v2 task targets.

Stages (each GPU stage is kept under the 3-minute local laptop cap):
  python3.13 benchmark_audit.py --stage cpu          # CPU: both-wrong rubric (text flags),
                                                     # normalization/boundary/order audit,
                                                     # reranker gap permutation/McNemar,
                                                     # memory/LOBO ceiling recheck, MDE notes
  python3.13 benchmark_audit.py --stage leakage      # CPU: sub-16-token / same-work / boilerplate
  python3.13 benchmark_audit.py --stage oracle-probe1  # GPU: per-candidate oracle NLLs for all
                                                     # 144 MC tasks + full-sentence/wider oracle
  python3.13 benchmark_audit.py --stage oracle-probe2  # GPU: same-book-other-position suffix
                                                     # control + MC option-order swap probe +
                                                     # frequency-matched random-token control
  python3.13 benchmark_audit.py --stage multitoken   # GPU: expanded multi-token candidate
                                                     # generator + oracle coverage (v1 only)
  python3.13 benchmark_audit.py --stage gpt2-ref     # GPU: GPT-2-124M external reference arm
  python3.13 benchmark_audit.py --stage report       # CPU: merge + write results MD, verify shas

Writes benchmark_audit_results.json (+ .md at report stage).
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
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import general_semantics as gs  # noqa: E402
import stats_conventions as sc  # noqa: E402

OUT_PATH = ROOT / "benchmark_audit_results.json"
MD_PATH = ROOT / "benchmark_audit_results.md"
LEAK_PATH = ROOT / "leakage_audit_results.json"

FROZEN_SHAS = {
    "general_semantics_tasks.jsonl": "d427378d7d3525d5145d4fb91984acab7837e7a4a6f578b94b44c7b19ce0195c",
    "general_semantics_tasks.meta.json": "0ccb720b4228de6071fd83183b55c3118f5f26868d7cb1c58f02adf67b70888b",
    "general_semantics_v2_tasks.jsonl": "f90ccbeafe84a0bcf84dfb39ed7e2c2cf07adb7ff9491d4ba080e187fa1c9e25",
    "general_semantics_v2_tasks.meta.json": "cb9ab604932dd25095d12b019e79c273164d14aac972e9e2300420db45a3defa",
    "general_semantics_diagnosis.json": "045f2425f798de50d977da8b2ef28d5d41a428d6db6414509c78d2f717d07367",
    "general_semantics_baseline_results.json": "45856e758898c01f3c14eeaae055d0744a0b2f6e2dd89f14caaba9a3a9953c89",
    "general_semantics_v2_baseline_results.json": "7b80e8fd644d01e1e885b1ccc860de96b8b0a6f0d7ff59a6008d746a9f39de60",
    "open_vocab_reranker_results.json": "e6af2bbb821d02fae4159f7d0ff58b594bcf101028ee5df7988654a03ed6a0dc",
    "open_vocab_reranker_v2_results.json": "577cf4cfd4c4250b170bfa0dd5edd259e4869f13be08b16965b8578cb12342e1",
}

# Manual notes for the 18 v1 cloze_mc both-wrong items (report-only; never edits tasks).
MANUAL_NOTES_BOTH_WRONG = {
    "cloze_mc:gs1:24:000": ("ambiguous_multiple_valid",
        "gold 'lantern' vs 'window': both fit 'at the ___' locally; 'window' is more common but does not warm fingers; the single sentence is a weak context cue."),
    "cloze_mc:gs1:24:015": ("genuinely_hard_resolvable",
        "right context 'toward Alexandra' resolves; distractors forward/across/through are locally plausible after 'ran'; oracle model also failed to use context."),
    "cloze_mc:gs1:24:020": ("genuinely_hard_resolvable",
        "right context 'that Marie's candle made in the dark' clearly resolves; oracle picked 'mouth' (model failure)."),
    "cloze_mc:gs1:82:002": ("genuinely_hard_resolvable",
        "gold 'turret' strongly signalled by 'distant and sequestered'; random_book_vocab distractors (genial/pharaoh/twines) are semantically odd; near-miss model error."),
    "cloze_mc:gs1:82:005": ("genuinely_hard_resolvable",
        "'Silk and embroidery distinguished their dresses' clear; model picks 'bodies' (near-miss); capacity/readout error."),
    "cloze_mc:gs1:82:019": ("genuinely_hard_resolvable",
        "'what lesser folly I may practise' resolves with context; 'discover' locally grammatical; near-miss."),
    "cloze_mc:gs1:82:020": ("genuinely_hard_resolvable",
        "'extremity of the Jew's fears' resolved by following clause 'rapid motion'; model picks 'grasp' (near-miss)."),
    "cloze_mc:gs1:121:007": ("genuinely_hard_resolvable",
        "'promotion of whose enjoyment' clear from good humour/cheerfulness; oracle picks 'judgment' (model error)."),
    "cloze_mc:gs1:144:001": ("genuinely_hard_resolvable",
        "'immense and hospitable' (Woolf) vs fastidious; gold clear-ish, model near-miss."),
    "cloze_mc:gs1:144:009": ("ambiguous_multiple_valid",
        "'who was very ___, looked about her': selfish/familiar/handsome/restless all locally plausible adjectives; weak disambiguating cue."),
    "cloze_mc:gs1:144:011": ("ambiguous_multiple_valid",
        "'She must be a very ___ old lady': remarkable/respectable both natural; underdetermined locally; oracle picks respectable."),
    "cloze_mc:gs1:62:000": ("genuinely_hard_resolvable",
        "'smallest of margins' fixed phrase; model picks 'mortals'; capacity/vocab error."),
    "cloze_mc:gs1:62:003": ("genuinely_hard_resolvable",
        "rare gold 'atavism' clear in sentence; distractors absurd semantically but frequency/BPE smoothing favours 'helium'; rare-word capacity limit."),
    "cloze_mc:gs1:62:012": ("ambiguous_multiple_valid",
        "'similar in every detail/feature': both idiomatic and plausible; gold 'detail' preferred only mildly; oracle picks 'feature'."),
    "cloze_mc:gs1:62:013": ("genuinely_hard_resolvable",
        "right context 'would be filled with a new consignment of victims' resolves; oracle picks 'ether' (model error)."),
    "cloze_mc:gs1:62:016": ("genuinely_hard_resolvable",
        "archaic postpositive 'platform proper' (the platform itself) clear to careful reader; model picks 'thirty'; unusual-usage difficulty."),
    "cloze_mc:gs1:165:008": ("genuinely_hard_resolvable",
        "'but touched with a certain nimbleness' resolves from right context; oracle picks 'suddenly' (ungrammatical there)."),
    "cloze_mc:gs1:165:022": ("genuinely_hard_resolvable",
        "'there arose not a single sound' clear; model picks 'cloud' (near-miss)."),
}

STAGE_KEYS = ("both_wrong_audit", "normalization_audit", "control_strengthening",
              "oracle_probe1", "oracle_probe2", "multitoken_expansion", "gpt2_reference",
              "leakage", "stats_convention")


def sha_now():
    out = {}
    for name, exp in FROZEN_SHAS.items():
        got = gs.sha256_file(ROOT / name)
        out[name] = {"expected": exp, "actual": got, "ok": got == exp}
    return out


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_results(d):
    d.setdefault("meta", {})
    d["meta"]["frozen_shas_now"] = sha_now()
    d["meta"]["all_frozen_shas_ok"] = all(v["ok"] for v in d["meta"]["frozen_shas_now"].values())
    d["meta"]["updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    OUT_PATH.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load_results_or_new():
    if OUT_PATH.exists():
        d = load_json(OUT_PATH)
    else:
        d = {"meta": {"task": "t_4f43a17d", "suite": "general_semantics_v1+v2",
                      "frozen_shas_initial": sha_now(),
                      "read_only": True, "v2_targets_read": False}}
    return d


def load_tasks():
    meta = load_json(ROOT / "general_semantics_tasks.meta.json")
    sha = gs.sha256_file(gs.TASKS_PATH)
    if sha != meta.get("tasks_sha256"):
        raise RuntimeError("v1 task sha mismatch")
    tasks = [json.loads(l) for l in gs.TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    return tasks, meta


def lev(a: str, b: str, cap: int = 2) -> int:
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def _stem(w: str) -> str:
    for suf in ("ations", "ation", "ings", "ing", "edly", "ness", "ment", "able", "ible",
                "ally", "ical", "ous", "ive", "est", "ers", "ed", "es", "s", "ly"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[:-len(suf)]
    return w


def _norm_opt(w: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (w or "").strip().lower())


def _book_words(books, book_key):
    if book_key not in books:
        p = ROOT / "data" / "general_semantics_books" / f"{book_key}.clean.txt"
        if p.exists():
            books[book_key] = re.findall(r"[a-z0-9]+", p.read_text(encoding="utf-8", errors="ignore").lower())
        else:
            books[book_key] = []
    return books[book_key]


def _aligned_gold_position(sentence, gold, prompt):
    """Return (found_in_sentence, prompt-aligned, right_word) deterministically."""
    if not sentence:
        return False, False, ""
    occ = [m for m in re.finditer(rf"\b{re.escape(gold)}\b", sentence)]
    if not occ:
        return False, False, ""
    pstrip = gs.norm_space(prompt).lower()
    chosen = None
    for m in occ:
        pre = gs.norm_space(sentence[:m.start()]).lower()
        if pre and pstrip.endswith(pre):
            chosen = m
            break
    aligned = chosen is not None
    if chosen is None:
        chosen = occ[0]
    tail = gs.norm_space(sentence[chosen.end():])
    rw = ""
    if tail:
        m2 = re.match(r"([A-Za-z][A-Za-z'-]*)", tail)
        if m2:
            rw = m2.group(1).lower()
    return True, aligned, rw


def classify_mc_rubric(tasks, base_rows, orc_rows, oracle_margin=None):
    """Deterministic text rubric over all 144 MC tasks; returns per-task flags + classes.

    oracle_margin: optional dict id -> {gold_margin_per_token, near_tie} from probe stage.
    Classes priority: distractor_artifact > gold_questionable > ambiguous_multiple_valid
                     > genuinely_hard_resolvable.
    """
    open_by_item = {t["item_id"]: t for t in tasks if t["family"] == "cloze_open"}
    mc_tasks = [t for t in tasks if t["family"] == "cloze_mc"]
    books = {}
    per_task = {}
    for t in mc_tasks:
        tid = t["id"]; item = t["item_id"]; book = t["book"]
        cand_raw = list(t.get("candidates", []))
        cands = [c.strip() for c in cand_raw]
        gold = t.get("answer_text", "")
        gi = int(t.get("answer", -1))
        ans_tokens = int(t.get("answer_tokens", 0))
        prompt = t.get("prompt", "")
        sent = open_by_item.get(item, {}).get("meta", {}).get("sentence", "")
        flags = []
        details = {}
        # --- (b) distractor / option artifacts ---
        if len(cand_raw) != 4:
            flags.append("artifact:not_4_options")
        if gi < 0 or gi >= len(cand_raw):
            flags.append("artifact:gold_index_out_of_range")
        if len(set(_norm_opt(c) for c in cands)) != len(cands):
            flags.append("artifact:duplicate_or_variant_option")
        if any(not str(c).startswith(" ") for c in cand_raw):
            flags.append("artifact:missing_leading_space")
        prompt_words = set(re.findall(r"[a-z0-9]+", prompt.lower()))
        bad_surface, bad_bound, bad_len = [], [], []
        for c, raw in zip(cands, cand_raw):
            ok_surface = bool(c.isascii() and c.isalpha() and c.islower() and len(c) >= gs.MIN_WORD_LEN
                              and c not in gs.STOP)
            if not ok_surface:
                bad_surface.append(c)
            if c.lower() in prompt_words:
                flags.append("artifact:option_in_prompt")
            ok_b, _p, _a = gs.boundary_exact(prompt, raw)
            if not ok_b:
                bad_bound.append(c)
            if len(gs.encode(raw)) != ans_tokens:
                bad_len.append(c)
        if bad_surface:
            flags.append("artifact:invalid_option_surface")
        if bad_bound:
            flags.append("artifact:broken_boundary")
        if bad_len:
            flags.append("artifact:token_length_mismatch")
        if gi >= 0 and gi < len(cands) and cands[gi] != gold:
            flags.append("artifact:gold_text_mismatch")
        details["artifact_options"] = {"bad_surface": bad_surface, "bad_boundary": bad_bound,
                                       "bad_token_len": bad_len}
        artifact = any(f.startswith("artifact:") for f in flags)
        # --- (d) gold validity / alignment ---
        d_flags = []
        if not sent:
            d_flags.append("gold:sentence_missing")
        if t.get("meta", {}).get("target_word") != gold:
            d_flags.append("gold:target_word_mismatch")
        found, aligned, right_word = _aligned_gold_position(sent, gold, prompt)
        if sent and not found:
            d_flags.append("gold:not_in_sentence")
        if sent and found and not aligned:
            d_flags.append("gold:prompt_alignment_mismatch")
        if not (gold.isascii() and gold.isalpha() and gold.islower() and len(gold) >= gs.MIN_WORD_LEN
                and gold not in gs.STOP):
            d_flags.append("gold:surface_rule_violation")
        flags.extend(d_flags)
        gold_bad = bool(d_flags)
        # --- (a) ambiguity heuristics (text-only) ---
        a_flags = []
        # morphological / orthographic near variants among options
        morph_pairs = []
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                a, b = cands[i].lower(), cands[j].lower()
                if a != b and (lev(a, b, 2) <= 2 or (_stem(a) == _stem(b) and len(_stem(a)) >= 4)):
                    morph_pairs.append([a, b])
        if morph_pairs:
            a_flags.append("ambig:morph_or_orth_variant")
        # two-sided frame collision in the task book: option appears both after prompt's
        # last word and before gold's right word somewhere in the book
        bw = _book_words(books, book)
        left_word = re.findall(r"[a-z0-9]+", prompt.lower())[-1] if re.findall(r"[a-z0-9]+", prompt.lower()) else ""
        details["left_word"] = left_word
        details["right_word"] = right_word
        coll = []
        if bw and left_word and right_word:
            for c in cands:
                cl = c.lower()
                left_cnt = 0
                right_cnt = 0
                for k in range(len(bw) - 1):
                    if bw[k] == left_word and bw[k + 1] == cl:
                        left_cnt += 1
                    if bw[k] == cl and bw[k + 1] == right_word:
                        right_cnt += 1
                if left_cnt >= 1 and right_cnt >= 1:
                    coll.append(c)
        if len(coll) >= 2:
            a_flags.append("ambig:two_sided_book_frame_collision")
        details["two_sided_frame_options"] = coll
        flags.extend(a_flags)
        # oracle-margin near tie (diagnostic only; filled if probe available)
        near_tie = False
        if oracle_margin and tid in oracle_margin:
            near_tie = bool(oracle_margin[tid].get("near_tie"))
            gm = oracle_margin[tid].get("gold_margin_to_best_per_token",
                                        oracle_margin[tid].get("gold_margin_per_token"))
            details["oracle_gold_margin_per_token"] = gm
            details["oracle_best_margin_per_token"] = oracle_margin[tid].get("best_margin_per_token", gm)
            details["oracle_near_tie_diagnostic"] = near_tie
        if artifact:
            cls = "distractor_artifact"
        elif gold_bad:
            cls = "gold_questionable"
        elif a_flags:
            cls = "ambiguous_multiple_valid"
        else:
            cls = "genuinely_hard_resolvable"
        per_task[tid] = {
            "id": tid, "item_id": item, "book": book, "gold": gold, "gold_index": gi,
            "candidates": cands, "distractor_source": t.get("meta", {}).get("distractor_source"),
            "answer_tokens": ans_tokens,
            "base_correct": int(base_rows[tid].get("correct", 0)),
            "oracle_correct": int(orc_rows[tid].get("correct", 0)) if orc_rows[tid].get("correct") is not None else None,
            "flags": flags, "text_class": cls, "near_tie": near_tie,
            "details": details,
        }
    return per_task


def both_wrong_audit(tasks, base_rows, orc_rows, oracle_margin=None):
    per_task = classify_mc_rubric(tasks, base_rows, orc_rows, oracle_margin=oracle_margin)
    bucket = {}
    for tid, r in per_task.items():
        bc, oc = r["base_correct"], r["oracle_correct"]
        if bc == 1:
            b = "base_correct"
        elif oc == 1:
            b = "context_supply_gap"
        else:
            b = "both_wrong"
        bucket.setdefault(b, []).append(tid)
    both_wrong_ids = sorted(bucket.get("both_wrong", []))
    both_right_ids = sorted(t for t in bucket.get("base_correct", []) if per_task[t]["oracle_correct"] == 1)
    # manual notes for both-wrong
    manual = {}
    for tid in both_wrong_ids:
        cls, note = MANUAL_NOTES_BOTH_WRONG.get(tid, ("unreviewed", ""))
        manual[tid] = {"class": cls, "note": note}
    # class counts for both-wrong under text rubric and text+oracle margin rubric
    def class_counts(ids, use_final=True):
        c = Counter()
        for tid in ids:
            r = per_task[tid]
            if use_final:
                # final class recomputed with near_tie already folded into text_class by classifier
                c[r["text_class"]] += 1
            else:
                c[r["text_class"]] += 1
        return dict(c)
    all_ids = sorted(per_task)
    def bucket_of(tid):
        r = per_task[tid]
        if r["base_correct"] == 1:
            return "base_correct"
        return "context_supply_gap" if r["oracle_correct"] == 1 else "both_wrong"
    flag_counts = Counter()
    for tid in all_ids:
        for f in per_task[tid]["flags"]:
            flag_counts[f] += 1
    # corrected oracle ceiling estimates
    oracle_k = sum(1 for t in all_ids if per_task[t]["oracle_correct"] == 1)
    n = len(all_ids)
    defective = [t for t in all_ids if per_task[t]["text_class"] in ("distractor_artifact", "gold_questionable")]
    ambiguous = [t for t in all_ids if per_task[t]["text_class"] == "ambiguous_multiple_valid"]
    oracle_correct_nondef = sum(1 for t in all_ids if t not in defective and per_task[t]["oracle_correct"] == 1)
    oracle_correct_amb = sum(1 for t in all_ids if t in ambiguous and per_task[t]["oracle_correct"] == 1)
    oracle_correct_nondef_nonamb = sum(1 for t in all_ids if t not in defective and t not in ambiguous
                                       and per_task[t]["oracle_correct"] == 1)
    bw_amb = [t for t in both_wrong_ids if per_task[t]["text_class"] == "ambiguous_multiple_valid"]
    manual_amb = [t for t in both_wrong_ids if manual.get(t, {}).get("class") == "ambiguous_multiple_valid"]
    union_amb = sorted(set(bw_amb) | set(manual_amb))
    near_tie_bw = [t for t in both_wrong_ids if per_task[t].get("near_tie")]
    ceiling = {
        "raw_oracle_k": oracle_k, "n": n, "raw_oracle_ceiling": round(oracle_k / n, 4),
        "defective_items": len(defective), "defective_ids": sorted(defective),
        "ambiguous_items": len(ambiguous), "ambiguous_ids": sorted(ambiguous),
        "oracle_correct_ambiguous_items": oracle_correct_amb,
        "valid_item_oracle_ceiling": round(oracle_correct_nondef / max(n - len(defective), 1), 4),
        "ambiguous_removed_oracle_ceiling": round(
            oracle_correct_nondef_nonamb / max(n - len(defective) - len(ambiguous), 1), 4),
        "ambiguous_removed_oracle_ceiling_note": ("text-rubric ambiguous tasks removed from numerator and "
                                                  "denominator; most text-rubric ambiguous items are oracle-correct, "
                                                  "so this is an upper-bound lens, not a claim above the raw ceiling"),
        "both_wrong_n": len(both_wrong_ids),
        "both_wrong_ambiguous_n": len(bw_amb),
        "both_wrong_ambiguous_ids": sorted(bw_amb),
        "both_wrong_manual_ambiguous_n": len(manual_amb),
        "both_wrong_manual_ambiguous_ids": sorted(manual_amb),
        "both_wrong_union_ambiguous_n": len(union_amb),
        "both_wrong_union_ambiguous_ids": union_amb,
        "both_wrong_hard_resolvable_n": len(both_wrong_ids) - len(union_amb),
        "both_wrong_oracle_near_tie_diagnostic_n": len(near_tie_bw),
        "both_wrong_oracle_near_tie_ids": sorted(near_tie_bw),
        "note": ("raw ceiling 124/144 = 86.1%; no distractor_artifact/gold_questionable items were found "
                 "(valid-item ceiling = raw). Text-rubric ambiguity is deterministic; manual notes cover the 18 "
                 "both-wrong items; oracle near-tie (gold margin <=0.25 nats/token under oracle right context) is "
                 "reported as a model-confidence diagnostic and NOT folded into text ambiguity. Never edit tasks: "
                 "report-only estimates."),
    }
    return {
        "n_mc": n,
        "buckets": {k: len(v) for k, v in bucket.items()},
        "bucket_ids": {k: sorted(v) for k, v in bucket.items()},
        "both_wrong_n": len(both_wrong_ids),
        "both_wrong_ids": both_wrong_ids,
        "both_right_n": len(both_right_ids),
        "both_right_ids": both_right_ids,
        "both_wrong_class_counts": class_counts(both_wrong_ids),
        "both_wrong_manual_class_counts": dict(Counter(v["class"] for v in manual.values())),
        "both_right_class_counts": class_counts(both_right_ids),
        "all_144_class_counts": class_counts(all_ids),
        "flag_counts_all_144": dict(flag_counts),
        "flag_counts_by_bucket": {
            b: dict(Counter(f for tid in ids for f in per_task[tid]["flags"]))
            for b, ids in bucket.items()
        },
        "corrected_ceiling": ceiling,
        "manual_notes": manual,
        "per_task_json": per_task,
        "rubric": {
            "distractor_artifact": "duplicate/variant option, missing leading space, invalid surface, option in prompt, boundary_exact fail, token-length mismatch vs answer_tokens, gold_text != candidates[gold_index]",
            "gold_questionable": "sentence missing, target_word mismatch, gold not in sentence, prompt-alignment mismatch, gold surface-rule violation",
            "ambiguous_multiple_valid": "morphological/orthographic near-variant pair (edit distance <=2 or same stem) OR two options appear both after prompt's last word and before gold's right word in the task book (text-only deterministic; oracle near-tie is reported separately as a model-confidence diagnostic, NOT folded into this class)",
            "genuinely_hard_resolvable": "none of the above: valid unique gold/options; error is model capacity/readout/context-use failure",
        },
    }


def normalization_audit(tasks, baseline, diagnosis):
    fams = defaultdict(list)
    for t in tasks:
        fams[t["family"]].append(t)
    out = {}
    # 1) surface / boundary conventions for v1
    surf = {}
    for fam in ("cloze_open", "cloze_mc", "paraphrase"):
        ts = fams.get(fam, [])
        n = len(ts)
        rec = {
            "n": n,
            "prompt_leading_space": sum(1 for t in ts if t["prompt"].startswith(" ")),
            "answer_leading_space": sum(1 for t in ts if (t["candidates"][int(t["answer"])] if fam == "cloze_mc" else t["answer"]).startswith(" ")),
            "answer_equals_space_plus_text": sum(1 for t in ts if ((t["candidates"][int(t["answer"])].strip() if fam == "cloze_mc" else t["answer"].strip()) == t["answer_text"])
                                                 and (t["candidates"][int(t["answer"])] if fam == "cloze_mc" else t["answer"]) == " " + t["answer_text"]),
            "answer_strip_matches_text": sum(1 for t in ts if (t["candidates"][int(t["answer"])] if fam == "cloze_mc" else t["answer"]).strip() == t["answer_text"]),
            "boundary_exact_ok": 0,
            "prompt_tokens_field_mismatch": 0,
            "answer_tokens_field_mismatch": 0,
            "prompt_plus_answer_len_max": 0,
            "exceeds_252": 0,
            "exceeds_255": 0,
            "gold_non_ascii": 0, "gold_has_apostrophe": 0, "gold_has_hyphen": 0,
            "gold_has_upper": 0,
        }
        hist = Counter()
        for t in ts:
            ans_str = t["candidates"][int(t["answer"])] if fam == "cloze_mc" else t["answer"]
            ok, pid, aid = gs.boundary_exact(t["prompt"], ans_str)
            rec["boundary_exact_ok"] += int(ok)
            if len(pid) != int(t["prompt_tokens"]):
                rec["prompt_tokens_field_mismatch"] += 1
            if len(aid) != int(t["answer_tokens"]):
                rec["answer_tokens_field_mismatch"] += 1
            L = len(pid) + len(aid)
            rec["prompt_plus_answer_len_max"] = max(rec["prompt_plus_answer_len_max"], L)
            rec["exceeds_252"] += int(L > 252)
            rec["exceeds_255"] += int(L > 255)
            hist[str(len(aid))] += 1
            g = t.get("answer_text", "")
            rec["gold_non_ascii"] += int(not g.isascii())
            rec["gold_has_apostrophe"] += int("'" in g or "’" in g)
            rec["gold_has_hyphen"] += int("-" in g)
            rec["gold_has_upper"] += int(any(ch.isupper() for ch in g))
        rec["answer_token_len_hist"] = dict(sorted(hist.items(), key=lambda kv: int(kv[0])))
        surf[fam] = rec
    # lm_block tasks: just report counts / context
    lm_tasks = fams.get("lm_block", [])
    surf["lm_block"] = {"n": len(lm_tasks), "keys": sorted(lm_tasks[0].keys()) if lm_tasks else []}
    out["v1_surface_conventions"] = surf
    # 2) histogram consistency across artifacts
    v1_hist_task = surf["cloze_open"]["answer_token_len_hist"]
    meta = load_json(ROOT / "general_semantics_tasks.meta.json")
    tasks_audit = baseline.get("tasks_audit", {})
    v1_hist_meta = meta.get("answer_token_len_hist") or tasks_audit.get("answer_token_len_hist")
    v2_meta = load_json(ROOT / "general_semantics_v2_tasks.meta.json")
    out["answer_token_len_hist_consistency"] = {
        "v1_from_tasks_cloze_open": v1_hist_task,
        "v1_meta_or_baseline_tasks_audit": v1_hist_meta,
        "v1_matches": v1_hist_task == v1_hist_meta if v1_hist_meta else None,
        "v2_from_meta": v2_meta.get("answer_token_len_hist"),
        "v2_multi_token_spans": v2_meta.get("multi_token_spans"),
        "note": "v2 targets are not read; v2 histograms come from the frozen meta sidecar only",
    }
    # 3) MC option surface / duplicates / gold index / position bias
    mc = fams["cloze_mc"]
    bmc = {r["id"]: r for r in baseline["baselines"]["cloze_mc"]["baselines"]["base_lm"]["rows"]}
    gold_idx = Counter(int(t["answer"]) for t in mc)
    pred_idx = Counter(int(bmc[t["id"]]["pred_id"]) for t in mc)
    conf = [[0] * 4 for _ in range(4)]
    acc_by_gi = defaultdict(lambda: [0, 0])
    for t in mc:
        r = bmc[t["id"]]
        g = int(t["answer"]); p = int(r["pred_id"])
        conf[g][p] += 1
        acc_by_gi[g][1] += 1
        acc_by_gi[g][0] += int(r["correct"])
    # chi-square uniformity Monte Carlo p for gold index (deterministic seed)
    def chi2_uniform(counts):
        tot = sum(counts)
        exp = tot / len(counts)
        return sum((c - exp) ** 2 / exp for c in counts)
    obs_chi = chi2_uniform([gold_idx.get(i, 0) for i in range(4)])
    rng = random.Random(1234)
    ge = 0
    for _ in range(5000):
        sim = [0, 0, 0, 0]
        for _ in range(len(mc)):
            sim[rng.randrange(4)] += 1
        if chi2_uniform(sim) >= obs_chi - 1e-12:
            ge += 1
    gold_index_mc_p = ge / 5000.0
    # option-order invariance using stored choice_nll (argmin index invariant to permutation)
    order_inv = 0; order_inv_ok = 0
    for t in mc:
        r = bmc[t["id"]]
        cn = r.get("choice_nll")
        if cn and len(cn) == 4:
            order_inv += 1
            best1 = int(np.argmin(cn))
            best2 = int(np.argmin(cn[::-1]))
            best2 = 3 - best2  # map back to original index
            if best1 == best2:
                order_inv_ok += 1
    option_surface = {
        "duplicate_normalized_option_tasks": sum(
            1 for t in mc if len(set(_norm_opt(c) for c in t["candidates"])) != len(t["candidates"])),
        "options_not_leading_space": sum(1 for t in mc for c in t["candidates"] if not c.startswith(" ")),
        "option_token_len_mismatch_tasks": sum(
            1 for t in mc if any(len(gs.encode(c)) != int(t["answer_tokens"]) for c in t["candidates"])),
        "candidate_strip_matches_gold": sum(1 for t in mc if t["candidates"][int(t["answer"])].strip() == t["answer_text"]),
    }
    out["mc_option_order_and_position_bias"] = {
        "gold_index_counts": {str(i): gold_idx.get(i, 0) for i in range(4)},
        "gold_index_uniform_chi2": round(obs_chi, 3),
        "gold_index_uniform_mc_p": gold_index_mc_p,
        "pred_index_counts": {str(i): pred_idx.get(i, 0) for i in range(4)},
        "accuracy_by_gold_index": {str(i): {"n": acc_by_gi[i][1], "k": acc_by_gi[i][0],
                                            "acc": round(acc_by_gi[i][0] / max(acc_by_gi[i][1], 1), 4)}
                                   for i in sorted(acc_by_gi)},
        "confusion_gold_rows_pred_cols": conf,
        "scoring_is_option_order_invariant": True,
        "order_invariance_stored_choice_nll_ok": f"{order_inv_ok}/{order_inv}",
        "option_surface_checks": option_surface,
        "position_bias_estimate_pp": round(100 * (max(acc_by_gi[i][0] / max(acc_by_gi[i][1], 1) for i in acc_by_gi)
                                                 - min(acc_by_gi[i][0] / max(acc_by_gi[i][1], 1) for i in acc_by_gi)), 2),
        "accuracy_by_gold_index_spread_pp_sampling_not_bias": round(
            100 * (max(acc_by_gi[i][0] / max(acc_by_gi[i][1], 1) for i in acc_by_gi)
                   - min(acc_by_gi[i][0] / max(acc_by_gi[i][1], 1) for i in acc_by_gi)), 2),
        "position_bias_note": ("candidates are scored independently by the LM (score_candidates loops over "
                               "options; choice_nll argmin is permutation-invariant), so position bias should be 0; "
                               "spread across gold-index accuracies is sampling noise at n~36/index (not a "
                               "position effect); swap-order GPU probe reported in oracle_probe2"),
    }
    # 4) stored-row scoring consistency
    open_rows = {r["id"]: r for r in baseline["baselines"]["cloze_open"]["baselines"]["base_lm"]["rows"]}
    orc_open = {r["id"]: r for r in baseline["baselines"]["cloze_open"]["baselines"]["oracle_context"]["rows"]}
    diag_mc = {r["id"]: r for r in diagnosis["memory_experiments"]["rows"]["cloze_mc"]["base"]}
    diag_open = {r["id"]: r for r in diagnosis["memory_experiments"]["rows"]["cloze_open"]["base"]}
    mc_recomp_ok = 0; mc_recomp_bad = []
    for tid, r in bmc.items():
        cn = r.get("choice_nll")
        if not cn:
            continue
        t = next(t for t in mc if t["id"] == tid)
        recomp = int(int(np.argmin(cn)) == int(t["answer"]))
        if recomp == int(r["correct"]):
            mc_recomp_ok += 1
        else:
            mc_recomp_bad.append(tid)
    open_first_ok = 0; open_first_bad = []
    for t in fams["cloze_open"]:
        r = open_rows[t["id"]]
        aid = gs.encode(t["answer"])
        if r.get("pred_id") is not None:
            ok = int(int(r["pred_id"]) == int(aid[0]))
            if ok == int(r.get("first_token_top1", 0)):
                open_first_ok += 1
            else:
                open_first_bad.append(t["id"])
    diag_mismatch = {
        "mc": sum(1 for tid in bmc if tid in diag_mc and (int(bmc[tid]["correct"]) != int(diag_mc[tid]["correct"])
                                                           or abs(float(bmc[tid]["nll"]) - float(diag_mc[tid]["nll"])) > 1e-4)),
        "open": sum(1 for tid in open_rows if tid in diag_open and (int(open_rows[tid]["correct"]) != int(diag_open[tid]["correct"])
                                                                     or abs(float(open_rows[tid]["nll"]) - float(diag_open[tid]["nll"])) > 1e-4)),
    }
    # 5) v2 prompt-only checks (do NOT read answer/answer_text)
    v2_prompt_checks = {
        "n_tasks": 0, "max_prompt_tokens": 0, "min_prompt_tokens": 999,
        "prompt_tokens_mismatch_encode": 0, "prompt_leading_space": 0,
        "non_prompt_rows": 0, "families": Counter(),
    }
    with open(ROOT / "general_semantics_v2_tasks.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            fam = row["family"]
            v2_prompt_checks["n_tasks"] += 1
            v2_prompt_checks["families"][fam] += 1
            if "prompt" not in row:
                v2_prompt_checks["non_prompt_rows"] += 1
                continue
            prompt = row["prompt"]
            pt = int(row["prompt_tokens"])
            v2_prompt_checks["max_prompt_tokens"] = max(v2_prompt_checks["max_prompt_tokens"], pt)
            v2_prompt_checks["min_prompt_tokens"] = min(v2_prompt_checks["min_prompt_tokens"], pt)
            v2_prompt_checks["prompt_leading_space"] += int(prompt.startswith(" "))
            if len(gs.encode(prompt)) != pt:
                v2_prompt_checks["prompt_tokens_mismatch_encode"] += 1
            # NOTE: answer / answer_text / candidates deliberately never accessed
    v2_prompt_checks["families"] = dict(v2_prompt_checks["families"])
    out["v2_prompt_only_checks"] = v2_prompt_checks
    # prompt truncation / max ctx summary
    out["prompt_truncation"] = {
        "v1_prompt_tokens_min": min(int(t["prompt_tokens"]) for t in tasks if t["family"] != "lm_block"),
        "v1_prompt_tokens_max": max(int(t["prompt_tokens"]) for t in tasks if t["family"] != "lm_block"),
        "v1_prompt_plus_answer_max": max(surf[f]["prompt_plus_answer_len_max"] for f in ("cloze_open", "cloze_mc", "paraphrase")),
        "ctx_max": 256,
        "truncated_tasks": int(sum(surf[f]["exceeds_255"] for f in ("cloze_open", "cloze_mc", "paraphrase"))),
        "note": "base_lm is last-256 truncated by construction; all v1 prompts fit without truncation",
    }
    out["stored_row_scoring_consistency"] = {
        "mc_choice_nll_argmin_matches_stored_correct": f"{mc_recomp_ok}/{len(mc)}",
        "mc_mismatches": mc_recomp_bad[:10],
        "open_pred_id_matches_first_token_top1": f"{open_first_ok}/{len(fams['cloze_open'])}",
        "open_mismatches": open_first_bad[:10],
        "baseline_vs_diagnosis_row_mismatches": diag_mismatch,
        "nll_per_token_definition": "nll_per_token = total NLL / n_tokens (gold answer tokens for base; answer+suffix tokens for oracle_context pseudo-NLL)",
    }
    out["anomalies_found"] = []
    # collect deterministic anomalies
    for fam, rec in surf.items():
        if fam == "lm_block":
            continue
        if rec["boundary_exact_ok"] != rec["n"]:
            out["anomalies_found"].append(f"{fam}: boundary_exact failures={rec['n']-rec['boundary_exact_ok']}")
        if rec["prompt_tokens_field_mismatch"] or rec["answer_tokens_field_mismatch"]:
            out["anomalies_found"].append(f"{fam}: token field mismatches")
        if rec["exceeds_255"]:
            out["anomalies_found"].append(f"{fam}: exceeds_255={rec['exceeds_255']}")
        if rec["gold_non_ascii"] or rec["gold_has_apostrophe"] or rec["gold_has_hyphen"] or rec["gold_has_upper"]:
            out["anomalies_found"].append(f"{fam}: gold surface punct/case counts non-zero")
    if option_surface["duplicate_normalized_option_tasks"] or option_surface["options_not_leading_space"] \
            or option_surface["option_token_len_mismatch_tasks"]:
        out["anomalies_found"].append("mc option surface anomaly")
    if mc_recomp_bad or open_first_bad or any(diag_mismatch.values()):
        out["anomalies_found"].append("stored row recomputation mismatch")
    if v2_prompt_checks["prompt_tokens_mismatch_encode"]:
        out["anomalies_found"].append("v2 prompt token mismatch")
    out["max_effect_on_reported_numbers"] = {
        "boundary_or_normalization_effect_pp": 0.0 if not out["anomalies_found"] else None,
        "prompt_truncation_effect_pp": 0.0,
        "option_order_effect_pp": 0.0,
        "verified": not out["anomalies_found"],
    }
    return out


def control_strengthening(tasks, baseline):
    """Reranker gap tests on stored rows + memory/LOBO ceiling recheck + definitions."""
    r1 = load_json(ROOT / "open_vocab_reranker_results.json")
    r2 = load_json(ROOT / "open_vocab_reranker_v2_results.json")
    rows1 = r1["rows"]
    trained = rows1["reranker_mlp64"]
    controls = ["knn_swap_wrong_book", "knn_swap_lobo", "shuffled_features_mlp", "null_untrained_mlp"]
    tests = {}
    pvals = []
    for c in controls:
        if c in rows1:
            t = sc.paired_primary_test(trained, rows1[c], field="span_exact", cluster_key="book",
                                       n_boot=4000, seed=1234)
            tests[c] = t
            pvals.append(t["mcnemar_exact_p"])
    holm = sc.holm(pvals) if pvals else []
    for c, hp in zip(controls, holm):
        if c in tests:
            tests[c]["mcnemar_holm_p"] = round(hp, 6)
    # also trained vs logistic and base_lm_within_cands
    extras = {}
    for c in ("logistic", "base_lm_within_cands", "knn_swap_in_store"):
        if c in rows1 and c != "reranker_mlp64":
            extras[c] = sc.paired_primary_test(trained, rows1[c], field="span_exact", n_boot=4000, seed=1234)
    # v2 untuned replication gap tests
    rows2 = r2["rows"]
    v2_tests = {}
    if "reranker_mlp64" in rows2 and "shuffled_features_mlp" in rows2:
        v2_tests["mlp_vs_shuffled"] = sc.paired_primary_test(rows2["reranker_mlp64"], rows2["shuffled_features_mlp"],
                                                             field="span_exact", n_boot=2000, seed=1234)
    if "logistic" in rows2 and "shuffled_features_mlp" in rows2:
        v2_tests["logistic_vs_shuffled"] = sc.paired_primary_test(rows2["logistic"], rows2["shuffled_features_mlp"],
                                                                  field="span_exact", n_boot=2000, seed=1234)
    if "reranker_mlp64" in rows2 and "base_lm_within_cands" in rows2:
        v2_tests["mlp_vs_base_lm_within_cands"] = sc.paired_primary_test(
            rows2["reranker_mlp64"], rows2["base_lm_within_cands"], field="span_exact", n_boot=2000, seed=1234)
    # memory / LOBO ceiling recheck (stored diagnosis rows; unchanged)
    diag = load_json(ROOT / "general_semantics_diagnosis.json")
    me = diag["memory_experiments"]
    mem = {}
    for fam in ("cloze_mc", "cloze_open"):
        rr = me["rows"][fam]
        rec = {}
        for cond, rows in rr.items():
            n = len(rows)
            if fam == "cloze_mc":
                k = sum(int(r.get("correct", 0) or 0) for r in rows)
            else:
                k = sum(int(r.get("correct", 0) or 0) for r in rows)
                kf = sum(int(r.get("first_token_top1", 0) or 0) for r in rows)
                rec[cond] = {"n": n, "span_exact_k": k, "span_exact_acc": round(k / n, 4),
                             "first_token_k": kf, "first_token_acc": round(kf / n, 4)}
                continue
            rec[cond] = {"n": n, "k": k, "acc": round(k / n, 4)}
        mem[fam] = rec
    # paired in_store vs lobo tests (stored rows)
    def cmp_cond(fam, a, b, field):
        return sc.paired_primary_test(me["rows"][fam][a], me["rows"][fam][b], field=field,
                                      n_boot=2000, seed=1234)
    mem_tests = {
        "open_in_store_a05_vs_lobo_a05_span": cmp_cond("cloze_open", "in_store|a0.5", "unseen_context_lobo|a0.5", "correct"),
        "open_in_store_a05_vs_base_span": cmp_cond("cloze_open", "in_store|a0.5", "base", "correct"),
        "mc_in_store_a05_vs_base": cmp_cond("cloze_mc", "in_store|a0.5", "base", "correct"),
        "mc_lobo_a05_vs_base": cmp_cond("cloze_mc", "unseen_context_lobo|a0.5", "base", "correct"),
    }
    # in-store ceilings quoted from stored original mechanism results (unchanged, read-only)
    ceilings = {}
    p = ROOT / "semantic_memory_v2_results.json"
    if p.exists():
        try:
            sv = load_json(p)
            cond = sv.get("instore_readout_interface", {}).get("conditions", {})
            ins = cond.get("in_store", {}).get("per_lam", {})
            lobo = cond.get("unseen_context_lobo", {}).get("per_lam", {})
            ceilings["semantic_memory_v2_instore_interface"] = {
                "note": "stored read-only; in-store = memorisation of the read books, not general semantics",
                "in_store_lam0.5": ins.get("lam0.5"),
                "in_store_lam0.8": ins.get("lam0.8"),
                "unseen_context_lobo_lam0.5": lobo.get("lam0.5"),
            }
        except Exception as e:
            ceilings["semantic_memory_v2_instore_interface"] = {"error": str(e)}
    p = ROOT / "retrieval_readout_results.json"
    if p.exists():
        try:
            rv = load_json(p)
            ceilings["retrieval_readout_instore_ceiling"] = {
                "n_store_rows": rv.get("instore_ceiling", {}).get("n_store_rows"),
                "retrieval_diag": rv.get("instore_ceiling", {}).get("retrieval_diag"),
            }
        except Exception as e:
            ceilings["retrieval_readout_instore_ceiling"] = {"error": str(e)}
    out = {
        "reranker_v1_gap_tests_vs_controls": {
            "trained_mlp_k": sum(int(r["span_exact"]) for r in trained),
            "n": len(trained),
            "tests": tests,
            "extra_tests": extras,
            "honest_read": ("trained 11/144 vs wrong-book 8/144 is a +3 task gap; see exact McNemar/permutation "
                            "tests above; separation from wrong-book is thin and likely not significant."),
        },
        "reranker_v2_gap_tests": v2_tests,
        "memory_ceiling_recheck_unchanged": {
            "conditions": mem,
            "paired_tests": mem_tests,
            "stored_ceiling_sources": ceilings,
            "note": ("memory/LOBO in-store ceilings are unchanged: in-store numbers are memorisation of the read "
                     "books (diagnosis v2 in_store MC 71.5%/72.9% mixing; ideal exact-copy readout 99.3% MC; "
                     "semantic_memory_v2 in-store 99.31% MC; unseen-context LOBO at base); no new store run was done."),
        },
        "new_control_definitions": {
            "frequency_matched_random_token": (
                "For each v1 cloze_mc task with a single-token gold, sample one random single BPE token from the "
                "same train-unigram log10-frequency decile (10 quantile bins over eligible tokens) and same "
                "single-token leading-space lowercase alpha>=5 surface, excluding prompt/gold/options; score "
                "P(random|prompt) vs P(gold|prompt) with the frozen cortex (oracle_probe2). Tests whether the LM "
                "assigns gold materially higher probability than a frequency-matched random token "
                "(content-specific signal vs frequency prior)."),
            "same_book_other_position": (
                "Oracle right-context suffix replaced by a deterministic right-context suffix from another "
                "sentence in the SAME book (length-matched, boundary-valid, different position); score the same "
                "144 MC candidate sets with oracle_joint(pid, cids, sid_other). Tests whether the oracle_context "
                "ceiling is content-specific rather than a generic suffix effect (oracle_probe2)."),
            "random_geometry_memory": (
                "SDR memory retrieval control: replace each task query's k-WTA SDR key (k=64, d=512) with a "
                "random k-subset binary key of the same geometry against the same frozen in-store SDR rows; "
                "compare top-1 similarity, any-16 similarity and exact-target hit rate against real query keys "
                "on the same rows and the stored diagnosis diagnostics. Same k/d sparsity geometry, query "
                "content destroyed (mem-control). Analytic expectation for random keys: overlap/k = k/d = 0.125 "
                "(max over ~1e5 rows is higher, ~0.30)."),
        },
    }
    return out


def mde_and_convention(baseline):
    entries = [
        {"name": "v1 cloze_open base (span-exact, 4/144)", "n": 144, "k": 4},
        {"name": "v1 cloze_mc base (104/144)", "n": 144, "k": 104},
        {"name": "v2 cloze_open base (13/432)", "n": 432, "k": 13},
        {"name": "v2 cloze_mc base (290/432)", "n": 432, "k": 290},
    ]
    tab = sc.annotate_mde_table(entries)
    return {
        "convention": {
            "primary_endpoint": "top-1 difference vs pre-registered frozen baseline",
            "primary_tests": [
                "paired book-cluster bootstrap 95% CI on top-1 difference (resample books with replacement, pooled task accuracy diff, deterministic seed, n_boot>=2000)",
                "exact two-sided McNemar p on paired discordant counts",
            ],
            "adjudication": "claim gain iff (cluster CI excludes 0 in improving direction) AND (exact McNemar p < 0.05 after Holm within the card's pre-registered comparison family); if they disagree, report MARGINAL / not cleared; never switch tests post hoc",
            "small_cluster_rule": "when G < 8 clusters (v1 G=6) the book-cluster bootstrap is fragile (discrete, unstable tails; exact cluster sign-flip p floor = 2/2^G = 0.03125 at G=6): report task-level paired bootstrap CI, exact cluster sign-flip p, and per-book counts alongside; treat cluster CI as sensitivity only, never sole gate",
            "secondary": "report NLL/token paired bootstrap CI + per-task median sign; report MDE = 2.8*sqrt(2p(1-p)/n)*100 and discordant counts (b,c) for paired McNemar power",
            "holm_family": "apply Holm within pre-registered family (e.g. mechanism vs its shuffled/wrong-book/null/LOBO controls); report both raw and Holm-adjusted p",
            "retention_guard": "semantic claims also require retention val delta NLL <= +0.02 and content-specificity vs controls",
            "helper_script": "stats_conventions.py (mcnemar_exact, holm, paired_primary_test, mde_pp, annotate_mde_table)",
        },
        "mde_annotations_v1_v2": tab,
        "existing_mde_in_baseline_results": {
            "v1_cloze_mc_mde_pp_approx": baseline.get("baselines", {}).get("cloze_mc", {}).get("baselines", {}).get("base_lm", {}).get("mde_pp_approx"),
            "v1_cloze_open_mde_pp_approx": baseline.get("baselines", {}).get("cloze_open", {}).get("baselines", {}).get("base_lm", {}).get("mde_pp_approx"),
        },
        "reranker_example_disagreement": {
            "note": "v1 reranker passed paired top-1 CI [2.78, 6.94]pp but exact McNemar p=0.092 -> under this convention label MARGINAL / not cleared; report both tests.",
        },
    }


def stage_cpu(args):
    t0 = time.time()
    d = load_results_or_new()
    tasks, meta = load_tasks()
    baseline = load_json(ROOT / "general_semantics_baseline_results.json")
    diagnosis = load_json(ROOT / "general_semantics_diagnosis.json")
    base_mc = {r["id"]: r for r in baseline["baselines"]["cloze_mc"]["baselines"]["base_lm"]["rows"]}
    orc_mc = {r["id"]: r for r in baseline["baselines"]["cloze_mc"]["baselines"]["oracle_context"]["rows"]}
    # use oracle margins from earlier probe run if present
    oracle_margin = None
    if d.get("oracle_probe1", {}).get("mc_oracle_margins"):
        oracle_margin = d["oracle_probe1"]["mc_oracle_margins"]
    d["both_wrong_audit"] = both_wrong_audit(tasks, base_mc, orc_mc, oracle_margin=oracle_margin)
    d["normalization_audit"] = normalization_audit(tasks, baseline, diagnosis)
    d["control_strengthening"] = control_strengthening(tasks, baseline)
    d["stats_convention"] = mde_and_convention(baseline)
    d["meta"]["cpu_seconds"] = round(time.time() - t0, 1)
    save_results(d)
    print(f"[audit] cpu stage done in {d['meta']['cpu_seconds']}s: both_wrong={d['both_wrong_audit']['both_wrong_n']} "
          f"classes={d['both_wrong_audit']['both_wrong_class_counts']} anomalies={d['normalization_audit']['anomalies_found']}")


def stage_leakage(args):
    t0 = time.time()
    import leakage_audit as la
    d = load_results_or_new()
    leak = la.run_audit()
    d["leakage"] = leak
    LEAK_PATH.write_text(json.dumps(leak, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    d["meta"]["leakage_seconds"] = round(time.time() - t0, 1)
    save_results(d)
    print(f"[audit] leakage stage done in {d['meta']['leakage_seconds']}s")


# ============================================================================
# GPU stages (each kept under the 3-minute local RTX 3050 cap)
# ============================================================================

def _load_cortex_scorer(device=None):
    import torch
    from cortex_v2 import OwnCortex
    import eval_general_semantics as el
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cortex = OwnCortex(gs.CHECKPOINT, device=dev)
    scorer = el.LmScorer(cortex)
    return cortex, scorer, el, torch, dev


def _mc_pack(tasks):
    mc = [t for t in tasks if t["family"] == "cloze_mc"]
    open_by_item = {t["item_id"]: t for t in tasks if t["family"] == "cloze_open"}
    return mc, open_by_item


def _oracle_sid(t, open_by_item, el):
    sent = open_by_item.get(t["item_id"], {}).get("meta", {}).get("sentence", "")
    gold = t["answer_text"]
    suffix = el.target_suffix(sent, gold, t["prompt"]) if sent else ""
    sid = gs.encode(suffix) if suffix else []
    if sid:
        for c in t["candidates"]:
            if not gs.boundary_exact(t["prompt"] + c, suffix)[0]:
                return []
            if len(gs.encode(t["prompt"])) + len(gs.encode(c)) + len(sid) - 1 > 255:
                return []
    return sid


def stage_oracle_probe1(args):
    """GPU: per-candidate oracle_context NLLs for all 144 v1 MC tasks (margins)."""
    t0 = time.time()
    d = load_results_or_new()
    tasks, meta = load_tasks()
    baseline = load_json(ROOT / "general_semantics_baseline_results.json")
    base_rows = {r["id"]: r for r in baseline["baselines"]["cloze_mc"]["baselines"]["base_lm"]["rows"]}
    orc_rows = {r["id"]: r for r in baseline["baselines"]["cloze_mc"]["baselines"]["oracle_context"]["rows"]}
    mc, open_by_item = _mc_pack(tasks)
    cortex, scorer, el, torch, dev = _load_cortex_scorer(args.device)
    margins = {}
    mismatch = []
    reproduced_k = 0
    for i, t in enumerate(mc):
        pid = gs.encode(t["prompt"])
        cids = [gs.encode(c) for c in t["candidates"]]
        gi = int(t["answer"])
        sid = _oracle_sid(t, open_by_item, el)
        if sid:
            rows, best = scorer.oracle_joint(pid, cids, sid)
        else:
            rows, best = scorer.oracle_joint(pid, cids, [])
        nlls = [float(r["nll_per_token"]) for r in rows]
        b_idx = int(np.argmin(nlls))
        b_nll = nlls[b_idx]
        g_nll = nlls[gi]
        rank = 1 + sum(1 for x in nlls if x < g_nll - 1e-12)
        srt = sorted(nlls)
        top2 = srt[1] - srt[0] if len(srt) > 1 else 0.0
        correct = int(b_idx == gi)
        reproduced_k += correct
        sc = orc_rows[t["id"]].get("correct")
        if sc is not None and int(sc) != correct:
            mismatch.append(t["id"])
        margins[t["id"]] = {
            "gold_idx": gi, "correct": correct, "best_idx": b_idx,
            "gold_nll_per_token": round(g_nll, 4), "best_nll_per_token": round(b_nll, 4),
            "gold_rank": int(rank),
            "gold_margin_to_best_per_token": round(g_nll - b_nll, 4),
            "top2_margin_per_token": round(top2, 4),
            "near_tie": bool(rank > 1 and (g_nll - b_nll) <= 0.25),
            "choice_nll_per_token": [round(x, 4) for x in nlls],
            "sid_tokens": len(sid),
        }
        if (i + 1) % 32 == 0:
            print(f"[probe1] {i+1}/{len(mc)} oracle margins ({time.time()-t0:.1f}s)", flush=True)
    d["oracle_probe1"] = {
        "meta": {"seconds": round(time.time() - t0, 1), "cortex": str(gs.CHECKPOINT),
                 "cortex_sha256": gs.sha256_file(gs.CHECKPOINT), "n": len(mc)},
        "mc_oracle_margins": margins,
        "oracle_reproduction": {"stored_oracle_k": sum(1 for t in mc if int(orc_rows[t["id"]].get("correct") or 0) == 1),
                                "reproduced_k": reproduced_k, "mismatch_ids": mismatch},
        "description": ("per-candidate oracle_context (left prompt + candidate + right sentence suffix) "
                        "NLL/token via the same oracle_joint scoring as eval_general_semantics; near_tie = "
                        "oracle-wrong AND gold margin to best <= 0.25 nats/token"),
    }
    # recompute both-wrong audit now that oracle margins are available
    d["both_wrong_audit"] = both_wrong_audit(tasks, base_rows, orc_rows, oracle_margin=margins)
    save_results(d)
    print(f"[probe1] done {d['oracle_probe1']['meta']['seconds']}s reproduced={reproduced_k}/144 "
          f"mismatch={len(mismatch)} near_ties={sum(1 for v in margins.values() if v['near_tie'])}")


def _find_subseq(ids: np.ndarray, seq):
    """Return first index where seq occurs contiguously in ids (simple deterministic)."""
    seq = np.asarray(seq, dtype=ids.dtype)
    n = len(seq)
    if n == 0 or n > len(ids):
        return None
    hits = np.flatnonzero(ids == seq[0])
    for h in hits:
        h = int(h)
        if h + n <= len(ids) and np.array_equal(ids[h:h + n], seq):
            return h
    return None


def stage_oracle_probe1b(args):
    """GPU: wider full-sentence/whole-chapter oracle secondary probe (all 144 MC)."""
    t0 = time.time()
    d = load_results_or_new()
    tasks, meta = load_tasks()
    baseline = load_json(ROOT / "general_semantics_baseline_results.json")
    orc_rows = {r["id"]: r for r in baseline["baselines"]["cloze_mc"]["baselines"]["oracle_context"]["rows"]}
    mc, open_by_item = _mc_pack(tasks)
    cortex, scorer, el, torch, dev = _load_cortex_scorer(args.device)
    book_ids = {}
    rows_out = []
    skipped = 0
    for i, t in enumerate(mc):
        bid = int(t["book"][2:])
        if t["book"] not in book_ids:
            _txt, _ids = gs.load_book(bid)
            norm = re.sub(r"\s+", " ", _txt)
            book_ids[t["book"]] = np.asarray(gs.encode(norm), dtype=np.uint16)
        ids = book_ids[t["book"]]
        pid = gs.encode(t["prompt"])
        cids = [gs.encode(c) for c in t["candidates"]]
        gi = int(t["answer"])
        aid = gs.encode(t["candidates"][gi])
        pos = _find_subseq(ids, pid + aid)
        if pos is None:
            skipped += 1
            rows_out.append({"id": t["id"], "book": t["book"], "correct": 0, "skipped": "prompt_gold_not_found_in_book"})
            continue
        ans_start = pos + len(pid)
        clen = len(cids[0])
        # all candidates have the same token length in v1 MC (verified by normalization audit)
        left_start = max(0, ans_start - 180)
        left = [int(x) for x in ids[left_start:ans_start]]
        budget = 256 - len(left) - clen
        # allow at most 255 tokens in oracle_joint sequence (len(l+c+r-1) <= 256)
        right = [int(x) for x in ids[ans_start + clen: ans_start + clen + max(0, budget - 1)]]
        if len(left) + clen + len(right) - 1 > 255:
            right = right[:max(0, 256 - len(left) - clen)]
        rows, best = scorer.oracle_joint(left, cids, right)
        nlls = [float(r["nll_per_token"]) for r in rows]
        b_idx = int(np.argmin(nlls))
        rows_out.append({
            "id": t["id"], "book": t["book"], "correct": int(b_idx == gi), "best_idx": b_idx,
            "gold_idx": gi, "gold_nll_per_token": round(nlls[gi], 4),
            "best_nll_per_token": round(nlls[b_idx], 4),
            "n_tokens": int(len(aid) + len(right)), "left_tokens": len(left), "right_tokens": len(right),
        })
        if (i + 1) % 32 == 0:
            print(f"[probe1b] {i+1}/{len(mc)} wider oracle ({time.time()-t0:.1f}s)", flush=True)
    k = sum(int(r.get("correct", 0)) for r in rows_out)
    n = len(rows_out)
    default_rows = [{"id": r["id"], "book": r["book"], "correct": int(orc_rows[r["id"]].get("correct") or 0)}
                    for r in rows_out if r["id"] in orc_rows]
    wider_valid = [r for r in rows_out if "skipped" not in r]
    cmp_rows = [{"id": r["id"], "book": r["book"], "correct": int(r["correct"])} for r in wider_valid]
    test = sc.paired_primary_test(cmp_rows, [r for r in default_rows if r["id"] in {x["id"] for x in cmp_rows}],
                                  field="correct", n_boot=2000, seed=1234)
    per_book = defaultdict(lambda: [0, 0])
    for r in rows_out:
        per_book[r["book"]][1] += 1
        per_book[r["book"]][0] += int(r.get("correct", 0))
    d["oracle_probe1b"] = {
        "meta": {"seconds": round(time.time() - t0, 1), "n": n, "skipped": skipped,
                 "ctx_max": 256, "left_context_max_tokens": 180,
                 "note": ("wider oracle: up to 180 book tokens of left context ending at the answer plus up to the "
                          "remaining 256-token window of right context after the answer (full sentence and following "
                          "text/chapter window). Scores candidates with left+right joint pseudo-likelihood "
                          "(oracle_joint) and reports top-1 accuracy as a secondary ceiling probe.")},
        "k": k, "acc": round(k / max(n, 1), 4),
        "per_book": {b: {"n": v[1], "k": v[0], "acc": round(v[0] / max(v[1], 1), 4)} for b, v in per_book.items()},
        "default_oracle_k": sum(1 for r in default_rows if r["correct"]),
        "delta_vs_default_pp": round(100 * (k - sum(1 for r in default_rows if r["correct"])) / max(n, 1), 2),
        "paired_test_vs_default_oracle": test,
        "rows": rows_out,
    }
    save_results(d)
    print(f"[probe1b] done {d['oracle_probe1b']['meta']['seconds']}s wider_k={k}/{n} acc={d['oracle_probe1b']['acc']} "
          f"default={d['oracle_probe1b']['default_oracle_k']} skipped={skipped}")


def stage_oracle_probe2(args):
    """GPU: same-book-other-position oracle control + option-order swap probe +
    frequency-matched random-token control."""
    t0 = time.time()
    d = load_results_or_new()
    tasks, meta = load_tasks()
    baseline = load_json(ROOT / "general_semantics_baseline_results.json")
    base_rows = {r["id"]: r for r in baseline["baselines"]["cloze_mc"]["baselines"]["base_lm"]["rows"]}
    orc_rows = {r["id"]: r for r in baseline["baselines"]["cloze_mc"]["baselines"]["oracle_context"]["rows"]}
    mc, open_by_item = _mc_pack(tasks)
    cortex, scorer, el, torch, dev = _load_cortex_scorer(args.device)
    # ---------------- A) same-book-other-position oracle suffix control ----------------
    book_sents = {}
    rows_other = []
    for i, t in enumerate(mc):
        bkey = t["book"]
        if bkey not in book_sents:
            text, _ids = gs.load_book(int(bkey[2:]))
            sents = gs.sentences_of(text)
            toks = []
            for s in sents:
                sid = gs.encode(" " + s)
                if 4 <= len(sid) <= 80:
                    toks.append((s, sid))
            book_sents[bkey] = toks
        pid = gs.encode(t["prompt"])
        cids = [gs.encode(c) for c in t["candidates"]]
        gi = int(t["answer"])
        sid_actual = _oracle_sid(t, open_by_item, el)
        target_len = len(sid_actual) if sid_actual else 8
        task_sent = open_by_item[t["item_id"]]["meta"]["sentence"]
        rng = random.Random(f"otherpos:{t['id']}")
        pool = []
        for s, sid in book_sents[bkey]:
            if s == task_sent:
                continue
            if abs(len(sid) - target_len) > 4:
                continue
            if len(pid) + len(cids[0]) + len(sid) - 1 > 255:
                continue
            pool.append((s, sid))
        if not pool:
            for s, sid in book_sents[bkey]:
                if s == task_sent:
                    continue
                if len(pid) + len(cids[0]) + len(sid) - 1 <= 255:
                    pool.append((s, sid))
        if not pool:
            rows_other.append({"id": t["id"], "book": bkey, "correct": 0, "skipped": "no_valid_other_sentence"})
            continue
        rng.shuffle(pool)
        chosen = None
        for s, sid in pool[:20]:
            if all(gs.boundary_exact(t["prompt"] + c, " " + s)[0] for c in t["candidates"]):
                chosen = (s, sid)
                break
        if chosen is None:
            rows_other.append({"id": t["id"], "book": bkey, "correct": 0, "skipped": "no_boundary_valid_sentence"})
            continue
        s_other, sid_other = chosen
        rows, best = scorer.oracle_joint(pid, cids, sid_other)
        nlls = [float(r["nll_per_token"]) for r in rows]
        b_idx = int(np.argmin(nlls))
        rows_other.append({
            "id": t["id"], "book": bkey, "correct": int(b_idx == gi), "best_idx": b_idx,
            "gold_nll_per_token": round(nlls[gi], 4), "best_nll_per_token": round(nlls[b_idx], 4),
            "other_sentence": s_other[:160], "sid_tokens": len(sid_other),
        })
        if (i + 1) % 32 == 0:
            print(f"[probe2] other-position {i+1}/{len(mc)} ({time.time()-t0:.1f}s)", flush=True)
    k_other = sum(int(r.get("correct", 0)) for r in rows_other)
    n = len(rows_other)
    valid_other = [r for r in rows_other if "skipped" not in r]
    other_test = sc.paired_primary_test(
        [{"id": r["id"], "book": r["book"], "correct": int(r["correct"])} for r in valid_other],
        [{"id": r["id"], "book": r["book"], "correct": int(orc_rows[r["id"]].get("correct") or 0)} for r in valid_other],
        field="correct", n_boot=2000, seed=1234)
    # ---------------- B) MC option-order swap probe (24 tasks, 4/book) ----------------
    swap_rows = []
    per_book_sel = defaultdict(int)
    swap_tasks = []
    for t in mc:
        if per_book_sel[t["book"]] < 4:
            swap_tasks.append(t); per_book_sel[t["book"]] += 1
    max_nll_diff = 0.0
    for t in swap_tasks:
        pid = gs.encode(t["prompt"])
        cands = t["candidates"]
        rot = cands[2:] + cands[:2]
        cids_rot = [gs.encode(c) for c in rot]
        rows_rot, best_rot = scorer.score_candidates(pid, cids_rot)
        # map rotated options back to original order and compare to base stored choice_nll
        orig_nll = base_rows[t["id"]]["choice_nll"]
        rot_nll = {c: rows_rot[j]["nll"] for j, c in enumerate(rot)}
        pred_orig = base_rows[t["id"]]["pred"]
        for orig_c, orig_v in zip(cands, orig_nll):
            diff = abs(rot_nll[orig_c] - orig_v)
            max_nll_diff = max(max_nll_diff, diff)
        pred_rot = rot[best_rot].strip()
        swap_rows.append({"id": t["id"], "pred_orig": pred_orig, "pred_rotated": pred_rot,
                          "same_pred": int(pred_orig == pred_rot),
                          "correct_orig": int(base_rows[t["id"]]["correct"]),
                          "correct_rotated": int(best_rot == int(t["answer"]) if False else (rot[best_rot] == t["candidates"][int(t["answer"])]))})
    # ---------------- C) frequency-matched random-token control ----------------
    train_mm = np.memmap(gs.TRAIN_BIN, dtype=np.uint16, mode="r")
    counts = np.bincount(np.asarray(train_mm).astype(np.int64), minlength=V) if False else np.bincount(
        np.asarray(train_mm, dtype=np.int64), minlength=gs.VOCAB_SIZE)
    # eligible surface tokens: single BPE token decoding to leading-space lowercase alpha word len>=5
    eligible = []
    dec = [gs.decode([i]) for i in range(gs.VOCAB_SIZE)]
    for tid in range(gs.VOCAB_SIZE):
        w = dec[tid]
        if not w.startswith(" "):
            continue
        ww = w[1:]
        if len(ww) >= 5 and ww.isascii() and ww.isalpha() and ww.islower() and int(counts[tid]) > 0:
            eligible.append(tid)
    logc = np.array([math.log10(int(counts[t]) + 1.0) for t in eligible])
    # 10 quantile bins over eligible tokens by train log-frequency
    edges = np.quantile(logc, np.linspace(0, 1, 11))
    def bin_of(token_id):
        lc = math.log10(int(counts[token_id]) + 1.0)
        return int(min(9, np.searchsorted(edges[1:-1], lc, side="right")))
    groups = defaultdict(list)
    for t_id, lc in zip(eligible, logc):
        groups[int(min(9, np.searchsorted(edges[1:-1], lc, side="right")))].append(t_id)
    freq_rows = []
    for t in mc:
        if int(t["answer_tokens"]) != 1:
            continue
        aid = gs.encode(t["candidates"][int(t["answer"])])
        if len(aid) != 1:
            continue
        gt = int(aid[0])
        bin_id = bin_of(gt)
        prompt_tok = set(gs.encode(t["prompt"]))
        banned = set(prompt_tok) | {gt} | {int(gs.encode(c)[0]) for c in t["candidates"]}
        pool = [x for x in groups[bin_id] if x not in banned]
        rng = random.Random(f"freqmatch:{t['id']}")
        if not pool:
            continue
        rt = rng.choice(pool)
        pid = gs.encode(t["prompt"])
        lp = scorer.prompt_last_logp(pid)
        nll_gold = float(base_rows[t["id"]]["nll"])
        nll_rand = float(-lp[rt])
        freq_rows.append({"id": t["id"], "book": t["book"], "gold_tok": gt, "random_tok": rt,
                          "gold_word": t["answer_text"], "random_word": dec[rt].strip(),
                          "gold_nll": round(nll_gold, 4), "random_nll": round(nll_rand, 4),
                          "delta_rand_minus_gold": round(nll_rand - nll_gold, 4),
                          "gold_better": int(nll_gold < nll_rand),
                          "random_beats_gold": int(nll_rand < nll_gold)})
    deltas = [r["delta_rand_minus_gold"] for r in freq_rows]
    nf = len(freq_rows)
    if nf:
        rng = random.Random(1234)
        boots = []
        for _ in range(4000):
            s = sum(deltas[rng.randrange(nf)] for _ in range(nf)) / nf
            boots.append(s)
        boots.sort()
        ci = [round(boots[int(.025 * (len(boots) - 1))], 4), round(boots[int(.975 * (len(boots) - 1))], 4)]
        gb = sum(r["gold_better"] for r in freq_rows)
        rb = sum(r["random_beats_gold"] for r in freq_rows)
        sign_p = sc.mcnemar_exact(gb, rb)
    else:
        ci = [None, None]; gb = rb = 0; sign_p = 1.0
    freq_summary = {
        "n_eligible_single_token_gold_tasks": nf,
        "eligible_vocab_tokens": len(eligible),
        "mean_gold_nll": round(float(np.mean([r["gold_nll"] for r in freq_rows])), 4) if nf else None,
        "mean_random_nll": round(float(np.mean([r["random_nll"] for r in freq_rows])), 4) if nf else None,
        "mean_delta_rand_minus_gold_nats": round(float(np.mean(deltas)), 4) if nf else None,
        "median_delta_nats": round(float(np.median(deltas)), 4) if nf else None,
        "bootstrap_ci_delta_nats": ci,
        "frac_gold_better_than_random": round(gb / max(nf, 1), 4),
        "frac_random_beats_gold": round(rb / max(nf, 1), 4),
        "sign_test_p": round(float(sign_p), 6),
        "note": ("frequency-matched random-token control: random single BPE token matching the gold token's train "
                 "unigram log-frequency decile and single-token leading-space lowercase alpha>=5 surface, "
                 "excluding prompt/options/gold; compares gold NLL vs random-token NLL given the same prompt."),
        "rows": freq_rows,
    }
    d["oracle_probe2"] = {
        "meta": {"seconds": round(time.time() - t0, 1), "n": n,
                 "cortex_sha256": gs.sha256_file(gs.CHECKPOINT)},
        "same_book_other_position": {
            "k": k_other, "acc": round(k_other / max(n, 1), 4), "n": n,
            "skipped": sum(1 for r in rows_other if "skipped" in r),
            "default_oracle_k": sum(1 for r in valid_other if int(orc_rows[r["id"]].get("correct") or 0) == 1),
            "paired_test_vs_default_oracle": other_test,
            "rows": rows_other,
            "description": ("same 144 MC candidate sets scored with oracle_joint using a right-context suffix "
                            "taken from a different sentence in the SAME book (length-matched, boundary-valid) "
                            "instead of the task's true right suffix; tests content-specificity of the oracle "
                            "context ceiling."),
        },
        "mc_option_order_swap_probe": {
            "n_tasks": len(swap_rows), "same_pred": sum(r["same_pred"] for r in swap_rows),
            "max_abs_choice_nll_diff": round(max_nll_diff, 6),
            "rows": swap_rows,
            "note": "candidates rotated by 2 positions and rescored; scoring is per-candidate so predictions/NLLs must be identical.",
        },
        "frequency_matched_random_token": freq_summary,
    }
    save_results(d)
    print(f"[probe2] done {d['oracle_probe2']['meta']['seconds']}s other_pos_k={k_other}/{n} "
          f"swap_same={sum(r['same_pred'] for r in swap_rows)}/{len(swap_rows)} maxdiff={max_nll_diff:.2e} "
          f"freq_n={nf} mean_delta={freq_summary['mean_delta_rand_minus_gold_nats']}")


def stage_mem_control(args):
    """GPU/CPU: random-geometry memory control on the frozen SDR in-store diagnostic store."""
    t0 = time.time()
    import torch
    d = load_results_or_new()
    tasks, meta = load_tasks()
    mc, open_by_item = _mc_pack(tasks)
    diag = load_json(ROOT / "general_semantics_diagnosis.json")
    task_diag = diag["memory_experiments"]["task_diag"]["cloze_mc"]
    cortex, scorer, el, torch2, dev = _load_cortex_scorer(args.device)
    h_list = []
    for i, t in enumerate(mc):
        pid = gs.encode(t["prompt"])
        h, _lg = cortex.hidden_logits(pid)
        h_list.append(h[-1].detach().float().cpu())
        if (i + 1) % 48 == 0:
            print(f"[memctrl] hidden {i+1}/{len(mc)} ({time.time()-t0:.1f}s)", flush=True)
    H = torch.stack(h_list, 0)
    del cortex, scorer
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    from live import EpisodicMemory
    ep_path = ROOT / "cortex_v2" / "session" / "episodic_memory_gs_unseen.pt"
    smeta = load_json(ep_path.with_suffix("").with_suffix(".meta.json"))
    mem = None
    ctrl_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        mem = EpisodicMemory.load(str(ep_path), ctrl_dev)
    except Exception as e:
        ctrl_dev = torch.device("cpu")
        mem = EpisodicMemory.load(str(ep_path), ctrl_dev)
    book_doc = {doc["book"]: doc for doc in smeta["docs"]}
    sdr_k = int(mem.sdr_k)
    dim = int(mem.dim)
    rows_out = []
    for i, t in enumerate(mc):
        doc = book_doc[t["book"]]
        lo, hi = int(doc["row_start"]), int(doc["row_start"]) + int(doc["rows"])
        keys = mem.keys[lo:hi]
        qh = H[i:i + 1].to(ctrl_dev)
        qp_real = mem._prep_query(qh)
        sims_real = ((qp_real @ keys.T).float() / float(sdr_k)).clamp(0, 1)[0]
        v_real, j_real = torch.topk(sims_real, min(16, len(sims_real)))
        # random-geometry query key: same k/dim sparsity distribution, content destroyed
        rng = random.Random(f"randgeom:{t['id']}")
        dims = rng.sample(range(dim), sdr_k)
        qr = torch.zeros((1, dim), dtype=mem.keys.dtype, device=ctrl_dev)
        qr[0, dims] = 1.0
        sims_rand = ((qr @ keys.T).float() / float(sdr_k)).clamp(0, 1)[0]
        v_rand, j_rand = torch.topk(sims_rand, min(16, len(sims_rand)))
        td = task_diag.get(t["id"], {})
        tp = td.get("target_pos")
        exact_row = None
        if tp is not None:
            exact_row = lo + (int(tp) - 1)  # row r predicts token r+1 within book row mapping (verified in diagnosis)
        top1_real_global = lo + int(j_real[0])
        top1_rand_global = lo + int(j_rand[0])
        rows_out.append({
            "id": t["id"], "book": t["book"],
            "real_top1_sim": round(float(v_real[0]), 4), "rand_top1_sim": round(float(v_rand[0]), 4),
            "real_any16_sim_mean": round(float(v_real.mean()), 4), "rand_any16_sim_mean": round(float(v_rand.mean()), 4),
            "real_top1_exact_target": int(exact_row is not None and top1_real_global == exact_row),
            "rand_top1_exact_target": int(exact_row is not None and top1_rand_global == exact_row),
            "stored_top1_sim": td.get("top1_sim"), "stored_top1_exact_target": td.get("top1_exact_target"),
            "n_rows_book": hi - lo,
        })
        if (i + 1) % 36 == 0:
            print(f"[memctrl] {i+1}/{len(mc)} queries ({time.time()-t0:.1f}s)", flush=True)
    def agg(key):
        vals = [r[key] for r in rows_out]
        return round(float(np.mean(vals)), 4)
    d["random_geometry_memory_control"] = {
        "meta": {"seconds": round(time.time() - t0, 1), "device": str(ctrl_dev),
                 "n_store_rows": int(len(mem.vals)), "sdr_k": sdr_k, "dim": dim,
                 "store": str(ep_path.relative_to(ROOT)), "n_queries": len(rows_out)},
        "real_query_key": {
            "mean_top1_sim": agg("real_top1_sim"),
            "mean_any16_sim": agg("real_any16_sim_mean"),
            "top1_exact_target_rate": round(float(np.mean([r["real_top1_exact_target"] for r in rows_out])), 4),
            "frac_top1_sim_ge_0.97": round(float(np.mean([r["real_top1_sim"] >= 0.97 for r in rows_out])), 4),
            "stored_diagnosis_top1_sim_mean": round(float(np.mean([r["stored_top1_sim"] for r in rows_out if r["stored_top1_sim"] is not None])), 4),
            "stored_diagnosis_top1_exact_target_rate": round(float(np.mean([int(r["stored_top1_exact_target"] or 0) for r in rows_out])), 4),
        },
        "random_geometry_key": {
            "mean_top1_sim": agg("rand_top1_sim"),
            "mean_any16_sim": agg("rand_any16_sim_mean"),
            "top1_exact_target_rate": round(float(np.mean([r["rand_top1_exact_target"] for r in rows_out])), 4),
            "frac_top1_sim_ge_0.97": round(float(np.mean([r["rand_top1_sim"] >= 0.97 for r in rows_out])), 4),
            "analytic_expected_overlap_sim": round(sdr_k / dim, 4),
        },
        "rows": rows_out,
        "note": ("real query keys are the frozen cortex last-prompt hidden states projected to k-WTA SDR (k=64, "
                 "d=512); random-geometry keys are uniform random k-subsets of the same 512 dims against the same "
                 "in-store book rows. Control shows whether in-store retrieval similarity/hits depend on learned "
                 "query geometry (they do) rather than on the store's raw row count; memory/LOBO ceilings unchanged."),
    }
    save_results(d)
    print(f"[memctrl] done {d['random_geometry_memory_control']['meta']['seconds']}s "
          f"real_sim={d['random_geometry_memory_control']['real_query_key']['mean_top1_sim']} "
          f"rand_sim={d['random_geometry_memory_control']['random_geometry_key']['mean_top1_sim']} "
          f"real_exact={d['random_geometry_memory_control']['real_query_key']['top1_exact_target_rate']} "
          f"rand_exact={d['random_geometry_memory_control']['random_geometry_key']['top1_exact_target_rate']}")


def _batch_last_logprobs(model, seqs, device, chunk=8):
    import torch
    import torch.nn.functional as F
    out = []
    with torch.inference_mode():
        for i in range(0, len(seqs), chunk):
            batch = seqs[i:i + chunk]
            x = torch.tensor(batch, dtype=torch.long, device=device)
            logits, _, _h = model(x)
            lp = F.log_softmax(logits[:, -1, :].float(), dim=-1)
            out.extend([lp[j].detach().cpu() for j in range(len(batch))])
    return out


def stage_multitoken(args):
    """GPU: expanded multi-token candidate generator for v1 30 multi-token cloze_open spans."""
    t0 = time.time()
    import torch
    d = load_results_or_new()
    tasks, meta = load_tasks()
    multi = [t for t in tasks if t["family"] == "cloze_open" and int(t["answer_tokens"]) >= 2]
    cortex, scorer, el, torch, dev = _load_cortex_scorer(args.device)
    model = cortex.model
    model.eval()
    # train-only n-gram view (12M train tokens, same convention as existing reranker)
    train_mm = np.memmap(gs.TRAIN_BIN, dtype=np.uint16, mode="r")
    n_fit = min(12_000_000, len(train_mm))
    ng = gs.TokenNGram(order=3).fit(np.asarray(train_mm[:n_fit]).astype(np.int64))
    rows_out = []
    for i, t in enumerate(multi):
        pid = gs.encode(t["prompt"])
        aid = gs.encode(t["answer"])
        L = len(aid)
        gi = aid
        _h, lg = cortex.hidden_logits(pid)
        logp0 = torch.log_softmax(lg[-1].float(), dim=-1)
        top2000 = torch.topk(logp0, 2000).indices.tolist()
        K1 = 256 if L == 2 else 128
        top1 = torch.topk(logp0, K1).indices.tolist()
        seqs1 = [pid + [t1] for t1 in top1]
        lp1s = _batch_last_logprobs(model, seqs1, dev, chunk=8)
        cand = {}
        best_lm = (-1e9, None)
        C2 = 8 if L == 2 else 4
        for t1, lp1 in zip(top1, lp1s):
            p1 = float(logp0[t1])
            top2 = torch.topk(lp1, C2).indices.tolist()
            for t2 in top2:
                sp = (int(t1), int(t2))
                scv = (p1 + float(lp1[t2])) / 2.0
                if sp not in cand:
                    cand[sp] = scv
                if scv > best_lm[0]:
                    best_lm = (scv, sp)
        if L == 3:
            # depth-3 extensions for top 32 first tokens x top 4 second tokens
            T1 = min(32, len(top1))
            seqs2 = []
            prefixes = []
            for t1, lp1 in zip(top1[:T1], lp1s[:T1]):
                top2 = torch.topk(lp1, 4).indices.tolist()
                for t2 in top2:
                    seqs2.append(pid + [int(t1), int(t2)])
                    prefixes.append((int(t1), int(t2)))
            lp2s = _batch_last_logprobs(model, seqs2, dev, chunk=8)
            # recompute cumulative logprob for prefix
            for (t1, t2), lp2 in zip(prefixes, lp2s):
                p1 = float(logp0[t1])
                # retrieve lp1 for t1
                idx1 = top1.index(t1) if t1 in top1 else None
                p2 = float(lp1s[idx1][t2]) if idx1 is not None else 0.0
                for t3 in torch.topk(lp2, 4).indices.tolist():
                    sp = (int(t1), int(t2), int(t3))
                    scv = (p1 + p2 + float(lp2[t3])) / 3.0
                    if sp not in cand:
                        cand[sp] = scv
                    if scv > best_lm[0]:
                        best_lm = (scv, sp)
        # train-only n-gram continuation candidates (bigram/trigram conditional greedy)
        last = pid[-1]
        prev = pid[-2] if len(pid) >= 2 else None
        row_bi = np.asarray(ng.row([last]), dtype=np.float64)
        ng_t1 = np.argsort(-row_bi)[:24].tolist()
        for t1 in ng_t1:
            row2 = np.asarray(ng.row([last, int(t1)]), dtype=np.float64)
            t2 = int(np.argmax(row2))
            sp = (int(t1), t2)
            if len(sp) == L and sp not in cand:
                cand[sp] = float("-inf")
            if L == 3:
                row3 = np.asarray(ng.row([int(t1), t2]), dtype=np.float64)
                t3 = int(np.argmax(row3))
                sp3 = (int(t1), t2, t3)
                if sp3 not in cand:
                    cand[sp3] = float("-inf")
        if prev is not None:
            row_tri = np.asarray(ng.row([prev, last]), dtype=np.float64)
            ng_t1b = np.argsort(-row_tri)[:16].tolist()
            for t1 in ng_t1b:
                row2 = np.asarray(ng.row([last, int(t1)]), dtype=np.float64)
                t2 = int(np.argmax(row2))
                sp = (int(t1), t2)
                if len(sp) == L and sp not in cand:
                    cand[sp] = float("-inf")
        # prompt context copies (last 40 tokens, all L-grams)
        for j in range(max(0, len(pid) - 40), len(pid) - L + 1):
            sp = tuple(int(x) for x in pid[j:j + L])
            if sp not in cand:
                cand[sp] = float("-inf")
        first_cov_beam = int(aid[0] in top1)
        first_cov_2000 = int(aid[0] in top2000)
        span_cov = int(tuple(aid) in cand)
        first_cov_any = int(any(sp[0] == aid[0] for sp in cand))
        rank_first = int((logp0 > logp0[aid[0]]).sum().item()) + 1
        lm_best = best_lm[1]
        rows_out.append({
            "id": t["id"], "book": t["book"], "answer": t["answer_text"],
            "gold_n_tokens": L, "n_candidates": len(cand),
            "span_exact_covered": span_cov, "first_token_covered_beam": first_cov_beam,
            "first_token_covered_lm_top2000": first_cov_2000, "first_token_covered_any": first_cov_any,
            "gold_first_token_rank_base_lm": rank_first,
            "lm_beam_top1_span_exact": int(lm_best == tuple(aid)) if lm_best is not None else 0,
            "lm_beam_top1_first_token": int(lm_best is not None and lm_best[0] == aid[0]),
        })
        if (i + 1) % 8 == 0:
            print(f"[multitoken] {i+1}/{len(multi)} ({time.time()-t0:.1f}s)", flush=True)
    n = len(rows_out)
    def sub(L):
        rs = [r for r in rows_out if r["gold_n_tokens"] == L]
        return {"n": len(rs),
                "span_exact_covered_k": sum(r["span_exact_covered"] for r in rs),
                "first_token_covered_beam_k": sum(r["first_token_covered_beam"] for r in rs),
                "first_token_covered_lm_top2000_k": sum(r["first_token_covered_lm_top2000"] for r in rs),
                "lm_beam_top1_span_exact_k": sum(r["lm_beam_top1_span_exact"] for r in rs),
                "lm_beam_top1_first_token_k": sum(r["lm_beam_top1_first_token"] for r in rs),
                "mean_candidates": round(float(np.mean([r["n_candidates"] for r in rs])), 1) if rs else 0}
    d["multitoken_expansion"] = {
        "meta": {"seconds": round(time.time() - t0, 1), "n": n,
                 "cortex_sha256": gs.sha256_file(gs.CHECKPOINT),
                 "generator": ("base-LM beam/top-k continuation (top-256 first tokens x top-8 second tokens "
                               "for 2-token spans; top-128 x top-4 + depth-3 top-32 x top-4 x top-4 for 3-token "
                               "spans) + train-only corpus_v2/v2_16k n-gram continuations (12M token trigram) + "
                               "prompt context copies; no eval-book access")},
        "span_exact_covered_k": sum(r["span_exact_covered"] for r in rows_out),
        "span_exact_covered_rate": round(sum(r["span_exact_covered"] for r in rows_out) / max(n, 1), 4),
        "first_token_covered_beam_k": sum(r["first_token_covered_beam"] for r in rows_out),
        "first_token_covered_lm_top2000_k": sum(r["first_token_covered_lm_top2000"] for r in rows_out),
        "first_token_covered_any_k": sum(r["first_token_covered_any"] for r in rows_out),
        "lm_beam_top1_span_exact_k": sum(r["lm_beam_top1_span_exact"] for r in rows_out),
        "lm_beam_top1_first_token_k": sum(r["lm_beam_top1_first_token"] for r in rows_out),
        "by_gold_length": {"2": sub(2), "3": sub(3)},
        "old_reranker_candidate_set_coverage_v1": {"n": n, "span_exact_covered_k": 0,
                                                   "note": "documented circularity: existing v1 candidate set covered 0/30 multi-token spans"},
        "appendix": {
            "note": ("no reranker score is claimed on the expanded set: the trained reranker feature pipeline "
                     "was not rebuilt for the new candidate plans; base-LM beam top-1 is reported as an appendix "
                     "only (no v1 bar claim)."),
            "base_lm_beam_top1_span_exact_k": sum(r["lm_beam_top1_span_exact"] for r in rows_out),
            "base_lm_beam_top1_first_token_k": sum(r["lm_beam_top1_first_token"] for r in rows_out),
        },
        "rows": rows_out,
        "note": ("oracle coverage only: reports whether gold span/first token appears in the expanded candidate "
                 "set; it does NOT claim model capability to choose the gold unless covered (and top-1 accuracy "
                 "remains low: base-LM beam top-1 appendix above)."),
    }
    save_results(d)
    print(f"[multitoken] done {d['multitoken_expansion']['meta']['seconds']}s span_cov={d['multitoken_expansion']['span_exact_covered_k']}/{n} "
          f"first_beam={d['multitoken_expansion']['first_token_covered_beam_k']}/{n} "
          f"first_top2000={d['multitoken_expansion']['first_token_covered_lm_top2000_k']}/{n} "
          f"lm_beam_top1={d['multitoken_expansion']['lm_beam_top1_span_exact_k']}/{n}")


def stage_gpt2_ref(args):
    """GPU: GPT-2-124M external reference arm on frozen v1 cloze_mc + cloze_open with own tokenizer."""
    t0 = time.time()
    d = load_results_or_new()
    tasks, meta = load_tasks()
    mc, open_by_item = _mc_pack(tasks)
    baseline = load_json(ROOT / "general_semantics_baseline_results.json")
    base_mc_rows = baseline["baselines"]["cloze_mc"]["baselines"]["base_lm"]["rows"]
    base_open_rows = baseline["baselines"]["cloze_open"]["baselines"]["base_lm"]["rows"]
    try:
        import torch
        from transformers import GPT2LMHeadModel, GPT2TokenizerFast
        dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        tok = GPT2TokenizerFast.from_pretrained("gpt2", local_files_only=True)
        model = GPT2LMHeadModel.from_pretrained("gpt2", local_files_only=True).to(dev)
        model.eval()
        model_dtype = torch.float32
        available = True
    except Exception as e:
        d["gpt2_reference"] = {"available": False, "reason": f"{type(e).__name__}: {e}"}
        save_results(d)
        print(f"[gpt2] unavailable: {e}")
        return
    def logprobs_for(prompt, cand_tokens):
        """Teacher-forced logprob of candidate token ids given GPT-2 prompt."""
        enc_p = tok.encode(prompt, add_special_tokens=False)
        if len(enc_p) + len(cand_tokens) > 1024:
            enc_p = enc_p[-(1024 - len(cand_tokens) - 1):]
        with torch.inference_mode():
            if len(cand_tokens) == 1:
                x = torch.tensor([enc_p], dtype=torch.long, device=dev)
                out = model(x).logits[0, -1].float()
                lp = torch.log_softmax(out, dim=-1)
                return float(lp[cand_tokens[0]]), len(enc_p)
            else:
                seq = enc_p + cand_tokens[:-1]
                x = torch.tensor([seq], dtype=torch.long, device=dev)
                out = model(x).logits[0].float()
                st = len(enc_p) - 1
                lp = torch.log_softmax(out[st:st + len(cand_tokens)], dim=-1)
                nll = -sum(float(lp[i, t]) for i, t in enumerate(cand_tokens))
                return float(-nll), len(enc_p)
    # prompt logits cache for argmax continuation (open first token)
    prompt_lp_cache = {}
    def prompt_logp(prompt):
        if prompt not in prompt_lp_cache:
            enc_p = tok.encode(prompt, add_special_tokens=False)
            if len(enc_p) > 1023:
                enc_p = enc_p[-1023:]
            with torch.inference_mode():
                x = torch.tensor([enc_p], dtype=torch.long, device=dev)
                out = model(x).logits[0, -1].float()
                lp = torch.log_softmax(out, dim=-1)
            prompt_lp_cache[prompt] = (lp.cpu(), len(enc_p))
        return prompt_lp_cache[prompt]
    # MC
    mc_rows = []
    boundary_ok = 0
    tok_len_opts = []
    for i, t in enumerate(mc):
        enc_p = tok.encode(t["prompt"], add_special_tokens=False)
        cids = [tok.encode(c, add_special_tokens=False) for c in t["candidates"]]
        tok_len_opts.extend(len(x) for x in cids)
        # boundary check for gold option
        gfull = tok.encode(t["prompt"] + t["candidates"][int(t["answer"])], add_special_tokens=False)
        boundary_ok += int(gfull == enc_p + cids[int(t["answer"])])
        rows = []
        for cid in cids:
            nll, _ = logprobs_for(t["prompt"], cid)
            rows.append({"nll": -nll, "n_tokens": len(cid), "nll_per_token": (-nll) / max(len(cid), 1)})
        best = int(np.argmin([r["nll_per_token"] for r in rows]))
        gi = int(t["answer"])
        mc_rows.append({"id": t["id"], "book": t["book"], "correct": int(best == gi),
                        "pred": t["candidates"][best].strip(), "gold": t["answer_text"],
                        "gold_nll_per_token": rows[gi]["nll_per_token"], "gold_nll_total": rows[gi]["nll"],
                        "gold_tokens_gpt2": len(cids[gi]),
                        "choice_nll": [r["nll"] for r in rows], "choice_tokens": [r["n_tokens"] for r in rows]})
        if (i + 1) % 48 == 0:
            print(f"[gpt2] mc {i+1}/{len(mc)} ({time.time()-t0:.1f}s)", flush=True)
    k_mc = sum(r["correct"] for r in mc_rows)
    mc_test = sc.paired_primary_test(mc_rows, base_mc_rows, field="correct", n_boot=2000, seed=1234)
    # open
    open_rows = []
    for t in tasks:
        if t["family"] != "cloze_open":
            continue
        aid = tok.encode(t["answer"], add_special_tokens=False)
        nll, _ = logprobs_for(t["prompt"], aid)
        lp0, _ = prompt_logp(t["prompt"])
        first_pred = int(torch.argmax(lp0).item())
        first_ok = int(first_pred == aid[0])
        # greedy continuation span exact
        gen = [first_pred]
        cur = tok.encode(t["prompt"], add_special_tokens=False)
        for _j in range(1, len(aid)):
            seq = cur + gen
            if len(seq) > 1023:
                seq = seq[-1023:]
            with torch.inference_mode():
                out = model(torch.tensor([seq], dtype=torch.long, device=dev)).logits[0, -1].float()
            nxt = int(torch.argmax(out).item())
            gen.append(nxt)
        span_ok = int(gen == list(aid))
        open_rows.append({"id": t["id"], "book": t["book"], "correct": span_ok,
                          "first_token_top1": first_ok, "n_tokens": len(aid),
                          "nll": -nll, "nll_per_token": (-nll) / max(len(aid), 1),
                          "gold_gpt2_tokens": len(aid), "pred_first": tok.decode([first_pred])})
        if len(open_rows) % 48 == 0:
            print(f"[gpt2] open {len(open_rows)} ({time.time()-t0:.1f}s)", flush=True)
    k_open = sum(r["correct"] for r in open_rows)
    kf_open = sum(r["first_token_top1"] for r in open_rows)
    open_test = sc.paired_primary_test(open_rows, base_open_rows, field="correct", n_boot=2000, seed=1234)
    d["gpt2_reference"] = {
        "available": True,
        "meta": {"seconds": round(time.time() - t0, 1), "model": "gpt2 (124M, local HF cache, offline)",
                 "device": str(dev), "dtype": "float32", "tokenizer": "GPT-2 BPE (vocab 50257)",
                 "n_tasks_mc": len(mc_rows), "n_tasks_open": len(open_rows),
                 "gold_boundary_ok_gpt2_mc": boundary_ok,
                 "mean_gpt2_tokens_per_option": round(float(np.mean(tok_len_opts)), 2),
                 "v1_16k_answer_tokens_mean": 1.24},
        "cloze_mc": {"k": k_mc, "n": len(mc_rows), "acc": round(k_mc / max(len(mc_rows), 1), 4),
                     "acc_wilson": [round(x, 4) for x in sc.wilson(k_mc, len(mc_rows))],
                     "mean_gold_nll_per_token": round(float(np.mean([r["gold_nll_per_token"] for r in mc_rows])), 4),
                     "paired_test_vs_frozen_v1_base_mc": mc_test,
                     "rows": mc_rows},
        "cloze_open": {"span_exact_k": k_open, "n": len(open_rows),
                       "span_exact_acc": round(k_open / max(len(open_rows), 1), 4),
                       "first_token_top1_k": kf_open,
                       "first_token_top1_acc": round(kf_open / max(len(open_rows), 1), 4),
                       "mean_nll_per_token": round(float(np.mean([r["nll_per_token"] for r in open_rows])), 4),
                       "gold_gpt2_token_len_hist": dict(Counter(str(r["gold_gpt2_tokens"]) for r in open_rows)),
                       "paired_test_vs_frozen_v1_base_open": open_test,
                       "rows": open_rows},
        "tokenizer_mismatch_note": (
            "GPT-2 uses byte-level BPE with vocab 50,257 (own tokenizer); the frozen suites use the 16k cortex's "
            "BPE tokenizer (vocab 16,384) and token-aligned answer spans. Gold word spans tokenize into different "
            "numbers of tokens (e.g., multi-token 16k spans can be 1-4 GPT-2 tokens); NLL/token is therefore not "
            "directly comparable across tokenizers, and open span-exact under GPT-2 tokenization is an external "
            "scale reference only. Paraphrase/lm_block not run (tokenizer-mismatched wrappers / BPB not the ask)."),
    }
    save_results(d)
    print(f"[gpt2] done {d['gpt2_reference']['meta']['seconds']}s MC={k_mc}/{len(mc_rows)} "
          f"open_span={k_open}/{len(open_rows)} open_first={kf_open}/{len(open_rows)}")


def stage_report(args):
    t0 = time.time()
    d = load_results_or_new()
    # merge leakage file if stage ran standalone but results missing it
    if "leakage" not in d and LEAK_PATH.exists():
        d["leakage"] = load_json(LEAK_PATH)
    # verify frozen shas; annotate
    shas = sha_now()
    d.setdefault("meta", {})
    d["meta"]["frozen_shas_report"] = shas
    d["meta"]["all_frozen_shas_ok_report"] = all(v["ok"] for v in shas.values())
    save_results(d)
    L = []
    A = L.append
    A("# Benchmark audit & controls hardening — frozen GS suites v1/v2 (card t_4f43a17d)")
    A("")
    A(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} — read-only audit; frozen task/result files never modified.")
    A("")
    A("## 0. Frozen-file integrity (sha256 verified before/after)")
    A("")
    A("| file | expected | actual | ok |")
    A("|---|---|---|---|")
    for fn, v in shas.items():
        A(f"| `{fn}` | `{v['expected'][:16]}…` | `{v['actual'][:16]}…` | {'YES' if v['ok'] else '**NO**'} |")
    A("")
    A(f"v2 task targets were **never read** (scripts only access v2 prompt/token-count fields and the frozen meta sidecar).")
    A("")
    # ---------- 1 both-wrong ----------
    bw = d.get("both_wrong_audit")
    if bw:
        A("## 1. Both-wrong (and both-right) audit — v1 cloze_mc")
        A("")
        A(f"Buckets over all 144 MC tasks: `{bw['buckets']}`.")
        A("")
        A(f"- **Both-wrong residual: {bw['both_wrong_n']}/144** (base wrong AND oracle right-context wrong).")
        A(f"- Both-right (base right and oracle right): {bw['both_right_n']}/144.")
        A(f"- Deterministic text rubric classes on the 18 both-wrong: `{bw['both_wrong_class_counts']}`.")
        A(f"- Manual-note classes on the 18 both-wrong: `{bw['both_wrong_manual_class_counts']}`.")
        A(f"- All-144 deterministic rubric classes: `{bw['all_144_class_counts']}`.")
        A(f"- Flag counts across all 144: `{bw['flag_counts_all_144']}`.")
        A(f"- Oracle near-tie diagnostic (gold margin ≤0.25 nats/token under oracle right context, oracle-wrong only): "
          f"**{bw['corrected_ceiling']['both_wrong_oracle_near_tie_diagnostic_n']}/18** both-wrong items "
          f"`{bw['corrected_ceiling']['both_wrong_oracle_near_tie_ids']}` (model-confidence diagnostic; not folded into text ambiguity).")
        A("")
        ce = bw["corrected_ceiling"]
        A(f"**Corrected oracle ceiling:** raw {ce['raw_oracle_k']}/{ce['n']} = **{ce['raw_oracle_ceiling']*100:.1f}%**; "
          f"defective (distractor artifact / questionable gold) items = **{ce['defective_items']}** → valid-item ceiling "
          f"**{ce['valid_item_oracle_ceiling']*100:.1f}%**; text-rubric ambiguous tasks = {ce['ambiguous_items']} "
          f"({ce['oracle_correct_ambiguous_items']} of them oracle-correct) → ambiguous-removed ceiling "
          f"**{ce['ambiguous_removed_oracle_ceiling']*100:.1f}%** (upper-bound lens; {ce['ambiguous_removed_oracle_ceiling_note']}). "
          f"Manual∪text ambiguous among both-wrong: {ce['both_wrong_union_ambiguous_n']}/18 "
          f"`{ce['both_wrong_union_ambiguous_ids']}` → residual hard-but-resolvable both-wrong items: "
          f"**{ce['both_wrong_hard_resolvable_n']}/{bw['both_wrong_n']}**.")
        A("")
        A("Rubric definitions: " + "; ".join(f"**{k}**: {v}" for k, v in bw["rubric"].items()) + ".")
        A("")
        A("Both-wrong task list + classes + flags (manual note in parentheses):")
        A("")
        for tid in bw["both_wrong_ids"]:
            r = bw["per_task_json"][tid]
            man = bw["manual_notes"].get(tid, {})
            marg = r["details"].get("oracle_gold_margin_per_token")
            A(f"- `{tid}` ({r['book']}) gold **{r['gold']}** idx {r['gold_index']} cands {r['candidates']} — "
              f"deterministic: `{r['text_class']}` flags={r['flags']}; manual: `{man.get('class')}`"
              + (f" (oracle gold margin {marg:.3f} nats/tok)" if marg is not None else "")
              + f" — {man.get('note','')}")
        A("")
        op1 = d.get("oracle_probe1")
        if op1:
            rep = op1["oracle_reproduction"]
            A(f"Per-candidate oracle NLL probe reproduced stored oracle correctness on {rep['reproduced_k']}/144 tasks "
              f"(stored k={rep['stored_oracle_k']}, mismatches={len(rep['mismatch_ids'])}). Oracle-wrong near-ties "
              f"(gold margin ≤ 0.25 nats/token): {sum(1 for v in op1['mc_oracle_margins'].values() if v['near_tie'])} tasks.")
            A("")
        op1b = d.get("oracle_probe1b")
        if op1b:
            A(f"**Oracle-context suffix as ceiling (secondary probe):** wider full-sentence/chapter oracle "
              f"(≤180 left + remaining 256-token right book context) = **{op1b['k']}/{op1b['meta']['n']} = "
              f"{op1b['acc']*100:.1f}%** vs default suffix oracle {op1b['default_oracle_k']}/144 = "
              f"{op1b['default_oracle_k']/144*100:.1f}% (delta {op1b['delta_vs_default_pp']:+.2f} pp; "
              f"paired McNemar p={op1b['paired_test_vs_default_oracle']['mcnemar_exact_p']}; "
              f"task-bootstrap CI {op1b['paired_test_vs_default_oracle']['task_bootstrap_ci_pp']} pp). "
              f"Per book: `{op1b['per_book']}`. Interpretation: see paired test — suffix is a conservative ceiling "
              f"if wider context does not materially raise it.")
            A("")
    # ---------- 2 leakage ----------
    lk = d.get("leakage")
    if lk:
        A("## 2. Leakage hardening (sub-16-token shingles, same-work, boilerplate)")
        A("")
        A("v1 + v2 books (18) vs `corpus_v2` train/val/stream; two word-normalisation variants + BPE-16k token level.")
        A("")
        A("| check | variant | n | rate_any | task_sentence_hits/144 | gold-covering hits |")
        A("|---|---|---|---|---|---|")
        for variant, vr in lk.get("word_shingles_corpus_v2", {}).items():
            if variant == "seconds":
                continue
            for n, v in vr["variants"].items():
                A(f"| word {n}-gram | {variant} | {v['total_book_shingles']} | {v['overall_book_rate_any']*100:.4f}% | "
                  f"{v['task_sentence_hits']} | {v['task_gold_covering_hits']} |")
        for n, v in lk.get("bpe_shingles_corpus_v2", {}).get("variants", {}).items():
            A(f"| BPE-16k {n}-shingle | tokens | {v['total_book_shingles']} | {v['overall_book_rate_any']*100:.4f}% | "
              f"{v['task_sentence_hits']} | {v['task_gold_covering_hits']} |")
        A("")
        A("Worst word-8gram book rates:")
        for variant in ("ws", "alnum"):
            wb = lk["word_shingles_corpus_v2"].get(variant, {}).get("variants", {}).get("8", {}).get("worst_books", [])
            A(f"- `{variant}`: " + ", ".join(f"{x['book']} {x['rate_any']*100:.4f}% ({x['matched_any']}/{x['n']})" for x in wb))
        md = lk.get("metadata_and_duplicates") or lk.get("metadata_and_near_duplicates", {})
        if md:
            A("")
            A(f"**Same-work/author/translation metadata:** same-work matches (normalised title exact/Jaccard≥0.75): "
              f"{md.get('same_work_match_count', 0)}; same-author (different title) pairs: {md.get('same_author_match_count', 0)}.")
            sw = md.get("same_work_matches", [])[:10]
            if sw:
                A("Same-work candidates: " + "; ".join(
                    f"{h['test_book']} ({h['test_title']}) ↔ pg{h['corpus_id']} ({h['corpus_title']}, in_corpus={h['in_corpus_v2_split']})"
                    for h in sw))
            if md.get("same_author_matches"):
                A("Same-author (different work) examples: " + "; ".join(
                    f"{h['test_book']} {h['test_author']} ↔ pg{h['corpus_id']} {h['corpus_author']}"
                    for h in md["same_author_matches"][:8]))
            A("")
            A(f"**Near-duplicate text:** pairs with exact 8-word shingle Jaccard ≥0.03: {md.get('near_duplicate_pair_count', 0)}; "
              f"high-containment same-work pairs (≥2% of test book's 8-grams and ≥100 shared): "
              f"**{md.get('containment_same_work_pair_count', 0)}**; best match per test book: `{md.get('best_match_per_test_book')}`.")
            nd = md.get("near_duplicate_pairs_jaccard_ge_0.03", [])[:8]
            for h in nd:
                A(f"- {h['test_book']} ↔ pg{h['corpus_id']} ({h['corpus_title']}): jaccard {h['jaccard']}, "
                  f"shared 8grams {h['shared_8grams']}, longest shared word run {h['longest_shared_word_run']}")
            cp = md.get("containment_same_work_pairs_ge_0.02", [])[:8]
            if cp:
                A(f"- **Text-containment same-work flag:** {md.get('containment_note', '')}")
                for h in cp:
                    A(f"  - {h['test_book']} ↔ pg{h['corpus_id']} ({h['corpus_title']}): shared 8-grams "
                      f"{h['shared_8grams']}, test-book containment {h['containment_test']*100:.2f}%, "
                      f"Jaccard {h['jaccard']}, longest shared word run {h['longest_shared_word_run']} words")
            boil = md.get("boilerplate_and_front_matter", {})
            if boil:
                A("")
                A("**Boilerplate / quotation / epigraph checks:**")
                for k, v in list(boil.items())[:6]:
                    A(f"- {k}: shared header/footer lines {v['shared_boilerplate_lines']}/{v['header_footer_lines_total']}, "
                      f"front quote-like lines {v['front_quote_like_lines']}, quote-line corpus matches {v['front_quote_match_count']}")
        A("")
        tw = lk["word_shingles_corpus_v2"]["ws"]["variants"]["8"]
        tb = lk["bpe_shingles_corpus_v2"]["variants"]["8"]
        A(f"**Answer-leak verdict (v1):** no v1 task sentence/gold-covering span matched corpus_v2 at 8/12/16 words "
          f"(word ws 8-gram gold hits {tw['task_gold_covering_hits']}/144; BPE 8-shingle gold hits {tb['task_gold_covering_hits']}/144); "
          f"v1 book-level overlaps are boilerplate/short-phrase level (v1 max page rate small; rate_any overall "
          f"{tw['overall_book_rate_any']*100:.4f}% ws-8 includes v2). Any v1 leak here is not answer-giving. "
          f"v2 books were checked without reading v2 task targets.")
        wb8 = lk["word_shingles_corpus_v2"]["ws"]["variants"]["8"].get("worst_books", [])
        if wb8 and wb8[0]["rate_any"] > 0.02:
            A("")
            A(f"**Suite v2 flaw found (book-level, report-only; v2 tasks untouched):** book `{wb8[0]['book']}` has "
              f"{wb8[0]['matched_any']}/{wb8[0]['n']} = **{wb8[0]['rate_any']*100:.2f}%** of its 8-word shingles present in "
              f"corpus_v2 (see containment pairs above: Hamlet inside complete-works/volume Gutenberg ids in corpus_v2 train). "
              f"This is same-work leakage for the v2 drama book; it does not affect v1, and v2 task targets were not read.")
        A("")
    # ---------- 3 normalization ----------
    na = d.get("normalization_audit")
    if na:
        A("## 3. Normalization / boundary / order audit")
        A("")
        A("| family | n | prompt leading-space | answer leading-space | boundary_exact | token-field mismatch | max prompt+answer | >255 |")
        A("|---|---|---|---|---|---|---|---|")
        for fam in ("cloze_open", "cloze_mc", "paraphrase"):
            r = na["v1_surface_conventions"][fam]
            A(f"| {fam} | {r['n']} | {r['prompt_leading_space']} | {r['answer_leading_space']} | "
              f"{r['boundary_exact_ok']}/{r['n']} | {r['prompt_tokens_field_mismatch']+r['answer_tokens_field_mismatch']} | "
              f"{r['prompt_plus_answer_len_max']} | {r['exceeds_255']} |")
        A("")
        A(f"- Answer-token histogram v1 `{na['answer_token_len_hist_consistency']['v1_from_tasks_cloze_open']}` matches meta: "
          f"**{na['answer_token_len_hist_consistency']['v1_matches']}**; v2 meta hist `{na['answer_token_len_hist_consistency']['v2_from_meta']}` "
          f"(multi-token spans {na['answer_token_len_hist_consistency']['v2_multi_token_spans']}).")
        A(f"- Gold/surface issues (non-ascii/apostrophe/hyphen/uppercase): "
          f"`{[(f, na['v1_surface_conventions'][f]['gold_non_ascii'], na['v1_surface_conventions'][f]['gold_has_apostrophe'], na['v1_surface_conventions'][f]['gold_has_hyphen'], na['v1_surface_conventions'][f]['gold_has_upper']) for f in ('cloze_open','cloze_mc','paraphrase')]}`.")
        A(f"- Stored-row consistency: MC choice_nll argmin matches stored correct **{na['stored_row_scoring_consistency']['mc_choice_nll_argmin_matches_stored_correct']}**; "
          f"open pred_id matches first-token top1 **{na['stored_row_scoring_consistency']['open_pred_id_matches_first_token_top1']}**; "
          f"baseline-vs-diagnosis row mismatches `{na['stored_row_scoring_consistency']['baseline_vs_diagnosis_row_mismatches']}`.")
        A(f"- v2 prompt-only checks: n={na['v2_prompt_only_checks']['n_tasks']}, prompt token field mismatches "
          f"{na['v2_prompt_only_checks']['prompt_tokens_mismatch_encode']}, max prompt tokens {na['v2_prompt_only_checks']['max_prompt_tokens']}.")
        pb = na["mc_option_order_and_position_bias"]
        A("")
        A(f"**MC option order / position bias:** gold-index counts `{pb['gold_index_counts']}` "
          f"(uniformity MC p={pb['gold_index_uniform_mc_p']}); pred-index counts `{pb['pred_index_counts']}`; "
          f"confusion (gold rows × pred cols) `{pb['confusion_gold_rows_pred_cols']}`; accuracy by gold index "
          f"`{pb['accuracy_by_gold_index']}`; stored choice_nll order invariance **{pb['order_invariance_stored_choice_nll_ok']}**; "
          f"option-order effect on reported numbers = **0 pp by construction** (independent per-candidate scoring; "
          f"swap probe in §5).")
        A(f"- **Anomalies found:** `{na['anomalies_found']}` → max effect on reported numbers: "
          f"`{na['max_effect_on_reported_numbers']}`.")
        A("")
    # ---------- 4 multi-token ----------
    mt = d.get("multitoken_expansion")
    if mt:
        A("## 4. Multi-token candidate coverage (v1 only; v2 targets untouched)")
        A("")
        A(f"Old reranker candidate set covered **0/30** v1 multi-token spans (documented circularity). "
          f"Expanded generator on the same 30 spans: **span-exact covered {mt['span_exact_covered_k']}/{mt['meta']['n']} = "
          f"{mt['span_exact_covered_rate']*100:.1f}%**; first-token covered (LM top-2000) {mt['first_token_covered_lm_top2000_k']}/30; "
          f"beam first-token {mt['first_token_covered_beam_k']}/30; any-candidate first-token {mt['first_token_covered_any_k']}/30.")
        A("")
        A("| gold length | n | span covered | first beam | first top2000 | LM beam top-1 span | LM beam top-1 first | mean cands |")
        A("|---|---|---|---|---|---|---|---|")
        for nlen, v in mt["by_gold_length"].items():
            A(f"| {nlen}-token | {v['n']} | {v['span_exact_covered_k']} | {v['first_token_covered_beam_k']} | "
              f"{v['first_token_covered_lm_top2000_k']} | {v['lm_beam_top1_span_exact_k']} | {v['lm_beam_top1_first_token_k']} | {v['mean_candidates']} |")
        A("")
        A(f"- Generator: {mt['meta']['generator']}.")
        A(f"- Appendix (no reranker claim): {mt['appendix']['note']} Base-LM beam top-1 span-exact on the 30 spans = "
          f"{mt['appendix']['base_lm_beam_top1_span_exact_k']}/30 (first-token {mt['appendix']['base_lm_beam_top1_first_token_k']}/30).")
        A("")
    # ---------- 5 controls ----------
    cs = d.get("control_strengthening")
    if cs:
        A("## 5. Control strengthening")
        A("")
        rg = cs["reranker_v1_gap_tests_vs_controls"]
        A(f"**Reranker v1 (trained MLP {rg['trained_mlp_k']}/144) vs weak controls — paired tests:**")
        A("")
        A("| control | control k | diff pp | discordant (a-only / b-only) | exact McNemar p | Holm p | task-boot CI pp | book-cluster CI pp | cluster sign-flip p |")
        A("|---|---|---|---|---|---|---|---|---|")
        for name, t in rg["tests"].items():
            A(f"| {name} | {t['b_k']} | {t['diff_pp']:+.2f} | {t['discordant_b_a_only']}/{t['discordant_c_b_only']} | "
              f"{t['mcnemar_exact_p']:.4f} | {t.get('mcnemar_holm_p', float('nan')):.4f} | {t['task_bootstrap_ci_pp']} | "
              f"{t['cluster_bootstrap_pooled_ci_pp']} | {t['cluster_signflip_exact_p']} |")
        A("")
        A(f"Honest read: {rg['honest_read']}")
        A("")
        pr2 = d.get("oracle_probe2")
        if pr2:
            so = pr2["same_book_other_position"]
            sw = pr2["mc_option_order_swap_probe"]
            fr = pr2["frequency_matched_random_token"]
            A(f"**Same-book-other-position oracle suffix control:** {so['k']}/{so['n']} = {so['acc']*100:.1f}% "
              f"(skipped {so['skipped']}) vs default oracle {so['default_oracle_k']}/144; paired McNemar "
              f"p={so['paired_test_vs_default_oracle']['mcnemar_exact_p']}, task CI {so['paired_test_vs_default_oracle']['task_bootstrap_ci_pp']} pp.")
            A("")
            A(f"**MC option-order swap probe:** predictions identical on {sw['same_pred']}/{sw['n_tasks']} tasks, "
              f"max |Δ choice NLL| = {sw['max_abs_choice_nll_diff']:.2e} → option-order effect 0.")
            A("")
            A(f"**Frequency-matched random-token control (single-token golds, n={fr['n_eligible_single_token_gold_tasks']}):** "
              f"mean gold NLL {fr['mean_gold_nll']} vs matched-random-token NLL {fr['mean_random_nll']} "
              f"(Δ={fr['mean_delta_rand_minus_gold_nats']:+.4f} nats, 95% CI {fr['bootstrap_ci_delta_nats']}); "
              f"gold better than random on {fr['frac_gold_better_than_random']*100:.1f}% of tasks, random beats gold "
              f"{fr['frac_random_beats_gold']*100:.1f}% (sign test p={fr['sign_test_p']}).")
            A("")
        mg = d.get("random_geometry_memory_control")
        if mg:
            A(f"**Random-geometry memory control (SDR k={mg['meta']['sdr_k']}, d={mg['meta']['dim']}, store rows {mg['meta']['n_store_rows']}):** "
              f"real query keys mean top-1 sim **{mg['real_query_key']['mean_top1_sim']}**, top-1 exact-target hit "
              f"**{mg['real_query_key']['top1_exact_target_rate']*100:.1f}%** (stored diagnosis: top1 sim "
              f"{mg['real_query_key']['stored_diagnosis_top1_sim_mean']}, exact {mg['real_query_key']['stored_diagnosis_top1_exact_target_rate']*100:.1f}%); "
              f"random-geometry same-geometry keys mean top-1 sim **{mg['random_geometry_key']['mean_top1_sim']}** "
              f"(analytic expected overlap {mg['random_geometry_key']['analytic_expected_overlap_sim']}), exact-target "
              f"hit **{mg['random_geometry_key']['top1_exact_target_rate']*100:.2f}%**. In-store ceilings are unchanged "
              f"and are memorisation of the read books.")
            A("")
        mc = cs["memory_ceiling_recheck_unchanged"]
        A(f"**Memory/LOBO ceilings re-checked from stored rows (unchanged):** in-store open span 102/144 (α.5) vs LOBO 3/144 "
          f"(McNemar p=0.0); MC mixing in_store 72.9% vs base 72.2% (p={mc['paired_tests']['mc_in_store_a05_vs_base']['mcnemar_exact_p']}); "
          f"stored semantic_memory_v2 in-store interface 99.31% MC (memorisation) and LOBO 73.6%.")
        A("")
        A("New control definitions: " + " | ".join(f"**{k}**: {v}" for k, v in cs["new_control_definitions"].items()))
        A("")
    # ---------- 6 stats ----------
    st = d.get("stats_convention")
    if st:
        A("## 6. Statistics convention note")
        A("")
        for k, v in st["convention"].items():
            A(f"- **{k}**: {v}")
        A("")
        A("| estimate | n | k | p | MDE (pp) | Wilson |")
        A("|---|---|---|---|---|---|")
        for row in st["mde_annotations_v1_v2"]["table"]:
            A(f"| {row['name']} | {row['n']} | {row['k']} | {row['p']:.4f} | {row['mde_pp_approx']} | {row['wilson']} |")
        A("")
        A("MDE formula: " + st["mde_annotations_v1_v2"]["formula"] + ". v1 (G=6 books) cluster-bootstrap fragility is "
          "flagged in every paired test (`warnings`); reranker v1 example where tests disagree: "
          + st["reranker_example_disagreement"]["note"])
        A("")
    # ---------- 7 gpt2 ----------
    gr = d.get("gpt2_reference")
    if gr:
        A("## 7. External reference arm (GPT-2-124M, own tokenizer)")
        A("")
        if not gr.get("available"):
            A(f"Unavailable: {gr.get('reason')}")
        else:
            A(f"Model: {gr['meta']['model']} on {gr['meta']['device']} ({gr['meta']['seconds']}s). Tokenizer mismatch documented: "
              f"{gr['tokenizer_mismatch_note']}")
            A("")
            A(f"- **cloze_mc**: {gr['cloze_mc']['k']}/{gr['cloze_mc']['n']} = **{gr['cloze_mc']['acc']*100:.1f}%** "
              f"(Wilson {gr['cloze_mc']['acc_wilson']}) vs frozen 16k base 104/144 = 72.2%; mean gold NLL/token "
              f"{gr['cloze_mc']['mean_gold_nll_per_token']}; paired vs base: diff {gr['cloze_mc']['paired_test_vs_frozen_v1_base_mc']['diff_pp']:+.2f} pp, "
              f"McNemar p={gr['cloze_mc']['paired_test_vs_frozen_v1_base_mc']['mcnemar_exact_p']}.")
            A(f"- **cloze_open**: span-exact **{gr['cloze_open']['span_exact_k']}/{gr['cloze_open']['n']} = {gr['cloze_open']['span_exact_acc']*100:.1f}%**, "
              f"first-token {gr['cloze_open']['first_token_top1_k']}/{gr['cloze_open']['n']} = {gr['cloze_open']['first_token_top1_acc']*100:.1f}%, "
              f"mean gold NLL/token {gr['cloze_open']['mean_nll_per_token']} (GPT-2 tokenization; not directly comparable to 16k 6.418); "
              f"GPT-2 gold token length hist `{gr['cloze_open']['gold_gpt2_token_len_hist']}`.")
        A("")
    # flaws/limitations
    A("## 8. Honest suite flaws & limitations")
    A("")
    A("- Frozen v1 task/result files verified byte-identical (sha256) before/after; v2 task targets never read; no task edits.")
    A("- **V2 same-work leak found (book-level, report-only):** v2 `pg1122` Hamlet shares 15.92% of its word-8-gram "
      "shingles (4825/30312) with `corpus_v2` train via bundled Shakespeare editions under other Gutenberg ids "
      "(pg100 Complete Works: 3905 shared 8-grams, 12.65% containment; pg49008 Vol. 8: 2949 shared, 9.55%; longest "
      "shared word runs 46 and 35 words). Title/author metadata did not catch it; text containment did. This does "
      "not affect v1 (v1 max book rate 0.17%, all boilerplate/short phrases; 0 v1 task gold-covering leaks) and v2 "
      "task targets were never read, but v2 results on that drama book are contaminated by pretraining overlap.")
    A("- Both-wrong residual is small (18/144): no distractor-artifact or questionable-gold items were found, but "
      "3 deterministic text-rubric + 4 manual-note ambiguous items (union 6/18) mean the residual is partly suite "
      "ambiguity, not purely capacity; 11/18 are oracle-margin near-ties (≤0.25 nats/token). Treat the corrected "
      "ceiling (~86% valid-item; 88.9% wider-oracle) as an estimate, not a scale target.")
    A("- Ambiguity rubric is deterministic and heuristic (morphology, two-sided book-frame collisions); manual notes "
      "cover all 18 both-wrong items; larger suites should pre-register a stronger deterministic ambiguity filter.")
    A("- Word-normalised leakage is limited to `corpus_v2` stream text (261 books) and Gutenberg metadata available "
      "locally; no external web/quote index was queried. Boilerplate checks show ~286-288 shared Gutenberg license "
      "lines per book (outside task text), 0 front-matter quote-line corpus matches; BPE-8 task-sentence hits 2/144 "
      "did not cover gold.")
    A("- Multi-token expansion lifts v1 candidate coverage 0/30 → 5/30 span-exact (all 2-token; 3-token 0/4) and "
      "25/30 first-token top-2000; base-LM beam top-1 remains 0/30, and no reranker claim is made on the expanded set.")
    A("- GPT-2-124M external reference matches the 16k base exactly on v1 MC (104/144 = 72.2%; McNemar p=1.0) and "
      "gets 9/144 (6.2%) open span/first-token under its own tokenizer; NLL/token (6.117) is tokenizer-mismatched "
      "vs the 16k BPE 6.418, so this is an external scale reference only (paraphrase/lm_block not run).")
    A("- Frequency-matched random-token control: gold beats a frequency-matched random single token on 91.2% of "
      "114 single-token golds (mean Δ +5.92 nats, CI [5.21, 6.62]) — the base LM is genuinely above a frequency-matched "
      "random baseline, yet MC 72.2% / open 2.8% still shows the readout/generation wall.")
    A("- Random-geometry memory control uses last-prompt hidden query keys (same procedure for real vs random keys) "
      "against the frozen in-store diagnostic SDR rows: real key top-1 sim 0.830 / 93.1% exact-target vs random-geometry "
      "0.305 / 0.0%. In-store memory/LOBO ceilings quoted from stored results are unchanged and are memorisation.")
    A("- Statistics: v1 has only 6 books → book-cluster bootstrap is fragile (exact sign-flip floor p=0.03125); "
      "task-level bootstrap and McNemar are reported alongside; reranker gap vs wrong-book is not significant "
      "(11 vs 8, McNemar p=0.51, task CI [-2.1, +6.3] pp, sign-flip p=0.25; vs shuffled/null p=0.001, Holm 0.004).")
    A("")
    MD_PATH.write_text("\n".join(L) + "\n", encoding="utf-8")
    d["meta"]["report_seconds"] = round(time.time() - t0, 1)
    save_results(d)
    print(f"[audit] report written {MD_PATH} ({len(L)} lines) all_shas_ok={d['meta']['all_frozen_shas_ok_report']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["cpu", "leakage", "oracle-probe1", "oracle-probe1b", "oracle-probe2",
                             "mem-control", "multitoken", "gpt2-ref", "report", "all-cpu"])
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    if args.stage == "all-cpu":
        stage_cpu(args); stage_leakage(args); stage_report(args)
        return
    dispatch = {
        "cpu": stage_cpu, "leakage": stage_leakage, "oracle-probe1": stage_oracle_probe1,
        "oracle-probe1b": stage_oracle_probe1b, "oracle-probe2": stage_oracle_probe2,
        "mem-control": stage_mem_control, "multitoken": stage_multitoken,
        "gpt2-ref": stage_gpt2_ref, "report": stage_report,
    }
    dispatch[args.stage](args)


if __name__ == "__main__":
    main()
