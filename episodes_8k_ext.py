"""episodes_8k_ext.py — paraphrase / abstract (role-binding) / random episode variants for the
8k plastic pilot extension (card t_b6002d79).

Deterministic, pre-registered episode generator built ONLY from `corpus_v2/v2_8k/train.bin`
tokens (plus tokenizer vocabulary and pre-registered marker ids). Nothing here reads a v1/v2
book, task file, or template string; no external text or model is used.

Episode variants (all 1,024-token train.bin streams, 4 x 256 chunks, loss only in the final
chunk at masked gold positions q-1 .. q+L-2, blank sentinel id 93 `~`):
  literal     parent construction (long slot: identical gold span 300-1000 tokens earlier;
              short slot: 8-186 tokens earlier inside the final chunk)
  paraphrase  the gold word (whole word span, 1-3 tokens) is masked at q in the final chunk and
              an earlier PARAPHRASE VARIANT of the same word occurs at distance 300-1000
              (slot 0) / inside the final 256-token chunk, 8-240 tokens back (slot 1). The
              relation `para_forms(word)` = regular English inflection rules (forward+backward)
              + a fixed 59-family irregular table + case variants + a fixed 93-group synonym
              table (code constants below; no external resource). The exact gold surface is
              ABSENT from the memory/attention region before q ([q-1000, q) for slot 0,
              [q-256, q) for slot 1), so literal copy is impossible. A recorded degenerate
              literal fallback is used when a stream admits no paraphrase pair.
  abstract    role-binding: K=6 pre-registered single-token role glyphs (ROLE_IDS = '#^<$>\\')
              are bound to value spans as `glyph value \\n` written at positions spread over
              the context (random role->position permutation); the query is `glyph ~` in the
              final chunk and the gold is the value bound to that glyph. The value (whole
              word span, <=3 tokens, non-STOP) occurs exactly once in the stream, at its
              binding, so the glyph is the only key. Long slot: all bindings >= 300 tokens
              before the query (outside the 256-token context); short slot: bindings inside
              the final 256-token chunk (widened to [512, q-20] and relaxed value pool for
              junk/table streams; both recorded per episode via `wide` / `fallback`).
  random      control: literal-shaped stream, gold = a span drawn from a random other
              offset of train.bin that does NOT occur anywhere in the episode stream (no
              in-context support; targets are random train-only spans)

Pre-registered mixture (p1_mixed / p2_mixed): stratified per slot over steps — each block of
4 step indices carries {literal x2, paraphrase x1, abstract x1}, permuted with
SeedSequence([DATA_SEED_EXT, slot, 20261224]); slot 0 = long-range, slot 1 = short-range.
p1_random_episodes: every episode is `random` (same 2 x 1024-token structure and loss).
p1_literal_only = the parent p1 run (parent episodes.npz, 100 % literal).

Outputs (runs/gs8k_dev/ext/):
  episodes_ext.npz          mixed plan (136,718 episodes: variant/kind/off/q/p/L/gold/anchor/...)
  episodes_ext_random.npz   random-target control plan
  leakage_ext.json          16-token shingle audit vs the 29 held-out dev books, integrity
                            checks, variant counts, frozen v1/v2 template disjointness
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import build_gs_8k_dev as B  # noqa: E402  (tokenizer helpers, decode/encode)
import general_semantics as gs  # noqa: E402
import plastic_8k as p8  # noqa: E402

SCHEMA = "plastic_8k_episodes_ext_v1"
DATA_SEED_EXT = 20261235
EXT_ART = p8.DEV_ART / "ext"
PLAN_MIXED = EXT_ART / "episodes_ext.npz"
PLAN_RANDOM = EXT_ART / "episodes_ext_random.npz"
LEAK_EXT = EXT_ART / "leakage_ext.json"

V_LITERAL, V_PARA, V_ABSTRACT, V_RANDOM = 0, 1, 2, 3
VARIANT_NAMES = ("literal", "paraphrase", "abstract", "random")
# stratified per-slot variant multiset for the mixed plan: literal x2, paraphrase x1, abstract x1
MIX_KEEP = (V_LITERAL, V_LITERAL, V_PARA, V_ABSTRACT)
MIX_PROBS_DOC = {"literal": 0.50, "paraphrase": 0.25, "abstract": 0.25}

# pre-registered single-token role glyphs (rarest distinct punctuation single tokens in the
# 8k vocab; natural train frequency 26/55/110/139/141/145 out of 49,219,644 tokens)
ROLE_IDS = (2, 61, 27, 3, 29, 59)          # '#', '^', '<', '$', '>', '\'
K_ROLES = len(ROLE_IDS)
ROLE_STRS = ("#", "^", "<", "$", ">", "\\")
SEP_ID = p8.SEP_ID                          # '\n' (198) — parent-registered separator
SENTINEL_ID = p8.SENTINEL_ID                # '~' (93)  — parent-registered blank sentinel
AB_LONG_BACK = 300                          # long slot: every binding >= 300 tokens before q
AB_BIND_GAP = 8                             # min token gap between binding entries
AB_SHORT_BACK = 200                         # short slot: bindings within last 200 tokens (in chunk 3)
AB_TRIES = 40                               # strict tries before the relaxed (uniqueness-off) pass
AB_TRIES_RELAXED = 300
AB_SHORT_WIDE_AFTER = 20                    # short slot: tries after which the binding region widens to [512, q-20]
RANDOM_TRIES = 32

# --------------------------------------------------------------- morphology (pre-registered)
# irregular lemma families (lemma, form1, form2, ...) — small fixed English table
IRREGULAR_FAMILIES = (
    ("say", "said", "says", "saying"), ("go", "went", "goes", "going", "gone"),
    ("come", "came", "comes", "coming"), ("take", "took", "takes", "taking", "taken"),
    ("see", "saw", "sees", "seeing", "seen"), ("know", "knew", "knows", "knowing", "known"),
    ("think", "thought", "thinks", "thinking"), ("make", "made", "makes", "making"),
    ("give", "gave", "gives", "giving", "given"), ("find", "found", "finds", "finding"),
    ("tell", "told", "tells", "telling"), ("become", "became", "becomes", "becoming"),
    ("leave", "left", "leaves", "leaving"), ("feel", "felt", "feels", "feeling"),
    ("bring", "brought", "brings", "bringing"), ("begin", "began", "begins", "beginning", "begun"),
    ("keep", "kept", "keeps", "keeping"), ("hold", "held", "holds", "holding"),
    ("write", "wrote", "writes", "writing", "written"), ("stand", "stood", "stands", "standing"),
    ("hear", "heard", "hears", "hearing"), ("mean", "meant", "means", "meaning"),
    ("meet", "met", "meets", "meeting"), ("run", "ran", "runs", "running"),
    ("speak", "spoke", "speaks", "speaking", "spoken"), ("grow", "grew", "grows", "growing", "grown"),
    ("fall", "fell", "falls", "falling", "fallen"), ("send", "sent", "sends", "sending"),
    ("build", "built", "builds", "building"), ("sit", "sat", "sits", "sitting"),
    ("win", "won", "wins", "winning"), ("lose", "lost", "loses", "losing"),
    ("rise", "rose", "rises", "rising", "risen"), ("draw", "drew", "draws", "drawing", "drawn"),
    ("buy", "bought", "buys", "buying"), ("pay", "paid", "pays", "paying"),
    ("sell", "sold", "sells", "selling"), ("teach", "taught", "teaches", "teaching"),
    ("catch", "caught", "catches", "catching"), ("good", "better", "best"),
    ("bad", "worse", "worst"), ("little", "less", "least"), ("much", "more", "most"),
    ("many", "more", "most"), ("far", "farther", "further", "farthest", "furthest"),
    ("old", "older", "oldest", "elder", "eldest"), ("man", "men"), ("woman", "women"),
    ("child", "children"), ("foot", "feet"), ("tooth", "teeth"), ("goose", "geese"),
    ("mouse", "mice"), ("life", "lives"), ("wife", "wives"), ("knife", "knives"),
    ("leaf", "leaves"), ("self", "selves"), ("half", "halves"),
)
_IRREG_INV = {}
for _fam in IRREGULAR_FAMILIES:
    _s = set(_fam)
    for _w in _fam:
        _IRREG_INV.setdefault(_w, set()).update(_s - {_w})

_VOWELS = set("aeiou")

# pre-registered synonym groups (hand-written, fixed before any training/eval run). Together
# with the inflection rules above they define the paraphrase relation for `paraphrase`
# episodes and for the `recall_para` development-ruler family. No external resource is used.
SYN_GROUPS = (
    ("say", "tell", "speak", "talk", "remark", "observe"),
    ("ask", "inquire", "question", "beg"),
    ("answer", "reply", "respond"),
    ("look", "see", "gaze", "behold", "watch"),
    ("begin", "start", "commence"),
    ("end", "finish", "close", "conclude"),
    ("big", "large", "great", "huge", "vast"),
    ("small", "little", "tiny", "slight"),
    ("happy", "glad", "joyful", "cheerful", "pleased"),
    ("sad", "unhappy", "sorrowful", "gloomy"),
    ("angry", "mad", "furious", "wrathful"),
    ("quick", "fast", "rapid", "swift", "hasty"),
    ("slow", "sluggish", "gradual"),
    ("old", "ancient", "aged", "antique"),
    ("new", "fresh", "novel", "modern"),
    ("good", "fine", "excellent", "worthy"),
    ("bad", "evil", "wicked", "poor"),
    ("strong", "powerful", "sturdy", "mighty"),
    ("weak", "feeble", "frail"),
    ("rich", "wealthy", "affluent"),
    ("poor", "needy", "penniless", "destitute"),
    ("beautiful", "fair", "lovely", "pretty", "handsome"),
    ("strange", "odd", "curious", "peculiar", "queer"),
    ("quiet", "silent", "still", "calm"),
    ("loud", "noisy", "boisterous"),
    ("bright", "brilliant", "radiant", "luminous"),
    ("dark", "dim", "gloomy", "dismal"),
    ("cold", "chilly", "icy", "frosty"),
    ("warm", "hot", "heated", "sultry"),
    ("young", "youthful", "juvenile"),
    ("house", "home", "dwelling", "residence"),
    ("room", "chamber", "apartment"),
    ("road", "street", "path", "way", "lane"),
    ("town", "city", "village", "borough"),
    ("country", "land", "nation", "realm"),
    ("sea", "ocean", "deep"),
    ("wood", "forest", "grove", "timber"),
    ("ship", "boat", "vessel", "craft"),
    ("friend", "companion", "comrade", "ally"),
    ("enemy", "foe", "adversary", "opponent"),
    ("king", "monarch", "ruler", "sovereign"),
    ("war", "battle", "fight", "conflict", "combat"),
    ("love", "affection", "fondness", "devotion"),
    ("fear", "dread", "terror", "fright"),
    ("know", "understand", "comprehend", "perceive"),
    ("think", "believe", "suppose", "imagine", "fancy"),
    ("cry", "weep", "sob", "shout", "exclaim"),
    ("laugh", "smile", "chuckle", "giggle"),
    ("die", "perish", "expire"),
    ("live", "dwell", "reside", "inhabit"),
    ("give", "present", "bestow", "grant"),
    ("take", "seize", "grasp", "clutch", "catch"),
    ("get", "obtain", "gain", "acquire", "procure"),
    ("put", "place", "set", "lay"),
    ("keep", "retain", "preserve", "maintain"),
    ("find", "discover", "detect", "uncover"),
    ("show", "reveal", "display", "exhibit"),
    ("hide", "conceal", "cover", "screen"),
    ("leave", "depart", "quit", "abandon", "forsake"),
    ("arrive", "reach", "come"),
    ("return", "revert", "recur"),
    ("help", "aid", "assist", "succour"),
    ("work", "labour", "toil", "task"),
    ("rest", "repose", "sleep", "slumber"),
    ("hear", "listen", "hearken"),
    ("wish", "desire", "want", "long"),
    ("need", "require", "demand"),
    ("try", "attempt", "endeavour", "strive"),
    ("seem", "appear", "look"),
    ("become", "grow", "turn", "get"),
    ("walk", "step", "pace", "stroll", "march"),
    ("run", "hurry", "rush", "hasten", "flee"),
    ("ride", "drive", "travel", "journey"),
    ("mind", "spirit", "soul", "thought"),
    ("face", "countenance", "visage"),
    ("voice", "tone", "sound"),
    ("story", "tale", "narrative", "account"),
    ("letter", "epistle", "note", "message"),
    ("money", "gold", "coin", "cash"),
    ("clothes", "garments", "dress", "attire"),
    ("food", "meat", "fare", "nourishment"),
    ("place", "spot", "locate", "situation"),
    ("moment", "instant", "minute", "second"),
    ("often", "frequently", "oftentimes", "repeatedly"),
    ("perhaps", "maybe", "possibly", "perchance"),
    ("almost", "nearly", "wellnigh"),
    ("enough", "sufficient", "ample"),
    ("whole", "entire", "complete", "total"),
    ("true", "real", "genuine", "actual"),
    ("certain", "sure", "confident", "positive"),
    ("afraid", "frightened", "scared", "fearful"),
    ("surprised", "amazed", "astonished", "astounded"),
    ("pleased", "delighted", "contented", "satisfied"),
)
_SYN_MAP: dict = {}
for _grp in SYN_GROUPS:
    for _w in _grp:
        _SYN_MAP.setdefault(_w, set()).update(set(_grp) - {_w})


def synonyms(word: str) -> set:
    return set(_SYN_MAP.get(word.lower(), ()))


def _cons_y(w: str) -> bool:
    return len(w) >= 2 and w.endswith("y") and w[-2] not in _VOWELS


def _regular_variants(w: str) -> set:
    """Forward and backward applications of pre-registered regular English inflection rules."""
    out = set()
    if not w.isalpha() or len(w) < 3:
        return out
    # plural / 3rd-person singular
    if w.endswith(("s", "x", "z", "ch", "sh")):
        out.add(w + "es")
    if _cons_y(w):
        out.add(w[:-1] + "ies")
    if w.endswith("fe"):
        out.add(w[:-2] + "ves")
    elif w.endswith("f"):
        out.add(w[:-1] + "ves")
    out.add(w + "s")
    # past
    if w.endswith("e"):
        out.add(w + "d")
    elif _cons_y(w):
        out.add(w[:-1] + "ied")
    out.add(w + "ed")
    # progressive
    if w.endswith("e") and not w.endswith("ee"):
        out.add(w[:-1] + "ing")
    out.add(w + "ing")
    # comparative / superlative
    if w.endswith("e"):
        out.add(w + "r")
        out.add(w + "st")
    elif _cons_y(w):
        out.add(w[:-1] + "ier")
        out.add(w[:-1] + "iest")
    out.add(w + "er")
    out.add(w + "est")
    # adverb
    if _cons_y(w):
        out.add(w[:-1] + "ily")
    out.add(w + "ly")
    # backward: strip inflections to a candidate base
    if w.endswith("ies") and len(w) > 4:
        out.add(w[:-3] + "y")
    if w.endswith("es") and len(w) > 4:
        out.add(w[:-2])
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        out.add(w[:-1])
    if w.endswith("ied") and len(w) > 4:
        out.add(w[:-3] + "y")
    if w.endswith("ed") and len(w) > 4:
        out.add(w[:-2])
        out.add(w[:-1])
    if w.endswith("ing") and len(w) > 5:
        out.add(w[:-3])
        out.add(w[:-3] + "e")
    if w.endswith("est") and len(w) > 5:
        out.add(w[:-3])
        out.add(w[:-2])
    if w.endswith("er") and len(w) > 4:
        out.add(w[:-2])
        out.add(w[:-1])
    if w.endswith("ily") and len(w) > 5:
        out.add(w[:-3] + "y")
    if w.endswith("ly") and len(w) > 4:
        out.add(w[:-2])
    return {v for v in out if v.isascii() and v.isalpha() and 3 <= len(v) <= 20}


_FORMS_CACHE: dict = {}


def morph_forms(word: str) -> list:
    """Pre-registered morphological / orthographic variant word forms of `word` (lowercase).

    Includes regular inflection forward+backward, the irregular table, and case variants
    (lowercase base + capitalised form of every variant). Deterministically sorted.
    """
    key = word
    if key in _FORMS_CACHE:
        return _FORMS_CACHE[key]
    base = word.lower()
    forms = set()
    forms |= _regular_variants(base)
    forms |= _IRREG_INV.get(base, set())
    forms.discard(base)
    if base:
        forms.add(base)                      # case variant (Whale <-> whale)
    forms = {v for v in forms if v.isascii() and v.isalpha() and 3 <= len(v) <= 20}
    # surface strings: lowercase and Capitalised for every form, plus original casing
    surf = set()
    for v in forms:
        surf.add(v)
        surf.add(v.capitalize())
    _FORMS_CACHE[key] = sorted(surf)
    return _FORMS_CACHE[key]


_PARA_FORMS_CACHE: dict = {}


def para_forms(word: str) -> list:
    """Full paraphrase relation: morphological/orthographic variants + pre-registered synonyms."""
    key = word
    if key in _PARA_FORMS_CACHE:
        return _PARA_FORMS_CACHE[key]
    surf = set(morph_forms(word))
    for s in synonyms(word):
        surf.add(s)
        surf.add(s.capitalize())
    surf.discard(word)
    out = sorted(surf)
    _PARA_FORMS_CACHE[key] = out
    return out


_ENC_CACHE: dict = {}


def encoded_form(surface: str):
    """Token ids of ' ' + surface (leading-space word form), cached; None if > 4 tokens."""
    if surface in _ENC_CACHE:
        return _ENC_CACHE[surface]
    ids = tuple(int(x) for x in B.encode(" " + surface))
    out = ids if 1 <= len(ids) <= 4 else None
    _ENC_CACHE[surface] = out
    return out


def para_candidates(word: str, gold_ids):
    """Candidate anchor token spans for gold word `word`; excludes the gold token span itself."""
    gold_t = tuple(int(x) for x in gold_ids)
    out = []
    for s in para_forms(word):
        ids = encoded_form(s)
        if ids is None or ids == gold_t:
            continue
        out.append((ids, s))
    # deterministic order: shorter spans first, then token ids
    out.sort(key=lambda t: (len(t[0]), t[0]))
    seen = set()
    uniq = []
    for ids, s in out:
        if ids in seen:
            continue
        seen.add(ids)
        uniq.append((ids, s))
    return uniq


# ---------------------------------------------------------------------- word table
_TOK_STR = None


def tok_str(i: int) -> str:
    global _TOK_STR
    if _TOK_STR is None:
        _TOK_STR = [B.decode([j]) for j in range(p8.VOCAB)]
    return _TOK_STR[i]


WORD_START_RE = re.compile(r"^ [A-Za-z]")


def stream_words(mm, off: int, n: int = None) -> dict:
    """One pass over a stream: {pos: (surface ' word', token_len)} for whole alpha words (<=3 tok)."""
    n = p8.EP_LEN if n is None else int(n)
    strs = [tok_str(int(t)) for t in np.asarray(mm[off:off + n], dtype=np.int64)]
    words = {}
    for p in range(n - 4):
        s = strs[p]
        if len(s) < 3 or not WORD_START_RE.match(s):
            continue
        for L in (1, 2, 3):
            joined = "".join(strs[p:p + L])
            if not WORD_SPAN_RE.match(joined):
                continue
            nxt = strs[p + L]
            if nxt[:1].isalpha() or nxt[:1] in ("'", "-"):
                continue
            words[p] = (joined, L)
            break
    return words


def words_by_surface(words: dict) -> dict:
    d = {}
    for p, (s, L) in words.items():
        d.setdefault(s, []).append(p)
    for s in d:
        d[s].sort()
    return d


PARA_MAX_TRIES = 300
PARA_L_PROBS = (0.5, 0.3, 0.2)   # parent gold-length prior (literal slot); paraphrase uses natural word length
PARA_SHORT_BAND = (8, 240)        # short slot: any anchor inside the final 256-token chunk


def _para_pass(mm, off, words, by_surf, order, want_long, lo, hi, absent_back, strict_768=True):
    for q in order[:PARA_MAX_TRIES]:
        s, L = words[q]
        word = s[1:]
        if word.lower() in gs.STOP:
            continue
        g = [int(x) for x in mm[off + q: off + q + L]]
        if SENTINEL_ID in g:
            continue
        # literal copy must be impossible: exact gold token span absent from memory/attention region
        low_absent = max(0, q - absent_back)
        if any(low_absent <= p2 < q for p2 in by_surf.get(s, [])):
            continue
        if occurs_in(mm, off, low_absent, q, g):
            continue
        cands = para_candidates(word, g)
        p_lo, p_hi = max(0, q - hi), q - lo - 1
        best_p, best_c, best_s = -1, None, None
        for cand, cs in cands:
            for p in by_surf.get(" " + cs, []):
                if p < p_lo or p > p_hi or p + len(cand) > q:
                    continue
                if p in words and words[p][0] == " " + cs:
                    if any(int(mm[off + p + i]) != int(cand[i]) for i in range(len(cand))):
                        continue
                    if best_p < 0 or p < best_p:
                        best_p, best_c, best_s = int(p), list(cand), " " + cs
                    break
        if best_p < 0:
            continue
        if not want_long and strict_768 and best_p < 768:
            continue
        if not (lo <= q - best_p <= hi):
            continue
        if len(best_c) > 3:
            continue
        anchor = (best_c + [0, 0, 0])[:3]
        return {"p": best_p, "q": q, "L": L, "gold": g, "anchor": [int(x) for x in anchor],
                "aL": len(best_c), "focus": best_p, "fallback": False,
                "extra": {"rule": "para_variant", "gold_word": word, "support_word": best_s,
                          "band_lo": int(lo), "band_hi": int(hi)}}
    return None


def gen_paraphrase(mm, off, slot, rng, sh):
    """Gold span at q; earlier span is a paraphrase variant (morphological / orthographic /
    pre-registered synonym) of it; the exact gold surface is absent from the memory/attention
    region, so literal copy is impossible."""
    want_long = (slot == 0)
    lo, hi = p8.LONG_DIST if want_long else PARA_SHORT_BAND
    # region in which a literal copy of the gold would be available to the model
    # (long slot: the whole 1000-token memory band; short slot: the 256-token attention window)
    absent_back = p8.LONG_DIST[1] if want_long else p8.CTX
    if not stream_clean(sh, mm, off):
        return None
    words = stream_words(mm, off)
    by_surf = words_by_surface(words)
    cand_qs = [p for p, (s, L) in sorted(words.items())
               if p >= p8.EP_Q_MIN + 1 and p + L <= p8.EP_LEN - 1]
    if not cand_qs:
        order = []
    else:
        order = [cand_qs[int(i)] for i in rng.permutation(len(cand_qs))]
    # pass 1: registered band; pass 2: widened band (long: any position >= 300 back;
    # short: any position in the final chunk >= 8 back)
    if order:
        for plo, phi in ((lo, hi), (lo, (p8.EP_LEN - 1) if want_long else PARA_SHORT_BAND[1])):
            r = _para_pass(mm, off, words, by_surf, order, want_long, plo, phi, absent_back)
            if r is not None:
                return r
    # deterministic degenerate fallback (recorded): literal exact-copy episode, variant stays paraphrase
    r = gen_literal(mm, off, slot, np.random.default_rng(np.random.SeedSequence(
        [DATA_SEED_EXT, int(off) % 1000003, slot, 7])), sh)
    if r is None:
        return None
    r["fallback"] = True
    r["extra"] = {**r.get("extra", {}), "rule": "literal_fallback_degenerate"}
    return r


# ---------------------------------------------------------------------- stream helpers
def stream_clean(sh, mm, off) -> bool:
    arr = np.asarray(mm[int(off):int(off) + p8.EP_LEN], dtype=np.uint64)
    return not p8._has_hit(sh, p8.window_hashes(arr, p8.SHINGLE_K))


def next_tok_ok(mm, abs_pos: int) -> bool:
    nxt = B.decode([int(mm[int(abs_pos)])])
    return not (nxt[:1].isalpha() or nxt[:1] in ("'", "-"))


WORD_SPAN_RE = re.compile(r"^ ([A-Za-z][A-Za-z'\-]{2,})$")

_WORD_LEN_CACHE: dict = {}


def word_span_len(mm, abs_pos: int, L: int) -> bool:
    """True iff tokens [abs_pos, abs_pos+L) decode to exactly ' <word>' (>=3 letters)."""
    s = B.decode([int(x) for x in mm[int(abs_pos):int(abs_pos) + L]])
    return bool(WORD_SPAN_RE.match(s))


def find_span_at(mm, off: int, p_lo: int, p_hi: int, q: int, cand) -> int:
    """Earliest p in [p_lo, p_hi] (relative to off) with span == cand, p+L <= q, boundary ok."""
    La = len(cand)
    if p_hi < p_lo:
        return -1
    seg = np.asarray(mm[off + p_lo: off + p_hi + 1], dtype=np.int64)
    hits = np.flatnonzero(seg == int(cand[0]))
    if len(hits) == 0:
        return -1
    for h in hits:
        p = p_lo + int(h)
        if p + La > q:
            break
        ok = True
        for i, c in enumerate(cand):
            if int(mm[off + p + i]) != int(c):
                ok = False
                break
        if ok and next_tok_ok(mm, off + p + La):
            return int(p)
    return -1


def occurs_in(mm, off: int, lo: int, hi: int, span) -> bool:
    """True if `span` occurs at any (possibly overlapping) offset in [lo, hi) of the stream."""
    L = len(span)
    if hi - lo < L:
        return False
    seg = np.asarray(mm[off + lo: off + hi], dtype=np.int64)
    hits = np.flatnonzero(seg == int(span[0]))
    for h in hits:
        i = int(h)
        if i + L > hi - lo:
            continue
        if all(int(seg[i + j]) == int(span[j]) for j in range(L)):
            return True
    return False


# ------------------------------------------------------------------------- generators
def gen_literal(mm, off, slot, rng, sh):
    """Exact parent literal episode construction (identical rng consumption to plastic_8k)."""
    want_long = (slot == 0)
    L_PROBS = (0.5, 0.3, 0.2)
    for tries in range(1, p8.EP_FALLBACK_MAX_TRIES + 1):
        L = 1 if tries == p8.EP_FALLBACK_MAX_TRIES else int(rng.choice([1, 2, 3], p=L_PROBS))
        q = int(rng.integers(p8.EP_Q_MIN, p8.EP_LEN - L))
        g = [int(x) for x in mm[off + q: off + q + L]]
        if SENTINEL_ID in g:
            continue
        if want_long:
            p = p8._find_earlier_occurrence(mm, off, q, p8.LONG_DIST[0], p8.LONG_DIST[1], L, g)
            if p < 0:
                continue
        else:
            p = p8._find_earlier_occurrence(mm, off, q, p8.SHORT_DIST[0], p8.SHORT_DIST[1], L, g)
            if p < 0 or p < 768:
                continue
        if not stream_clean(sh, mm, off):
            continue
        return {"p": p, "q": q, "L": L, "gold": g, "anchor": [0, 0, 0], "aL": 0,
                "focus": p, "fallback": False, "extra": {"rule": "literal_exact"}}
    # deterministic fallback (same as parent): short-range L=1 anywhere earlier in final chunk
    for q in range(900, 1020):
        g0 = int(mm[off + q])
        if g0 == SENTINEL_ID:
            continue
        for p in range(770, q - 4):
            if int(mm[off + p]) == g0:
                return {"p": p, "q": q, "L": 1, "gold": [g0], "anchor": [0, 0, 0], "aL": 0,
                        "focus": p, "fallback": True, "extra": {"rule": "literal_fallback"}}
    return None


def gen_random(mm, off, slot, rng, sh, n_train):
    """Control: literal-shaped stream, gold = random train-only span absent from the stream."""
    L_PROBS = (0.5, 0.3, 0.2)
    for tries in range(1, RANDOM_TRIES + 1):
        L = 1 if tries == RANDOM_TRIES else int(rng.choice([1, 2, 3], p=L_PROBS))
        q = int(rng.integers(p8.EP_Q_MIN, p8.EP_LEN - L))
        goff = int(rng.integers(0, n_train - 8))
        g = [int(x) for x in mm[goff: goff + L]]
        if SENTINEL_ID in g:
            continue
        if not stream_clean(sh, mm, off):
            continue
        if occurs_in(mm, off, 0, p8.EP_LEN, g):
            continue
        return {"p": -1, "q": q, "L": L, "gold": g, "anchor": [0, 0, 0], "aL": 0,
                "focus": -1, "fallback": False, "extra": {"rule": "random_train_span", "gold_off": goff}}
    return None


def _pick_value(mm, off, stream_nat, b, strict):
    """Value bound at position b: natural token span starting at b+1 (<=3 tokens).

    strict=True  : whole alpha word (<=3 tokens), non-STOP, occurs exactly once in the
                   natural stream (so the role glyph is the only key that identifies it).
    strict=False : relaxed fallback pool for junk/table streams — any space-led token span
                   (1-3 tokens, <=12 chars, non-STOP) that ends at a token boundary; the
                   span may occur more than once (recorded as plan['fallback']).
    Returns (L, tokens) or None.
    """
    v = b + 1
    Li, ok = 0, False
    if strict:
        for L in (1, 2, 3):
            if v + L + 1 > p8.EP_LEN:
                break
            if word_span_len(mm, off + v, L) and next_tok_ok(mm, off + v + L):
                Li, ok = L, True
                break
    else:
        for L in (1, 2, 3):
            if v + L + 1 > p8.EP_LEN:
                break
            s = B.decode([int(x) for x in mm[off + v: off + v + L]])
            body = s[1:] if s.startswith(" ") else ""
            if not body or len(body) > 12 or not body[0].isalnum():
                continue
            if not next_tok_ok(mm, off + v + L):
                continue
            if body.strip().lower() in gs.STOP:
                continue
            Li, ok = L, True
            break
    if not ok:
        return None
    val = [int(x) for x in mm[off + v: off + v + Li]]
    if SENTINEL_ID in val or SEP_ID in val or any(int(x) in ROLE_IDS for x in val):
        return None
    if strict and B.decode(val).strip().lower() in gs.STOP:
        return None
    if strict:
        hits = np.flatnonzero(stream_nat == val[0])
        n_hit = 0
        for h0 in hits:
            i0 = int(h0)
            if i0 + Li <= p8.EP_LEN and stream_nat[i0:i0 + Li].tolist() == val:
                n_hit += 1
        if n_hit != 1:
            return None
    return Li, val


def gen_abstract(mm, off, slot, rng, sh):
    """Role-binding episode: K role glyph -> value bindings in the context, query `role ~`."""
    want_long = (slot == 0)
    stream_nat = np.asarray(mm[off:off + p8.EP_LEN], dtype=np.int64)
    nat_counts = [int(np.count_nonzero(stream_nat == ROLE_IDS[r])) for r in range(K_ROLES)]
    if not stream_clean(sh, mm, off):
        return None
    for tries in range(1, AB_TRIES_RELAXED + 1):
        strict = tries <= AB_TRIES
        wide = False
        if want_long:
            q = int(rng.integers(p8.EP_Q_MIN, p8.EP_LEN - 3))
            lo, hi = 16, q - AB_LONG_BACK
        else:
            q = int(rng.integers(840, p8.EP_LEN - 3))
            if tries <= AB_TRIES + AB_SHORT_WIDE_AFTER:
                lo, hi = max(772, q - AB_SHORT_BACK), q - 20
            else:
                # final-chunk junk runs (e.g. Gutenberg front matter) can leave too few valid
                # value words in the last chunk: extend the short binding region back to 512
                lo, hi = max(512, q - 500), q - 20
                wide = True
        if hi - lo < K_ROLES * 10:
            continue
        width = (hi - lo) / K_ROLES
        pos = []
        cursor = lo - AB_BIND_GAP
        ok = True
        for i in range(K_ROLES):
            a = lo + int(i * width) + 1
            b_end = lo + int((i + 1) * width) - 5
            if b_end <= a:
                ok = False
                break
            start = int(rng.integers(a, b_end))
            low = max(a, cursor + AB_BIND_GAP)
            cand_order = list(range(max(start, low), b_end)) + list(range(low, min(start, b_end)))
            found = None
            for b in cand_order:
                pv = _pick_value(mm, off, stream_nat, b, strict)
                if pv is not None:
                    found = (b, pv)
                    break
            if found is None:
                ok = False
                break
            pos.append(found)
            cursor = found[0]
        if not ok:
            continue
        perm = [int(x) for x in rng.permutation(K_ROLES)]     # role assigned to each sorted pos
        bpos = [-1] * K_ROLES
        blen = [0] * K_ROLES
        bval = [None] * K_ROLES
        for j, (b, (Li, val)) in enumerate(pos):
            r = perm[j]
            bpos[r], blen[r], bval[r] = b, Li, val
        vals = [tuple(v) for v in bval]
        if len(set(vals)) != K_ROLES:
            continue
        # target role and query mask
        tgt = int(rng.integers(0, K_ROLES))
        gold = bval[tgt]
        L = len(gold)
        if q + L > p8.EP_LEN:
            continue
        # build stream with bindings + query, verify integrity
        x = stream_nat.copy()
        for r in range(K_ROLES):
            b = bpos[r]
            x[b] = ROLE_IDS[r]
            x[b + 1 + blen[r]] = SEP_ID
        # binding values must survive the overwrite
        if any(x[bpos[r] + 1: bpos[r] + 1 + blen[r]].tolist() != bval[r] for r in range(K_ROLES)):
            continue
        # no role glyph / sep clobbering: query region must not overlap bindings
        if bpos[tgt] + 1 + blen[tgt] >= q - 1:
            continue
        x[q - 1] = ROLE_IDS[tgt]
        x[q: q + L] = SENTINEL_ID
        # the target value must occur exactly once in the stream (at its binding)
        cand_pos = np.flatnonzero(x == gold[0])
        n_occ = 0
        for h in cand_pos:
            i = int(h)
            if i + L <= p8.EP_LEN and x[i:i + L].tolist() == gold:
                n_occ += 1
        if strict and n_occ != 1:
            continue
        uvals, ucnts = np.unique(x, return_counts=True)
        cmap = {int(k): int(c) for k, c in zip(uvals, ucnts)}
        # each role glyph: natural occurrences (if any) + once at its binding
        # + once at the query for the target role
        if any(cmap.get(ROLE_IDS[r], 0) != nat_counts[r] + 1 + (1 if r == tgt else 0)
               for r in range(K_ROLES)):
            continue
        return {"p": -1, "q": q, "L": L, "gold": gold, "anchor": [0, 0, 0], "aL": 0,
                "focus": bpos[tgt], "bpos": bpos, "blen": blen, "role": tgt,
                "fallback": bool(tries > AB_TRIES or wide),
                "wide": wide,
                "extra": {"rule": "role_binding", "bind_positions": bpos,
                          "target_binding_pos": bpos[tgt], "wide_region": bool(wide)}}
    return None


# ---------------------------------------------------------------------- plan builders
def _stratified_variants(n_steps: int, slot: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([DATA_SEED_EXT, slot, 20261224]))
    base = np.array(list(MIX_KEEP) * (n_steps // len(MIX_KEEP)) + list(MIX_KEEP[: n_steps % len(MIX_KEEP)]),
                    dtype=np.int8)
    return base[rng.permutation(n_steps)]


def _alloc(n_ep: int):
    return {
        "variant": np.zeros(n_ep, dtype=np.int8),
        "kind": np.zeros(n_ep, dtype=np.int8),
        "off": np.zeros(n_ep, dtype=np.int32),
        "q": np.zeros(n_ep, dtype=np.int16),
        "p": np.full(n_ep, -1, dtype=np.int16),
        "L": np.zeros(n_ep, dtype=np.int8),
        "gold": np.zeros((n_ep, 3), dtype=np.int16),
        "anchor": np.zeros((n_ep, 3), dtype=np.int16),
        "aL": np.zeros(n_ep, dtype=np.int8),
        "focus": np.full(n_ep, -1, dtype=np.int16),
        "role": np.full(n_ep, -1, dtype=np.int8),
        "bpos": np.full((n_ep, K_ROLES), -1, dtype=np.int16),
        "blen": np.zeros((n_ep, K_ROLES), dtype=np.int8),
        "fallback": np.zeros(n_ep, dtype=bool),
        "wide": np.zeros(n_ep, dtype=bool),
    }


def build_plan(mode: str = "mixed"):
    """mode: 'mixed' (literal/paraphrase/abstract mixture) or 'random' (all random control)."""
    if mode not in ("mixed", "random"):
        raise ValueError(mode)
    EXT_ART.mkdir(parents=True, exist_ok=True)
    win = p8.load_windows()
    n_steps = int(win["steps"])
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    n_train = int(len(mm))
    sh = p8.heldout_shingles()
    n_ep = n_steps * p8.EP_SLOTS
    plan = _alloc(n_ep)
    t0 = time.time()
    n_emergency = 0
    if mode == "mixed":
        strat = [_stratified_variants(n_steps, slot) for slot in range(p8.EP_SLOTS)]
    for s in range(n_steps):
        for slot in range(p8.EP_SLOTS):
            idx = s * p8.EP_SLOTS + slot
            off = int(win["steps_data"][s][p8.NTP_SLOTS + slot][0])
            if mode == "mixed":
                v = int(strat[slot][s])
                rng = np.random.default_rng(np.random.SeedSequence([DATA_SEED_EXT, s, slot, DATA_SEED_EXT]))
            else:
                v = V_RANDOM
                rng = np.random.default_rng(np.random.SeedSequence([DATA_SEED_EXT, s, slot, DATA_SEED_EXT + 1]))
            if v == V_LITERAL:
                res = gen_literal(mm, off, slot, rng, sh)
            elif v == V_PARA:
                res = gen_paraphrase(mm, off, slot, rng, sh)
            elif v == V_ABSTRACT:
                res = gen_abstract(mm, off, slot, rng, sh)
            else:
                res = gen_random(mm, off, slot, rng, sh, n_train)
            if res is None:
                # emergency deterministic fallback (expected 0 occurrences; counted in meta
                # n_emergency_fallback): literal episode, variant recorded as literal
                fb_rng = np.random.default_rng(np.random.SeedSequence([DATA_SEED_EXT, s, slot, 99991]))
                res = gen_literal(mm, off, slot, fb_rng, sh)
                if res is None:
                    raise RuntimeError(f"episode construction failed mode={mode} step={s} slot={slot} "
                                       f"variant={VARIANT_NAMES[v]}")
                res["fallback"] = True
                v = V_LITERAL
                n_emergency += 1
            plan["variant"][idx] = v
            plan["kind"][idx] = slot
            plan["off"][idx] = off
            plan["q"][idx] = res["q"]
            plan["p"][idx] = res["p"]
            plan["L"][idx] = res["L"]
            plan["gold"][idx, :res["L"]] = res["gold"]
            plan["anchor"][idx, :res["aL"]] = res["anchor"][:res["aL"]]
            plan["aL"][idx] = res["aL"]
            plan["focus"][idx] = res["focus"]
            plan["fallback"][idx] = bool(res["fallback"])
            plan["wide"][idx] = bool(res.get("wide", False))
            if "bpos" in res:
                plan["role"][idx] = res["role"]
                plan["bpos"][idx] = res["bpos"]
                plan["blen"][idx] = res["blen"]
        if (s + 1) % 5000 == 0:
            print(f"[p8ext] {mode} plan {s+1}/{n_steps} ({time.time()-t0:.0f}s)", flush=True)
    vc = {VARIANT_NAMES[v]: int((plan["variant"] == v).sum()) for v in range(4)}
    meta = {
        "schema": SCHEMA, "mode": mode, "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": DATA_SEED_EXT, "parent_data_seed": p8.DATA_SEED, "steps": n_steps,
        "ep_slots": p8.EP_SLOTS, "n_episodes": int(n_ep), "variant_counts": vc,
        "variant_names": list(VARIANT_NAMES), "kind_counts": {"long": int((plan["kind"] == 0).sum()),
                                                              "short": int((plan["kind"] == 1).sum())},
        "n_fallback": int(plan["fallback"].sum()),
        "n_fallback_by_variant": {VARIANT_NAMES[v]: int(((plan["variant"] == v) & plan["fallback"]).sum())
                                  for v in range(4)},
        "n_wide_region_abstract": int(((plan["variant"] == V_ABSTRACT) & plan["wide"]).sum()),
        "n_emergency_fallback": int(n_emergency),
        "n_long_by_variant": {VARIANT_NAMES[v]: int(((plan["variant"] == v) & (plan["kind"] == 0)).sum())
                              for v in range(4)},
        "n_short_by_variant": {VARIANT_NAMES[v]: int(((plan["variant"] == v) & (plan["kind"] == 1)).sum())
                               for v in range(4)},
        "mix_probs_doc": MIX_PROBS_DOC, "mix_keep": list(MIX_KEEP),
        "role_ids": list(ROLE_IDS), "role_strs": list(ROLE_STRS), "k_roles": K_ROLES,
        "sep_id": SEP_ID, "sentinel_id": SENTINEL_ID, "ep_len": p8.EP_LEN, "ep_chunks": p8.EP_CHUNKS,
        "long_dist": list(p8.LONG_DIST), "short_dist": list(p8.SHORT_DIST), "q_min": p8.EP_Q_MIN,
        "ab_long_back": AB_LONG_BACK, "ab_bind_gap": AB_BIND_GAP, "ab_short_back": AB_SHORT_BACK,
        "n_irregular_families": len(IRREGULAR_FAMILIES),
        "windows_sha256": p8.sha_or_none(p8.WINDOWS_PATH), "train_bin_sha256": p8.sha_or_none(p8.TRAIN_BIN),
        "parent_episodes_sha256": p8.sha_or_none(p8.EPISODES_PATH),
        "note": "built only from corpus_v2/v2_8k/train.bin tokens; no v1/v2 book, task or template used",
    }
    out = PLAN_MIXED if mode == "mixed" else PLAN_RANDOM
    payload = dict(plan)
    payload["meta"] = json.dumps(meta)
    np.savez(out, **payload)
    print(f"[p8ext] wrote {out.name} variants={vc} fallback={int(plan['fallback'].sum())} "
          f"({time.time()-t0:.0f}s)", flush=True)
    return meta


def load_plan(path=None):
    path = Path(path) if path is not None else PLAN_MIXED
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run `episodes_8k_ext.py episodes`")
    d = np.load(path, allow_pickle=False)
    plan = {k: d[k] for k in d.files if k != "meta"}
    plan["meta"] = json.loads(str(d["meta"]))
    return plan


def make_stream_ext(mm, plan, idx):
    """Materialize one extension episode -> (x int64 (1024,), loss_pos, gold, kind)."""
    v = int(plan["variant"][idx])
    off = int(plan["off"][idx])
    q = int(plan["q"][idx])
    L = int(plan["L"][idx])
    gold = [int(x) for x in plan["gold"][idx][:L]]
    x = np.asarray(mm[off:off + p8.EP_LEN], dtype=np.int64).copy()
    if v == V_ABSTRACT:
        bpos = plan["bpos"][idx]
        blen = plan["blen"][idx]
        for r in range(K_ROLES):
            b = int(bpos[r])
            x[b] = ROLE_IDS[r]
            x[b + 1 + int(blen[r])] = SEP_ID
        x[q - 1] = ROLE_IDS[int(plan["role"][idx])]
        x[q:q + L] = SENTINEL_ID
    else:
        x[q:q + L] = SENTINEL_ID
    loss_pos = [q + i - 1 for i in range(L)]
    return x, loss_pos, gold, v


def episodes_for_step(mm, plan, step):
    return [make_stream_ext(mm, plan, step * p8.EP_SLOTS + slot) for slot in range(p8.EP_SLOTS)]


# ------------------------------------------------------------------------ leakage audit
def frozen_template_markers() -> dict:
    """Frozen v1/v2 question template strings (read-only constants from general_semantics_v2)."""
    import general_semantics_v2 as gs2
    tpls = dict(gs2.V1_TEMPLATES)
    tpls.update(gs2.TEMPLATES)
    return tpls


def template_disjoint_check() -> dict:
    """Check the ext construction introduces no frozen-suite template string / marker clash."""
    tpls = frozen_template_markers()
    joined = "\n".join(t.replace("{prefix}", " ") for t in tpls.values())
    tpl_tok = B.encode(joined)
    role_in_tpl = {int(r): int(tpl_tok.count(int(r))) for r in ROLE_IDS}
    out = {
        "frozen_template_labels": sorted(tpls.keys()),
        "n_frozen_templates": len(tpls),
        "ext_template_strings": [],
        "ext_marker_token_ids": {"role_ids": list(ROLE_IDS), "sep_id": SEP_ID, "sentinel_id": SENTINEL_ID},
        "role_ids_occurring_in_frozen_templates": role_in_tpl,
        "role_ids_total_in_frozen_templates": int(sum(role_in_tpl.values())),
        "note": ("the ext generator uses NO natural-language template string: literal/paraphrase/random "
                 "episodes are raw train.bin spans and abstract episodes add only the pre-registered "
                 "single-token role glyphs + newline separator, none of which occur in any frozen v1/v2 "
                 "template; the v2 task file was never opened"),
    }
    if out["role_ids_total_in_frozen_templates"] != 0:
        raise RuntimeError(f"role glyph occurs in a frozen template: {role_in_tpl}")
    return out


def leakage_ext_cmd(args=None):
    """Audit every ext episode stream: 16-token shingle vs 29 dev books, boundary + integrity."""
    EXT_ART.mkdir(parents=True, exist_ok=True)
    win = p8.load_windows()
    sh = p8.heldout_shingles()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    _, boundaries = p8.load_boundaries()
    bmap = {int(b["book_id"]): (int(b["tok_start"]), int(b["tok_end"])) for b in boundaries}
    t0 = time.time()
    res = {"schema": "plastic_8k_leakage_ext_v1",
           "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "shingle_k": p8.SHINGLE_K, "plans": {}}
    for mode, path in (("mixed", PLAN_MIXED), ("random", PLAN_RANDOM)):
        plan = load_plan(path)
        n = int(len(plan["off"]))
        hits = 0
        bad_anchor = 0
        bad_gold = 0
        bad_int = 0
        degen = [0, 0]
        for i in range(n):
            off = int(plan["off"][i])
            x, lpos, gold, v = make_stream_ext(mm, plan, i)
            if p8._has_hit(sh, p8.window_hashes(x.astype(np.uint64), p8.SHINGLE_K)):
                hits += 1
            # integrity: gold must equal the tokens at the scored positions' predictions
            L = int(plan["L"][i])
            q = int(plan["q"][i])
            if len(lpos) != L or gold != [int(t) for t in plan["gold"][i][:L]]:
                bad_int += 1
            if v == V_ABSTRACT:
                # query marker at q-1, sentinel at q..q+L-1, sentinel not in gold
                if int(x[q - 1]) != ROLE_IDS[int(plan["role"][i])]:
                    bad_int += 1
                if any(int(x[q + j]) != SENTINEL_ID for j in range(L)):
                    bad_int += 1
                # gold occurs exactly once, at its binding
                b = int(plan["bpos"][i][int(plan["role"][i])])
                if x[b + 1: b + 1 + L].tolist() != gold:
                    bad_gold += 1
                n_occ = 0
                for h in np.flatnonzero(x == gold[0]):
                    j = int(h)
                    if j + L <= p8.EP_LEN and x[j:j + L].tolist() == gold:
                        n_occ += 1
                if n_occ != 1 and not bool(plan["fallback"][i]):
                    bad_gold += 1
                nat = [int(np.count_nonzero(np.asarray(mm[off:off + p8.EP_LEN], dtype=np.int64) == ROLE_IDS[r]))
                       for r in range(K_ROLES)]
                for r in range(K_ROLES):
                    want_c = nat[r] + 1 + (1 if r == int(plan["role"][i]) else 0)
                    if int(np.count_nonzero(x == ROLE_IDS[r])) != want_c:
                        bad_int += 1
                for r in range(K_ROLES):
                    bb = int(plan["bpos"][i][r])
                    bb_len = int(plan["blen"][i][r])
                    if int(x[bb]) != ROLE_IDS[r] or int(x[bb + 1 + bb_len]) != SEP_ID:
                        bad_int += 1
                    if int(plan["kind"][i]) == 0 and q - bb < AB_LONG_BACK:
                        bad_anchor += 1
                    if int(plan["kind"][i]) == 1:
                        min_bb = 512 if bool(plan["wide"][i]) else 768
                        if bb < min_bb or q - bb > 500:
                            bad_anchor += 1
            elif v in (V_LITERAL, V_PARA):
                p = int(plan["p"][i])
                aL = int(plan["aL"][i])
                kind = int(plan["kind"][i])
                is_real_para = bool(v == V_PARA and not plan["fallback"][i])
                if is_real_para:
                    anchor = [int(t) for t in plan["anchor"][i][:aL]]
                    if x[p: p + aL].tolist() != anchor or anchor == gold:
                        bad_anchor += 1
                    if any(int(x[q + j]) != SENTINEL_ID for j in range(L)):
                        bad_int += 1
                    # literal copy must be impossible: exact gold absent from memory/attention region
                    ab = p8.LONG_DIST[1] if kind == 0 else p8.CTX
                    if occurs_in(x, 0, max(0, q - ab), q, gold):
                        bad_anchor += 1
                    if kind == 0 and q - p < p8.LONG_DIST[0]:
                        bad_anchor += 1
                    if kind == 1 and not (p >= 768 and p8.SHORT_DIST[0] <= q - p <= PARA_SHORT_BAND[1]):
                        bad_anchor += 1
                else:
                    # literal episode, or degenerate (literal-fallback) paraphrase episode
                    if x[p: p + L].tolist() != gold:
                        bad_anchor += 1
                    if v == V_PARA:
                        if not plan["fallback"][i]:
                            bad_int += 1
                        degen[kind] += 1
            else:  # random: gold must be absent from the stream
                if occurs_in(x, 0, 0, p8.EP_LEN, gold):
                    bad_gold += 1
            if SENTINEL_ID in gold:
                bad_gold += 1
            if (i + 1) % 20000 == 0:
                print(f"[p8ext-leak] {mode} {i+1}/{n} hits={hits} ({time.time()-t0:.0f}s)", flush=True)
        # boundary containment: every anchor offset inside its train book
        viol = 0
        for s_idx, step in enumerate(win["steps_data"]):
            for slot in range(p8.EP_SLOTS):
                off = int(step[p8.NTP_SLOTS + slot][0])
                bid = int(step[p8.NTP_SLOTS + slot][1])
                lo, hi = bmap[bid]
                if off < lo or off + p8.EP_LEN > hi:
                    viol += 1
        rec = {"n_streams_checked": n, "n_streams_with_heldout_shingle": int(hits),
               "n_anchor_boundary_violations": int(viol), "n_bad_anchor": int(bad_anchor),
               "n_bad_gold": int(bad_gold), "n_bad_integrity": int(bad_int),
               "plan_sha256": p8.sha_or_none(path),
               "variant_counts": plan["meta"]["variant_counts"],
               "n_fallback": plan["meta"]["n_fallback"],
               "n_degenerate_para_by_slot": {"long": int(degen[0]), "short": int(degen[1])}}
        res["plans"][mode] = rec
        print(f"[p8ext-leak] {mode} {rec}", flush=True)
        if hits or bad_anchor or bad_gold or bad_int or viol:
            raise RuntimeError(f"ext leakage/integrity audit failed: {rec}")
    res["heldout_books"] = sorted(int(k[2:]) for k in p8.load_heldout_books().keys())
    res["n_heldout_shingles"] = int(len(sh))
    res["train_bin_sha256"] = p8.sha_or_none(p8.TRAIN_BIN)
    res["windows_sha256"] = p8.sha_or_none(p8.WINDOWS_PATH)
    res["parent_episodes_sha256"] = p8.sha_or_none(p8.EPISODES_PATH)
    res["template_disjoint"] = template_disjoint_check()
    res["elapsed_s"] = round(time.time() - t0, 1)
    LEAK_EXT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(f"[p8ext-leak] wrote {LEAK_EXT} ({res['elapsed_s']}s)", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description="8k plastic extension episodes (paraphrase/abstract/random)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("episodes")
    sub.add_parser("episodes-random")
    sub.add_parser("leakage")
    args = ap.parse_args()
    if args.cmd == "episodes":
        build_plan("mixed")
    elif args.cmd == "episodes-random":
        build_plan("random")
    elif args.cmd == "leakage":
        leakage_ext_cmd(args)


if __name__ == "__main__":
    main()
