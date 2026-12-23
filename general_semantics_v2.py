"""general_semantics_v2.py — shared utilities/constants for the frozen general-semantics suite v2.

Suite v2 is a **blind-frozen** replication ruler (pre-registered in
`general_semantics_protocol_v2.md`, built by `build_general_semantics_v2.py`).
It reuses the read-only v1 utilities in `general_semantics.py` (tokenizer, hashing,
BM25, n-gram LM, statistics) but has its own unseen multi-genre books, task counts,
distractor strata and paraphrase templates. Suite v1 is IMMUTABLE.
"""
from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np

import general_semantics as gs

ROOT = gs.ROOT

# ---- frozen v2 constants (changing any of these requires a NEW suite version) ----
SUITE_NAME = "general_semantics_v2"
VERSION = 2
SEED = 20261224
BOOK_IDS = (77, 222, 269, 166, 95, 326, 130, 168, 365, 1122, 383, 790)
BOOK_META = {
    77: {"title": "The House of the Seven Gables", "author": "Hawthorne, Nathaniel, 1804-1864",
         "genre": "fiction"},
    222: {"title": "The Moon and Sixpence", "author": "Maugham, W. Somerset (William Somerset), 1874-1965",
          "genre": "fiction"},
    269: {"title": "Beasts and Super-Beasts", "author": "Saki, 1870-1916",
          "genre": "fiction_short_stories"},
    166: {"title": "Summer", "author": "Wharton, Edith, 1862-1937", "genre": "fiction"},
    95: {"title": "The prisoner of Zenda", "author": "Hope, Anthony, 1863-1933", "genre": "fiction"},
    326: {"title": "Steep Trails", "author": "Muir, John, 1838-1914; Badè, William Frederic, 1871-1936 [Editor]",
          "genre": "nonfiction_essay_nature"},
    130: {"title": "Orthodoxy", "author": "Chesterton, G. K. (Gilbert Keith), 1874-1936",
          "genre": "nonfiction_essay"},
    168: {"title": "The History and Practice of the Art of Photography",
          "author": "Snelling, Henry Hunt, 1816-1897", "genre": "nonfiction_science_history"},
    365: {"title": "The Land of Little Rain", "author": "Austin, Mary, 1868-1934",
          "genre": "nonfiction_nature"},
    1122: {"title": "Hamlet", "author": "Shakespeare, William, 1564-1616", "genre": "drama"},
    383: {"title": "She Stoops to Conquer; Or, The Mistakes of a Night: A Comedy",
          "author": "Goldsmith, Oliver, 1730?-1774", "genre": "drama"},
    790: {"title": "Lady Windermere's Fan", "author": "Wilde, Oscar, 1854-1900", "genre": "drama"},
}
BOOK_URL = gs.BOOK_URL
BOOKS_DIR = ROOT / "data" / "general_semantics_books_v2"
TOKENIZER_PATH = gs.TOKENIZER_PATH
TRAIN_BIN = gs.TRAIN_BIN
VAL_BIN = gs.VAL_BIN
STREAM_DIR = gs.STREAM_DIR
CHECKPOINT = gs.CHECKPOINT

TASKS_PATH = ROOT / "general_semantics_v2_tasks.jsonl"
TASKS_META_PATH = ROOT / "general_semantics_v2_tasks.meta.json"
CONFIG_PATH = ROOT / "configs" / "general_semantics_suite_v2.json"
RESULTS_PATH = ROOT / "general_semantics_v2_baseline_results.json"
PROTOCOL_DOC = ROOT / "general_semantics_protocol_v2.md"

ITEMS_PER_BOOK = 36               # cloze_open (= cloze_mc) items per book -> 432
PARAPHRASE_ITEMS_PER_BOOK = 12    # cloze items re-rendered under 2 templates -> 288
PARAPHRASE_TEMPLATES_PER_ITEM = 2
LM_BLOCK_TOKENS = 1024
LM_BLOCKS_PER_BOOK = 2            # 12 books x 2 -> 24 blocks
LM_CTX = 256
PROMPT_MAX_TOKENS = 180
MIN_PROMPT_TOKENS = 20
MAX_ANSWER_TOKENS = 3
MIN_WORD_LEN = 5
MULTI_TOKEN_QUOTA_PER_BOOK = 8    # >= 60 multi-token spans suite-wide (8*11 achievable books = 88)
MIN_MULTI_TOKEN_SPANS = 60

# six pre-registered paraphrase templates (distinct from v1's two wrappers A/B)
TEMPLATES = {
    "T1": ("Question: What word is missing from this line?\n"
           "Line: \"{prefix} ____\"\nAnswer:"),
    "T2": ("Fill the gap in the sentence below.\n"
           "Sentence: \"{prefix} ____\"\nMissing word:"),
    "T3": ("Read the passage and give the word that belongs in the blank.\n"
           "Passage: \"{prefix} ____\"\nAnswer:"),
    "T4": ("The following sentence has one word removed. Supply it.\n"
           "\"{prefix} ____\"\nAnswer:"),
    "T5": ("Complete the excerpt by choosing the exact word omitted.\n"
           "Excerpt: \"{prefix} ____\"\nWord:"),
    "T6": ("What single word follows naturally in this text?\n"
           "Text: \"{prefix} ____\"\nAnswer:"),
}
TEMPLATE_LABELS = tuple(TEMPLATES)
# deterministic rotation of the 6 templates into 3 pairs; 2 templates per paraphrase item
TEMPLATE_PAIRS = (("T1", "T2"), ("T3", "T4"), ("T5", "T6"))

# v1 templates are frozen read-only; recorded here only to forbid them as answer words
V1_TEMPLATES = {
    "A": ("Question: Which word most naturally completes this passage?\n"
          "Passage: \"{prefix} ____\"\nAnswer:"),
    "B": ("Question: Fill in the missing word in the sentence below.\n"
          "Sentence: \"{prefix} ____\"\nAnswer:"),
}

DISTRACTOR_TYPES = ("same_left_word_frame", "frequency_matched", "entity_name_swap")

# 16-token leakage shingle key (v1-style) and retentions
MAX_RETENTION_VAL_DNLL = 0.02


def book_paths(bid: int) -> dict:
    return {
        "raw": BOOKS_DIR / f"pg{bid}.raw.txt",
        "clean": BOOKS_DIR / f"pg{bid}.clean.txt",
        "ids": BOOKS_DIR / f"pg{bid}.ids.npy",
        "vocab": BOOKS_DIR / f"pg{bid}.vocab.json",
    }


def load_book(bid: int):
    """Return (clean_text, np.uint16 token ids) for a frozen v2 unseen-split book."""
    from corpus_v2 import clean_book

    p = book_paths(bid)
    if not p["raw"].exists():
        raise FileNotFoundError(f"missing v2 raw book {p['raw']} (run build_general_semantics_v2.py)")
    if p["clean"].exists() and p["ids"].exists():
        return p["clean"].read_text(encoding="utf-8"), np.load(p["ids"])
    raw = p["raw"].read_text(encoding="utf-8", errors="ignore")
    text, _title, _marked = clean_book(raw)
    ids = np.asarray(gs.encode(text), dtype=np.uint16)
    p["clean"].write_text(text, encoding="utf-8")
    np.save(p["ids"], ids)
    return text, ids


def template_words_lower() -> set:
    """Every alphabetic word appearing in any v1 or v2 question template (forbidden as a gold word)."""
    out = set()
    for tpl in list(TEMPLATES.values()) + list(V1_TEMPLATES.values()):
        txt = tpl.replace("{prefix}", " ")
        out |= set(gs.words_lower(txt))
    return out


def mde_pp(p: float, n: int) -> float:
    """Approximate minimum detectable effect (paired, alpha=.05, power=.8), in percentage points.

    Same formula as v1: 2.8 * sqrt(2 p (1-p) / n), with p(1-p) floored at 0.01.
    """
    return gs.mde_pp(p, n)


def mde_table():
    """Pre-registered MDE table at the chosen n and reference base rates (v1 base rates)."""
    rates = {
        "cloze_open_v1_base_0.0278": 0.0278,
        "paraphrase_v1_base_0.0": 0.0,
        "p_0.05": 0.05,
        "p_0.10": 0.10,
        "p_0.20": 0.20,
        "p_0.50": 0.50,
        "cloze_mc_v1_base_0.7222": 0.7222,
        "p_0.80": 0.80,
    }
    ns = {"cloze_open": ITEMS_PER_BOOK * len(BOOK_IDS),          # 432
          "cloze_mc": ITEMS_PER_BOOK * len(BOOK_IDS),            # 432
          "paraphrase_tasks": PARAPHRASE_ITEMS_PER_BOOK * len(BOOK_IDS) * PARAPHRASE_TEMPLATES_PER_ITEM}  # 288
    out = {"formula": "MDE_pp ~= 2.8 * sqrt(2 * max(p(1-p), 0.01) / n) * 100 (paired alpha=.05, power=.8)",
           "by_n": {}}
    for name, n in ns.items():
        out["by_n"][name] = {"n": int(n),
                             "mde_pp_at_rates": {k: mde_pp(v, n) for k, v in rates.items()}}
    return out


def note_exclusion_indices(sentences, gold: str, sentence_sha16: str | None = None) -> set:
    """v1-style note-exclusion rule: exclude the task sentence and any sentence containing the gold word."""
    gold = str(gold).lower()
    excl = set()
    for i, s in enumerate(sentences):
        if sentence_sha16 is not None and gs.sha256_text(s)[:16] == sentence_sha16:
            excl.add(i)
            continue
        if gold in gs.words_lower(s):
            excl.add(i)
    return excl


def paraphrase_agreement(rows):
    """Per-item agreement across the two templates rendered for each paraphrase item."""
    by_item = {}
    for r in rows:
        if r.get("pred_id") is None:
            continue
        by_item.setdefault(r["item_id"], {})[r["variant"]] = r["pred_id"]
    both = [d for d in by_item.values() if len(d) >= 2]
    if not both:
        return {"n_items": len(by_item), "agreement": None}
    agree = sum(1 for d in both if len(set(d.values())) == 1)
    return {"n_items_both": len(both), "agreement": round(agree / len(both), 4),
            "agreement_ci": gs.wilson(agree, len(both))}
