"""Tests for the blind-frozen general-semantics benchmark suite v2 (fast CPU)."""
import json
import os
import re
import sys
import unittest
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import general_semantics as gs
import general_semantics_v2 as gsv2

V1_FROZEN_SHA = {
    "general_semantics_tasks.jsonl": "d427378d7d3525d5145d4fb91984acab7837e7a4a6f578b94b44c7b19ce0195c",
    "general_semantics_tasks.meta.json": "0ccb720b4228de6071fd83183b55c3118f5f26868d7cb1c58f02adf67b70888b",
    "general_semantics_baseline_results.json": "45856e758898c01f3c14eeaae055d0744a0b2f6e2dd89f14caaba9a3a9953c89",
    "general_semantics_protocol.md": "64b0a3ac2fd89e10a0dabb406690b582a35094614d30617708336266de37c4f0",
    "general_semantics.py": "c09fdc3fdd79b2cfb91b70ba889a862f79d81a707b041d5da186ea8f53deeeac",
    "build_general_semantics.py": "4af57596feaf4ca24f3f801804d01b4fa986f78a9f9fe6588bbf390c455023e7",
    "eval_general_semantics.py": "acc988598188612a43dbe501b2e74ed321b866ef1ebc70136db5832168254583",
    "configs/general_semantics_suite.json": "f784d77c5f83dc363cac9c1f3ccce8ed4d5a4f902afcf08f25e47196f2793946",
    "tests/test_general_semantics.py": "d089163c8be58e9ef46bee3fc1030a933bc9bc5701e2d5d5a97a5829c9466f95",
}


def load_tasks():
    return [json.loads(l) for l in gsv2.TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]


class TestFrozenSuiteV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = load_tasks()
        cls.meta = json.loads(gsv2.TASKS_META_PATH.read_text(encoding="utf-8"))
        cls.config = json.loads(gsv2.CONFIG_PATH.read_text(encoding="utf-8"))
        cls.by_family = defaultdict(list)
        for t in cls.tasks:
            cls.by_family[t["family"]].append(t)
        cls.opens = {t["item_id"]: t for t in cls.by_family["cloze_open"]}
        cls.raw_ids = {f"pg{bid}": gsv2.load_book(bid)[1] for bid in gsv2.BOOK_IDS}
        cls._norm_ids = None

    def norm_ids(self, bid):
        if self._norm_ids is None:
            self._norm_ids = {}
        key = f"pg{bid}"
        if key not in self._norm_ids:
            text, _raw = gsv2.load_book(bid)
            cls_txt = re.sub(r"\s+", " ", text)
            self._norm_ids[key] = np.asarray(gs.encode(cls_txt), dtype=np.uint16)
        return self._norm_ids[key]

    def test_manifest_hashes_and_v1_untouched(self):
        self.assertEqual(self.meta["suite"], gsv2.SUITE_NAME)
        self.assertEqual(self.meta["version"], 2)
        self.assertTrue(self.meta["blind_freeze"])
        self.assertEqual(self.meta["tasks_sha256"], gs.sha256_file(gsv2.TASKS_PATH))
        self.assertEqual(self.meta["config_sha256"], gs.sha256_file(gsv2.CONFIG_PATH))
        self.assertEqual(self.meta["tokenizer_sha256"], gs.sha256_file(gsv2.TOKENIZER_PATH))
        self.assertEqual(self.meta["code_sha256"]["general_semantics_v2.py"],
                         gs.sha256_file(ROOT / "general_semantics_v2.py"))
        self.assertEqual(self.meta["code_sha256"]["build_general_semantics_v2.py"],
                         gs.sha256_file(ROOT / "build_general_semantics_v2.py"))
        self.assertEqual(self.config["tokenizer"]["vocab_size"], 16384)
        self.assertEqual(self.config["version"], 2)
        self.assertTrue(self.config["blind_freeze"])
        # v1 files must be byte-identical (immutable)
        for rel, sha in V1_FROZEN_SHA.items():
            self.assertEqual(gs.sha256_file(ROOT / rel), sha, f"v1 file mutated: {rel}")
        self.assertEqual(self.meta["v1_frozen_files_sha256"], V1_FROZEN_SHA)
        # v1 tasks still load and still have 444 tasks
        v1_lines = (ROOT / "general_semantics_tasks.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len([l for l in v1_lines if l.strip()]), 444)

    def test_counts_families_uniqueness_and_books(self):
        counts = {f: len(v) for f, v in self.by_family.items()}
        self.assertEqual(counts, {"cloze_open": 432, "cloze_mc": 432, "paraphrase": 288, "lm_block": 24})
        self.assertEqual(len(self.tasks), 1176)
        self.assertEqual(self.meta["counts"], counts)
        self.assertGreaterEqual(len(self.tasks), 1000)
        golds = [t["answer_text"] for t in self.by_family["cloze_open"]]
        self.assertEqual(len(golds), 432)
        self.assertEqual(len(set(golds)), 432, "gold answers must be unique (no shared answer pool)")
        self.assertGreaterEqual(len(set(golds)), 144)
        self.assertEqual(self.meta["unique_golds"], 432)
        hist = Counter(t["answer_tokens"] for t in self.by_family["cloze_open"])
        self.assertEqual({str(k): v for k, v in sorted(hist.items())},
                         self.meta["answer_token_len_hist"])
        multi = sum(v for k, v in hist.items() if k >= 2)
        self.assertEqual(multi, self.meta["multi_token_spans"])
        self.assertGreaterEqual(multi, 60)
        self.assertTrue(set(hist) <= {1, 2, 3})
        # per-book fixed counts
        per_book = self.meta["per_book"]
        self.assertEqual(len(per_book), 12)
        for bk, v in per_book.items():
            self.assertEqual((v["cloze_open"], v["cloze_mc"], v["paraphrase"], v["lm_block"]),
                             (36, 36, 24, 2), bk)
        # templates / paraphrase / distractors
        self.assertEqual(self.meta["paraphrase_items"], 144)
        self.assertEqual(set(self.meta["template_counts"]), set(gsv2.TEMPLATE_LABELS))
        self.assertEqual(set(self.meta["template_counts"].values()), {48})
        self.assertEqual(len(gsv2.TEMPLATE_LABELS), 6)
        self.assertEqual(self.meta["distractor_balance"],
                         {t: 432 for t in gsv2.DISTRACTOR_TYPES})
        # books: 12 fresh multi-genre books, sizes & shas
        self.assertEqual(len(self.meta["books"]), 12)
        self.assertEqual(tuple(b["id"] for b in self.meta["books"]), gsv2.BOOK_IDS)
        self.assertEqual(len({b["id"] for b in self.meta["books"]}), 12)
        genres = [b["genre"] for b in self.meta["books"]]
        self.assertTrue(any(g.startswith("fiction") for g in genres))
        self.assertTrue(any(g.startswith("nonfiction") for g in genres))
        self.assertTrue(any(g == "drama" for g in genres), "need at least one dialogue/drama book")
        for b in self.meta["books"]:
            self.assertGreaterEqual(b["clean_chars"], 15000, b["book"])
            self.assertEqual(b["raw_sha256"], gs.sha256_file(gsv2.book_paths(b["id"])["raw"]))
            text, ids = gsv2.load_book(b["id"])
            self.assertEqual(b["clean_chars"], len(text))
            self.assertEqual(b["clean_sha256"], gs.sha256_text(text))
            self.assertEqual(b["tokens"], int(len(ids)))
        total_tokens = sum(b["tokens"] for b in self.meta["books"])
        self.assertGreaterEqual(total_tokens, 400_000)
        self.assertLessEqual(total_tokens, 1_000_000)

    def test_unseen_split_and_leakage(self):
        cm = json.loads((ROOT / "corpus_v2" / "meta.json").read_text(encoding="utf-8"))
        corpus_ids = set()
        for k in ("train_ids", "val_ids", "stream_ids"):
            corpus_ids |= {int(x) for x in cm[k]}
        raw_have = {int(p.name[2:-4]) for p in (ROOT / "data" / "gutenberg_raw").iterdir()
                    if p.name.startswith("pg") and p.name.endswith(".txt")}
        mx = json.loads((ROOT / "configs" / "memory_x10_books.json").read_text(encoding="utf-8"))
        mem_ids = {int(b["id"]) for b in mx["books"]}
        x10 = json.loads((ROOT / "configs" / "x10_eval_splits.json").read_text(encoding="utf-8"))
        x10_ids = set()
        for k in ("stream_clean", "lora_trained", "train_flag", "train_books"):
            x10_ids |= {int(x) for x in x10["store_groups"][k]}
        x10_ids |= {int(x) for x in x10["unseen_eval_books"]}
        v1_ids = set(gs.BOOK_IDS)
        v2_ids = set(gsv2.BOOK_IDS)
        for bid in v2_ids:
            self.assertNotIn(bid, corpus_ids, f"pg{bid} in corpus_v2")
            self.assertNotIn(bid, raw_have, f"pg{bid} in gutenberg_raw")
            self.assertNotIn(bid, mem_ids, f"pg{bid} in memory_x10 store books")
            self.assertNotIn(bid, x10_ids, f"pg{bid} in x10 store/eval ids")
            self.assertNotIn(bid, v1_ids, f"pg{bid} overlaps v1 books")
            self.assertTrue(gsv2.book_paths(bid)["raw"].exists())
        self.assertEqual(self.meta["unseen_split_verification"]["overlap"], [])
        leak = self.meta["leakage"]
        self.assertIsNotNone(leak)
        self.assertLess(leak["rate"], 0.01, "16-token shingle leakage must stay tiny")
        self.assertEqual(set(leak["books"]), {f"pg{b}" for b in gsv2.BOOK_IDS})
        self.assertEqual(leak["total_windows"], sum(v["windows"] for v in leak["books"].values()))
        self.assertEqual(leak["matched"], sum(v["matched"] for v in leak["books"].values()))
        self.assertEqual(leak["rate"], round(leak["matched"] / leak["total_windows"], 6))

    def test_cloze_open_invariants(self):
        tpl_words = gsv2.template_words_lower()
        opens = self.by_family["cloze_open"]
        sampled_contig = defaultdict(int)
        for t in opens:
            pid = gs.encode(t["prompt"])
            aid = gs.encode(t["answer"])
            self.assertEqual(len(pid), t["prompt_tokens"], t["id"])
            self.assertEqual(len(aid), t["answer_tokens"], t["id"])
            self.assertEqual(gs.encode(t["prompt"] + t["answer"]), pid + aid, t["id"])
            self.assertGreaterEqual(len(pid), gsv2.MIN_PROMPT_TOKENS)
            self.assertLessEqual(len(pid), gsv2.PROMPT_MAX_TOKENS)
            self.assertTrue(1 <= len(aid) <= gsv2.MAX_ANSWER_TOKENS)
            self.assertLessEqual(len(pid) + len(aid), gsv2.LM_CTX - 4)
            gold = t["answer_text"]
            self.assertEqual(t["answer"], " " + gold)
            self.assertEqual(gold, t["meta"]["target_word"])
            self.assertTrue(gold.islower() and gold.isalpha() and len(gold) >= gsv2.MIN_WORD_LEN)
            self.assertNotIn(gold, gs.STOP)
            self.assertNotIn(gold, tpl_words, f"template word used as answer: {gold}")
            prompt_words = set(gs.words_lower(t["prompt"]))
            self.assertNotIn(gold, prompt_words, f"gold word leaked into prompt {t['id']}")
            self.assertIn(gold, set(gs.words_lower(t["meta"]["sentence"])))
            self.assertEqual(t["meta"]["sentence_sha1"], gs.sha256_text(t["meta"]["sentence"])[:16])
            self.assertEqual(t["split"], "unseen_books")
            bk = t["book"]
            if sampled_contig[bk] < 2:  # contiguous subsequence check on deterministic sample
                norm_ids = self.norm_ids(int(bk[2:]))
                self.assertTrue(gs.contiguous_in_book(norm_ids, pid + aid), t["id"])
                sampled_contig[bk] += 1

    def test_cloze_mc_invariants(self):
        mc = self.by_family["cloze_mc"]
        type_counts = Counter()
        answer_idx = Counter()
        for t in mc:
            self.assertEqual(len(t["candidates"]), 4, t["id"])
            self.assertIn(t["answer"], (0, 1, 2, 3))
            answer_idx[t["answer"]] += 1
            opts = [c.strip() for c in t["candidates"]]
            self.assertEqual(len(set(opts)), 4, "options must be distinct")
            self.assertEqual(t["answer_text"], opts[t["answer"]])
            lens = [len(gs.encode(c)) for c in t["candidates"]]
            self.assertEqual(len(set(lens)), 1, f"token lengths must match: {t['id']} {lens}")
            self.assertEqual(lens[0], t["answer_tokens"])
            types = t["meta"]["distractor_types_by_option"]
            self.assertEqual(sorted(types), sorted(["gold"] + list(gsv2.DISTRACTOR_TYPES)), t["id"])
            self.assertEqual(types[t["answer"]], "gold")
            self.assertEqual(sorted(t["meta"]["distractor_types"]), sorted(gsv2.DISTRACTOR_TYPES))
            prompt_words = set(gs.words_lower(t["prompt"]))
            for c, ty in zip(t["candidates"], types):
                self.assertTrue(c.startswith(" "))
                self.assertTrue(c.strip().isalpha(), t["id"])
                self.assertNotIn(c.strip().lower(), prompt_words)
                ok, _p, _a = gs.boundary_exact(t["prompt"], c)
                self.assertTrue(ok, t["id"])
                self.assertEqual(ty == "entity_name_swap", c.strip()[0].isupper(), t["id"])
                if ty != "gold":
                    type_counts[ty] += 1
            o = self.opens[t["item_id"]]
            self.assertEqual(t["prompt"], o["prompt"])
            self.assertEqual(t["answer_text"], o["meta"]["target_word"])
            self.assertEqual(t["candidates"][t["answer"]], o["answer"])
        self.assertEqual(type_counts, {ty: 432 for ty in gsv2.DISTRACTOR_TYPES})
        self.assertTrue(all(v > 0 for v in answer_idx.values()))

    def test_paraphrase_invariants(self):
        pp = self.by_family["paraphrase"]
        items = defaultdict(list)
        tcount = Counter()
        for t in pp:
            self.assertIn(t["variant"], gsv2.TEMPLATE_LABELS)
            self.assertIn(t["item_id"], self.opens)
            tcount[t["variant"]] += 1
            items[t["item_id"]].append(t)
            o = self.opens[t["item_id"]]
            self.assertEqual(t["answer"], o["answer"])
            self.assertEqual(t["answer_text"], o["answer_text"])
            self.assertIn("____", t["prompt"])
            self.assertIn(o["prompt"].strip(), t["prompt"])
            self.assertEqual(t["meta"]["template"], gsv2.TEMPLATES[t["variant"]])
            self.assertEqual(t["meta"]["template_label"], t["variant"])
            self.assertIn(gsv2.TEMPLATES[t["variant"]].split("{prefix}")[0].strip(),
                          t["prompt"].strip())
            pid = gs.encode(t["prompt"])
            aid = gs.encode(t["answer"])
            self.assertEqual(len(pid), t["prompt_tokens"])
            self.assertEqual(gs.encode(t["prompt"] + t["answer"]), pid + aid)
            self.assertLessEqual(len(pid), gsv2.PROMPT_MAX_TOKENS)
            self.assertLessEqual(len(pid) + len(aid), gsv2.LM_CTX - 4)
        self.assertEqual(len(items), 144)
        for it, ts in items.items():
            self.assertEqual(len(ts), 2, it)
            self.assertEqual(len({x["variant"] for x in ts}), 2, "2 distinct templates per item")
            self.assertEqual(tuple(ts[0]["meta"]["template_pair"]), tuple(ts[1]["meta"]["template_pair"]))
        self.assertEqual(set(tcount), set(gsv2.TEMPLATE_LABELS))
        self.assertEqual(set(tcount.values()), {48})
        # six templates distinct from each other and from v1 A/B
        v1_templates = set(gsv2.V1_TEMPLATES.values())
        self.assertEqual(len(set(gsv2.TEMPLATES.values())), 6)
        for tpl in gsv2.TEMPLATES.values():
            self.assertNotIn(tpl, v1_templates)
        for a in gsv2.TEMPLATES:
            for b in gsv2.TEMPLATES:
                if a < b:
                    self.assertNotEqual(gsv2.TEMPLATES[a], gsv2.TEMPLATES[b])

    def test_lm_block_invariants(self):
        blocks = self.by_family["lm_block"]
        self.assertEqual(len(blocks), 24)
        per_book = Counter()
        for t in blocks:
            ids = t["ids"]
            self.assertEqual(len(ids), gsv2.LM_BLOCK_TOKENS)
            self.assertEqual(t["n_tokens"], gsv2.LM_BLOCK_TOKENS)
            st = t["token_start"]
            raw = self.raw_ids[t["book"]]
            self.assertTrue(np.array_equal(np.asarray(ids, dtype=np.uint16),
                                           raw[st:st + gsv2.LM_BLOCK_TOKENS]), t["id"])
            per_book[t["book"]] += 1
        self.assertEqual(len(per_book), 12)
        self.assertEqual(set(per_book.values()), {2})


class TestProtocolAndHelpersV2(unittest.TestCase):
    def test_mde_calc_and_protocol_freeze(self):
        # exact formula values at the chosen n and v1 reference base rates
        self.assertEqual(gsv2.mde_pp(0.0278, 432), 3.13)
        self.assertEqual(gsv2.mde_pp(0.7222, 432), 8.53)
        self.assertEqual(gsv2.mde_pp(0.0278, 144), 5.42)
        self.assertEqual(gsv2.mde_pp(0.7222, 144), 14.78)
        self.assertEqual(gsv2.mde_pp(0.0, 288), 2.33)
        self.assertLess(gsv2.mde_pp(0.5, 432), gsv2.mde_pp(0.5, 144))
        tbl = gsv2.mde_table()
        self.assertEqual(tbl["by_n"]["cloze_open"]["n"], 432)
        self.assertEqual(tbl["by_n"]["cloze_mc"]["n"], 432)
        self.assertEqual(tbl["by_n"]["paraphrase_tasks"]["n"], 288)
        self.assertEqual(tbl["by_n"]["cloze_open"]["mde_pp_at_rates"]["cloze_open_v1_base_0.0278"], 3.13)
        self.assertEqual(tbl["by_n"]["cloze_mc"]["mde_pp_at_rates"]["cloze_mc_v1_base_0.7222"], 8.53)
        cfg = json.loads(gsv2.CONFIG_PATH.read_text(encoding="utf-8"))
        self.assertEqual(cfg["mde_table"], tbl)
        for key in ("success_definition", "multiple_comparison", "retention_check",
                    "evaluation_commands", "primary_metrics", "secondary_metrics"):
            self.assertIn(key, cfg)
        self.assertIn("CI excluding 0", cfg["success_definition"].replace("  ", " "))
        self.assertIn("+0.02", cfg["success_definition"])
        self.assertIn("Holm", cfg["multiple_comparison"])
        doc = gsv2.PROTOCOL_DOC.read_text(encoding="utf-8")
        for frag in ("BLIND FREEZE", "3.13", "8.53", "14.78", "0.000314", "retention",
                     "Multiple-comparison", "MDE / power table", "eval_general_semantics_v2.py",
                     "build_general_semantics_v2.py", "no mechanism", "no answer pool"):
            self.assertIn(frag, doc, f"protocol missing {frag!r}")

    def test_note_exclusion_rule(self):
        sents = ["The quick brown fox jumps over the dog.",
                 "A goldword appears in this sentence about foxes and dogs.",
                 "Another sentence about rivers and mountains and trees.",
                 "Task sentence itself with a rare word zyzzyva here."]
        excl = gsv2.note_exclusion_indices(sents, "goldword", gs.sha256_text(sents[3])[:16])
        self.assertIn(1, excl)  # contains gold word
        self.assertIn(3, excl)  # task sentence by sha
        self.assertNotIn(0, excl)
        self.assertNotIn(2, excl)
        self.assertEqual(excl, {1, 3})

    def test_frozen_baseline_results_schema(self):
        p = gsv2.RESULTS_PATH
        self.assertTrue(p.exists(), "general_semantics_v2_baseline_results.json missing")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(d["suite"], gsv2.SUITE_NAME)
        self.assertTrue(d["protocol"]["blind_freeze"])
        self.assertEqual(d["protocol"]["tasks_sha256"], gs.sha256_file(gsv2.TASKS_PATH))
        self.assertEqual(d["protocol"]["config_sha256"], gs.sha256_file(gsv2.CONFIG_PATH))
        self.assertTrue(d["v1_reference"]["all_v1_files_untouched"])
        self.assertEqual(d["tasks_audit"]["n_tasks"], 1176)
        self.assertEqual(d["tasks_audit"]["unique_gold_words"], 432)
        self.assertEqual(d["tasks_audit"]["multi_token_spans"], 211)
        self.assertTrue(d["tasks_audit"]["blind_freeze"])
        self.assertEqual(set(d["baselines"]), {"cloze_open", "cloze_mc", "paraphrase", "lm_block"})
        for b in ("base_lm", "bigram", "trigram", "bm25_note", "shuffled_memory",
                  "wrong_book_note", "oracle_context"):
            self.assertIn(b, d["baselines"]["cloze_open"]["baselines"])
            self.assertIn(b, d["baselines"]["cloze_mc"]["baselines"])
        for b in ("base_lm", "bigram", "trigram", "bm25_note", "shuffled_memory", "wrong_book_note"):
            self.assertIn(b, d["baselines"]["paraphrase"]["baselines"])
        for b in ("base_lm", "bigram", "trigram"):
            self.assertIn(b, d["baselines"]["lm_block"]["baselines"])
        self.assertEqual(len(d["baselines"]["cloze_open"]["baselines"]["base_lm"]["rows"]), 432)
        self.assertEqual(len(d["baselines"]["cloze_mc"]["baselines"]["base_lm"]["rows"]), 432)
        self.assertEqual(len(d["baselines"]["paraphrase"]["baselines"]["base_lm"]["rows"]), 288)
        self.assertEqual(len(d["baselines"]["lm_block"]["baselines"]["base_lm"]["rows"]), 24)
        mc = d["baselines"]["cloze_mc"]
        self.assertIn("oracle_ceiling", mc)
        self.assertEqual(mc["oracle_ceiling"]["n_valid"], 432)
        self.assertGreater(mc["oracle_ceiling"]["oracle_context_acc"],
                           mc["baselines"]["base_lm"]["acc"])
        self.assertGreater(mc["baselines"]["base_lm"]["acc"], 0.0)
        pp = d["baselines"]["paraphrase"]["baselines"]["base_lm"]
        for lab in gsv2.TEMPLATE_LABELS:
            self.assertIn(f"variant_{lab}", pp)
        blk = d["baselines"]["lm_block"]["baselines"]["base_lm"]
        self.assertEqual(blk["n_tokens"], 24 * 1020)
        self.assertIn("bpb", blk)
        self.assertIn("nll_delta_ci", d["baselines"]["cloze_mc"]["baselines"]["bm25_note"])
        self.assertEqual(d["provenance"]["code_sha256"]["eval_general_semantics_v2.py"],
                         gs.sha256_file(ROOT / "eval_general_semantics_v2.py"))


@unittest.skipUnless(os.environ.get("GS_V2_RUN_SLOW") == "1",
                     "set GS_V2_RUN_SLOW=1 to run the v2 rebuild-determinism check (CPU, ~1-2 min)")
class TestSlowRebuildV2(unittest.TestCase):
    def test_builder_check_reproduces_frozen_tasks(self):
        import build_general_semantics_v2 as b
        old = sys.argv
        sys.argv = ["build_general_semantics_v2.py", "--check"]
        try:
            b.main()
        finally:
            sys.argv = old


if __name__ == "__main__":
    unittest.main()
