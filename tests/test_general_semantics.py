"""Tests for the frozen general-semantics benchmark suite v1."""
import json
import math
import os
import re
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import general_semantics as gs


def load_tasks():
    return [json.loads(l) for l in gs.TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]


def normalized_ids(text):
    return np.asarray(gs.encode(re.sub(r"\s+", " ", text)), dtype=np.uint16)


class TestFrozenSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = load_tasks()
        cls.meta = json.loads(gs.TASKS_META_PATH.read_text(encoding="utf-8"))
        cls.config = json.loads(gs.CONFIG_PATH.read_text(encoding="utf-8"))
        cls.by_family = {}
        for t in cls.tasks:
            cls.by_family.setdefault(t["family"], []).append(t)
        cls.books = {}
        for bid in gs.BOOK_IDS:
            text, raw_ids = gs.load_book(bid)
            cls.books[f"pg{bid}"] = {"text": text, "raw_ids": raw_ids,
                                     "norm_ids": normalized_ids(text)}

    def test_manifest_and_hashes(self):
        self.assertEqual(self.meta["suite"], gs.SUITE_NAME)
        self.assertEqual(self.meta["tasks_sha256"], gs.sha256_file(gs.TASKS_PATH))
        self.assertEqual(self.meta["config_sha256"], gs.sha256_file(gs.CONFIG_PATH))
        self.assertEqual(self.meta["tokenizer_sha256"], gs.sha256_file(gs.TOKENIZER_PATH))
        self.assertEqual(self.config["tokenizer"]["vocab_size"], 16384)
        self.assertEqual(len(self.meta["books"]), 6)
        for b in self.meta["books"]:
            self.assertEqual(b["raw_sha256"], gs.sha256_file(gs.book_paths(b["id"])["raw"]))

    def test_counts_and_unique_answers(self):
        counts = {f: len(v) for f, v in self.by_family.items()}
        self.assertEqual(counts, {"cloze_open": 144, "cloze_mc": 144, "paraphrase": 144, "lm_block": 12})
        self.assertEqual(len(self.tasks), 444)
        self.assertEqual(self.meta["counts"], counts)
        golds = [t["answer_text"] for t in self.by_family["cloze_open"]]
        self.assertEqual(len(set(golds)), 144, "gold answers must be unique (no shared pool)")
        self.assertEqual(self.meta["unique_golds"], 144)
        # header note about requested-but-train books
        self.assertEqual(self.config["unseen_split"]["requested_ids_in_train_split"], [11, 16, 35, 41, 46, 55])

    def test_unseen_split_disjoint_from_corpus(self):
        cm = json.loads((ROOT / "corpus_v2" / "meta.json").read_text(encoding="utf-8"))
        used = set(int(x) for x in (cm["train_ids"] + cm["val_ids"] + cm["stream_ids"]))
        raw_have = {int(p[2:-4]) for p in os.listdir(ROOT / "data" / "gutenberg_raw")
                    if p.startswith("pg") and p.endswith(".txt")}
        for bid in gs.BOOK_IDS:
            self.assertNotIn(bid, used, f"pg{bid} must not be in corpus_v2 splits")
            self.assertNotIn(bid, raw_have, f"pg{bid} must not be in the raw corpus cache")
            self.assertTrue(gs.book_paths(bid)["raw"].exists())
        leak = self.meta["leakage"]
        self.assertIsNotNone(leak)
        self.assertLess(leak["rate"], 0.01, "16-token shingle leakage must stay tiny")
        # the six requested ids really are in the train split (documented reason for the new split)
        train_ids = set(int(x) for x in cm["train_ids"])
        for bid in (11, 16, 35, 41, 46, 55):
            self.assertIn(bid, train_ids)

    def test_legacy_x10_files_untouched(self):
        sidecar = json.loads((ROOT / "eval_x10_tasks.meta.json").read_text(encoding="utf-8"))
        self.assertEqual(sidecar["task_sha256"], gs.sha256_file(ROOT / "eval_x10_tasks.jsonl"))
        for f in ("eval_x10_tasks.jsonl", "eval_x10_tasks.meta.json",
                  "configs/x10_eval_splits.json", "memory_x10_results.json", "x10_gate_results.json"):
            self.assertTrue((ROOT / f).exists())

    def test_cloze_open_invariants(self):
        tasks = self.by_family["cloze_open"]
        for t in tasks:
            pid = gs.encode(t["prompt"])
            aid = gs.encode(t["answer"])
            self.assertEqual(len(pid), t["prompt_tokens"], t["id"])
            self.assertEqual(len(aid), t["answer_tokens"], t["id"])
            self.assertEqual(gs.encode(t["prompt"] + t["answer"]), pid + aid, t["id"])
            self.assertGreaterEqual(len(pid), gs.MIN_PROMPT_TOKENS)
            self.assertLessEqual(len(pid), gs.PROMPT_MAX_TOKENS)
            self.assertTrue(1 <= len(aid) <= gs.MAX_ANSWER_TOKENS)
            self.assertLessEqual(len(pid) + len(aid), gs.LM_CTX - 4)
            gold = t["answer_text"]
            self.assertEqual(t["answer"], " " + gold)
            self.assertEqual(gold, t["meta"]["target_word"])
            self.assertTrue(gold.islower() and gold.isalpha() and len(gold) >= gs.MIN_WORD_LEN)
            self.assertNotIn(gold, gs.STOP)
            words = set(gs.words_lower(t["prompt"]))
            self.assertNotIn(gold, words, f"gold word leaked into prompt {t['id']}")
            book = self.books[t["book"]]
            self.assertTrue(gs.contiguous_in_book(book["norm_ids"], pid + aid), t["id"])
            self.assertIn(gold, set(gs.words_lower(t["meta"]["sentence"])))
            self.assertEqual(t["meta"]["sentence_sha1"], gs.sha256_text(t["meta"]["sentence"])[:16])
            self.assertEqual(t["split"], "unseen_books")

    def test_cloze_mc_invariants(self):
        mc = self.by_family["cloze_mc"]
        opens = {t["item_id"]: t for t in self.by_family["cloze_open"]}
        for t in mc:
            self.assertEqual(len(t["candidates"]), 4, t["id"])
            self.assertIn(t["answer"], (0, 1, 2, 3))
            opts = [c.strip() for c in t["candidates"]]
            self.assertEqual(len(set(opts)), 4, "options must be distinct")
            self.assertEqual(t["answer_text"], opts[t["answer"]])
            lens = [len(gs.encode(c)) for c in t["candidates"]]
            self.assertEqual(len(set(lens)), 1, f"token lengths must match: {t['id']} {lens}")
            self.assertEqual(lens[0], t["answer_tokens"])
            prompt_words = set(gs.words_lower(t["prompt"]))
            for c in t["candidates"]:
                self.assertTrue(c.startswith(" "))
                self.assertTrue(c.strip().islower())
                self.assertNotIn(c.strip(), prompt_words)
                ok, _p, _a = gs.boundary_exact(t["prompt"], c)
                self.assertTrue(ok)
            self.assertIn(t["meta"]["distractor_source"], ("same_left_word_frame", "random_book_vocab"))
            o = opens[t["item_id"]]
            self.assertEqual(t["prompt"], o["prompt"])
            self.assertEqual(t["answer_text"], o["meta"]["target_word"])
            self.assertEqual(t["candidates"][t["answer"]], o["answer"])

    def test_paraphrase_invariants(self):
        pp = self.by_family["paraphrase"]
        opens = {t["item_id"]: t for t in self.by_family["cloze_open"]}
        items = {}
        for t in pp:
            self.assertIn(t["variant"], ("A", "B"))
            items.setdefault(t["item_id"], set()).add(t["variant"])
            self.assertIn(t["item_id"], opens)
            o = opens[t["item_id"]]
            self.assertEqual(t["answer"], o["answer"])
            self.assertIn("____", t["prompt"])
            self.assertIn(o["prompt"].strip(), t["prompt"])
            pid = gs.encode(t["prompt"])
            aid = gs.encode(t["answer"])
            self.assertEqual(len(pid), t["prompt_tokens"])
            self.assertEqual(gs.encode(t["prompt"] + t["answer"]), pid + aid)
            self.assertLessEqual(len(pid) + len(aid), gs.LM_CTX - 4)
            self.assertLessEqual(len(pid), gs.PROMPT_MAX_TOKENS)
        self.assertEqual(len(items), 72)
        for it, vs in items.items():
            self.assertEqual(vs, {"A", "B"}, it)
        # templates A and B differ
        a = [t for t in pp if t["variant"] == "A"][0]
        b = [t for t in pp if t["variant"] == "B"][0]
        self.assertNotEqual(a["meta"]["template"], b["meta"]["template"])

    def test_lm_block_invariants(self):
        blocks = self.by_family["lm_block"]
        self.assertEqual(len(blocks), 12)
        per_book = {}
        for t in blocks:
            ids = t["ids"]
            self.assertEqual(len(ids), gs.LM_BLOCK_TOKENS)
            self.assertEqual(t["n_tokens"], gs.LM_BLOCK_TOKENS)
            raw = self.books[t["book"]]["raw_ids"]
            st = t["token_start"]
            self.assertTrue(np.array_equal(np.asarray(ids, dtype=np.uint16), raw[st:st + gs.LM_BLOCK_TOKENS]))
            per_book[t["book"]] = per_book.get(t["book"], 0) + 1
        self.assertEqual(set(per_book.values()), {2})


class TestHelpers(unittest.TestCase):
    def test_tokenizer_roundtrip(self):
        s = "The quick brown fox jumps over the lazy dog. “Quoted”—text, 1885!"
        self.assertEqual(gs.decode(gs.encode(s)), s)

    def test_boundary_and_contiguous(self):
        ok, pid, aid = gs.boundary_exact("The cat sat on the", " mat")
        self.assertTrue(ok)
        self.assertEqual(pid + aid, gs.encode("The cat sat on the mat"))
        book = np.asarray(gs.encode("The cat sat on the mat quietly. Then it slept."), dtype=np.uint16)
        seq = gs.encode("The cat sat on the mat")
        self.assertTrue(gs.contiguous_in_book(book, seq))
        self.assertFalse(gs.contiguous_in_book(book, gs.encode("The dog sat on the mat")))
        self.assertFalse(gs.contiguous_in_book(book, []))

    def test_ngram_model(self):
        seq = np.asarray([1, 2, 3, 4, 1, 2, 3, 4, 1, 2], dtype=np.int16)
        bi = gs.TokenNGram(order=2, V=16).fit(seq)
        tri = gs.TokenNGram(order=3, V=16).fit(seq)
        r1 = bi.row([3])
        self.assertAlmostEqual(float(r1.sum()), 1.0, places=6)
        self.assertEqual(int(np.argmax(r1)), 4)
        r2 = tri.row([1, 2])
        self.assertAlmostEqual(float(r2.sum()), 1.0, places=6)
        self.assertEqual(int(np.argmax(r2)), 3)
        good = bi.score_span([1, 2], [3])
        bad = bi.score_span([1, 2], [9])
        self.assertLess(good["nll"], bad["nll"])
        self.assertEqual(good["first_token_top1"], 1)
        self.assertEqual(good["span_exact_top1"], 1)
        t = tri.score_span([1, 2], [3, 4])
        self.assertEqual(t["n_tokens"], 2)
        self.assertEqual(t["span_exact_top1"], 1)
        self.assertAlmostEqual(t["nll"], t["nll_per_token"] * 2)

    def test_bm25(self):
        docs = [["the", "cat", "sat", "on", "the", "mat"],
                ["a", "dog", "ran", "fast"],
                ["mat", "mat", "mat"]]
        bm = gs.BM25(docs)
        top = bm.top(["cat", "sat"], k=1)
        self.assertEqual(top[0][0], 0)
        top2 = bm.top(["cat", "sat"], exclude={0}, k=1)
        self.assertNotEqual(top2[0][0], 0)
        self.assertEqual(bm.top(["nonexistentword"], k=1)[0][1], 0.0)

    def test_stats_helpers(self):
        self.assertEqual(gs.wilson(0, 10)[0], 0.0)
        self.assertTrue(0 <= gs.wilson(5, 10)[0] < 0.5 < gs.wilson(5, 10)[1] <= 1)
        self.assertEqual(gs.mcnemar_exact(0, 0), 1.0)
        self.assertLess(gs.mcnemar_exact(10, 0), 0.01)
        self.assertAlmostEqual(gs.mcnemar_exact(3, 3), 1.0, places=6)
        self.assertGreater(gs.mde_pp(0.5, 100), 0)
        rows = [{"id": f"t{i}", "book": f"b{i % 2}", "correct": i % 2, "nll_per_token": 1.0} for i in range(8)]
        base = {r["id"]: {"correct": 0, "nll_per_token": 1.5} for r in rows}
        boot = gs.book_bootstrap_paired(rows, base, field="correct")
        self.assertIn("paired_diff_ci", boot)
        self.assertIn("nll_delta_ci", boot)
        self.assertLess(boot["nll_delta_ci"][1], 0)

    def test_note_prompt_budget_and_boundary(self):
        from eval_general_semantics import make_note_prompt_and_ids
        note = "This is a retrieved sentence about a dog and a cat."
        prompt = " He walked home in the rain"
        comp = make_note_prompt_and_ids(note, prompt, [" evening"])
        self.assertIsNotNone(comp)
        nxt, pid = comp
        self.assertLessEqual(len(pid) + len(gs.encode(" evening")), 255)
        self.assertTrue(gs.boundary_exact(nxt, " evening")[0])
        self.assertIn("dog and a cat", nxt)
        self.assertIsNone(make_note_prompt_and_ids("x " * 50, prompt, [" evening"], budget=6))

    def test_target_suffix(self):
        from eval_general_semantics import target_suffix
        sent = "An arch of the bridge in the park has been sapped and sopped away."
        prompt = " An arch of the bridge in the park has been sapped and"
        self.assertEqual(target_suffix(sent, "sopped", prompt), " away.")
        self.assertEqual(target_suffix("no such word here", "sopped", prompt), "")

    def test_lm_scorer_math_with_fake_uniform_model(self):
        import torch
        from eval_general_semantics import LmScorer

        class FakeCortex:
            max_ctx = 16
            V = 8
            device = "cpu"

            def hidden_logits(self, ids):
                T = len(ids)
                return torch.zeros(T, 8), torch.zeros(T, 8)

        sc = LmScorer(FakeCortex())
        ln8 = math.log(8)
        r = sc.score_span([1, 2, 3], [4, 5])
        self.assertAlmostEqual(r["nll"], 2 * ln8, places=4)
        self.assertEqual(r["first_token_top1"], int(4 == 0))
        self.assertEqual(r["span_exact_top1"], int(4 == 0 and 5 == 0))
        r2 = sc.score_span([1, 2, 3], [0, 1])
        self.assertEqual(r2["first_token_top1"], 1)
        self.assertEqual(r2["span_exact_top1"], 0)
        rows, best = sc.score_candidates([1, 2, 3], [[4], [0]])
        self.assertAlmostEqual(rows[0]["nll_per_token"], ln8, places=4)
        self.assertEqual(best, 0)          # uniform model: tie broken by first index
        ll, ob = sc.oracle_joint([1, 2, 3], [[0], [4]], [5, 6])
        self.assertAlmostEqual(ll[0]["nll"], 3 * ln8, places=4)
        self.assertAlmostEqual(ll[1]["nll"], 3 * ln8, places=4)
        self.assertEqual(ll[0]["n"], 3)


class TestFrozenResults(unittest.TestCase):
    def test_results_schema_and_hashes(self):
        p = gs.RESULTS_PATH
        self.assertTrue(p.exists(), "general_semantics_baseline_results.json missing")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(d["protocol"]["tasks_sha256"], gs.sha256_file(gs.TASKS_PATH))
        self.assertEqual(d["protocol"]["config_sha256"], gs.sha256_file(gs.CONFIG_PATH))
        self.assertEqual(d["tasks_audit"]["n_tasks"], 444)
        self.assertEqual(set(d["baselines"]), {"cloze_open", "cloze_mc", "paraphrase", "lm_block"})
        mc = d["baselines"]["cloze_mc"]
        for b in ("base_lm", "bigram", "trigram", "bm25_note", "shuffled_memory", "oracle_context"):
            self.assertIn(b, mc["baselines"])
        self.assertEqual(len(mc["baselines"]["base_lm"]["rows"]), 144)
        self.assertIn("oracle_ceiling", mc)
        self.assertEqual(mc["oracle_ceiling"]["n_valid"], 144)
        self.assertGreater(mc["oracle_ceiling"]["oracle_context_acc"],
                           mc["baselines"]["base_lm"]["acc"])
        o = d["baselines"]["cloze_open"]["baselines"]
        for b in ("base_lm", "bigram", "trigram", "bm25_note", "shuffled_memory", "oracle_context"):
            self.assertIn(b, o)
        self.assertIn("paired_diff_ci", mc["baselines"]["bigram"])
        self.assertIn("mcnemar_p", mc["baselines"]["bigram"])
        blk = d["baselines"]["lm_block"]["baselines"]["base_lm"]
        self.assertIn("bpb", blk)
        self.assertEqual(blk["n_tokens"], 12 * 1020)
        leg = d["frozen_legacy_reference"]
        self.assertTrue(leg["task_file_matches_sidecar"])
        self.assertEqual(leg["recorded"]["base_k"], 158)
        self.assertEqual(leg["recorded"]["n"], 280)
        prov = d["provenance"]
        self.assertTrue(prov["lora_loaded"])
        self.assertTrue(Path(prov["checkpoint"]).exists())


@unittest.skipUnless(os.environ.get("GS_RUN_SLOW") == "1",
                     "set GS_RUN_SLOW=1 to run the ~45s rebuild-determinism check")
class TestSlowRebuild(unittest.TestCase):
    def test_builder_check_reproduces_frozen_tasks(self):
        import build_general_semantics as b
        old = sys.argv
        sys.argv = ["build_general_semantics.py", "--check"]
        try:
            b.main()
        finally:
            sys.argv = old


if __name__ == "__main__":
    unittest.main()
