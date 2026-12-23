"""Tests for open-vocabulary natural-context memory-token bank (card t_92a3ece0)."""
import json
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import general_semantics as gs
import memory_tokens_openvocab as mto
from memory_tokens import MemoryTokenBank, load_memory_token_bank, save_memory_token_bank
from train_cortex import build_model


def tiny_v2():
    cfg = {"vocab_size": 64, "d_model": 32, "n_layers": 2, "n_heads": 2,
           "n_kv_heads": 2, "d_ff": 64, "ctx": 64, "arch": "v2",
           "norm": "rmsnorm", "mlp": "gelu", "pos_emb": "rope", "dropout": 0.0}
    torch.manual_seed(0)
    return build_model(cfg)


class TestOpenVocabScoring(unittest.TestCase):
    def test_no_bank_scores_match_direct_forward(self):
        model = tiny_v2().eval()
        for p in model.parameters():
            p.requires_grad_(False)
        bank = MemoryTokenBank(32, n_tokens=4, rank=8, max_pos=512).eval()
        exs = [
            {"mem_ids": None, "mem_mask": None, "zero_mem": False,
             "q_ids": [1, 2, 3, 4], "target_ids": [5]},
            {"mem_ids": None, "mem_mask": None, "zero_mem": False,
             "q_ids": [1, 2, 3, 4, 5, 6], "target_ids": [7, 8]},
        ]
        scores = mto.score_examples(model, bank, exs, torch.device("cpu"),
                                    batch_size=2, use_bank=False)
        for ex, sc in zip(exs, scores):
            _, lg = model.hidden_logits(ex["q_ids"])
            k = len(ex["target_ids"])
            P = len(ex["q_ids"]) - k + 1
            sl = lg[P - 1:P - 1 + k].float()
            lp = torch.log_softmax(sl, -1)
            nll = float(-sum(float(lp[i, t]) for i, t in enumerate(ex["target_ids"])))
            self.assertAlmostEqual(sc["nll"], nll, places=4)
            self.assertEqual(sc["pred_ids"], [int(x) for x in sl.argmax(-1)])

    def test_bank_scores_match_direct_memory_forward(self):
        from memory_tokens import forward_query_with_memory
        model = tiny_v2().eval()
        for p in model.parameters():
            p.requires_grad_(False)
        bank = MemoryTokenBank(32, n_tokens=4, rank=8, max_pos=512).eval()
        exs = [
            {"mem_ids": [9, 10, 11], "mem_mask": [True, True, True],
             "zero_mem": False, "q_ids": [1, 2, 3], "target_ids": [5]},
            {"mem_ids": [12, 13], "mem_mask": [True, False], "zero_mem": False,
             "q_ids": [1, 2, 3, 4], "target_ids": [6, 7]},
        ]
        scores = mto.score_examples(model, bank, exs, torch.device("cpu"),
                                    batch_size=2, use_bank=True)
        for ex, sc in zip(exs, scores):
            L = len(ex["mem_ids"])
            m = torch.zeros(1, L, dtype=torch.long)
            mm = torch.zeros(1, L, dtype=torch.bool)
            m[0, :L] = torch.tensor(ex["mem_ids"])
            mm[0, :L] = torch.tensor(ex["mem_mask"])
            with torch.no_grad():
                mem = bank.write(model.tok_emb(m), mask=mm)
                q = torch.tensor([ex["q_ids"]])
                logits = forward_query_with_memory(model, q, mem)[0]
            k = len(ex["target_ids"])
            P = len(ex["q_ids"]) - k + 1
            K = bank.n_tokens
            sl = logits[K + P - 1:K + P - 1 + k].float()
            lp = torch.log_softmax(sl, -1)
            nll = float(-sum(float(lp[i, t]) for i, t in enumerate(ex["target_ids"])))
            self.assertAlmostEqual(sc["nll"], nll, places=4)
            self.assertEqual(sc["pred_ids"], [int(x) for x in sl.argmax(-1)])

    def test_gradients_flow_open_vocab(self):
        model = tiny_v2().eval()
        for p in model.parameters():
            p.requires_grad_(False)
        bank = MemoryTokenBank(32, n_tokens=4, rank=8, max_pos=512)
        batch = [{"mem_ids": [9, 10, 11], "mem_mask": None, "zero_mem": False,
                  "q_ids": [1, 2, 3, 4], "target_ids": [5]}]
        q, pos, tgt, _ = mto.collate_examples(batch, torch.device("cpu"))
        mem = mto.write_memories(bank, model, batch, torch.device("cpu"))
        pos = pos + bank.n_tokens
        logits = mto.target_logits(model, mem, q, pos)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)
        loss.backward()
        grads = [p.grad for p in bank.parameters() if p.grad is not None]
        self.assertTrue(grads and any(float(g.abs().sum()) > 0 for g in grads))


class TestOpenVocabPairBuilder(unittest.TestCase):
    def test_target_span_is_arbitrary_word_not_place_pool(self):
        tok = gs.get_tokenizer()
        ids = tok.encode(" The yellow lantern glowed beside the narrow doorway silently.",
                         add_special_tokens=False).ids
        found = []
        for i in range(len(ids)):
            got = mto.target_span_from_stream(tok, ids, i)
            if got:
                found.append(got[0])
        self.assertIn("lantern", found)
        self.assertTrue(set(found).isdisjoint({"chest", "castle", "village"}))
        for w in found:
            self.assertTrue(w.islower() and len(w) >= 5)
            self.assertEqual(gs.decode(tok.encode(" " + w, add_special_tokens=False).ids).strip(), w)

    def test_natural_pairs_context_separation_and_determinism(self):
        tok = gs.get_tokenizer()
        text = (" She carefully described the ancient doorway beyond the orchard, "
                "and the stubborn lantern remained beside the quiet meadow. ") * 40
        ids = tok.encode(text, add_special_tokens=False).ids
        pairs1, _ = mto.build_natural_pairs(tok, ids, 6, ctx_len=16, seed=7)
        pairs2, _ = mto.build_natural_pairs(tok, ids, 6, ctx_len=16, seed=7)
        self.assertEqual(len(pairs1), 6)
        self.assertEqual([p["answer_ids"] for p in pairs1], [p["answer_ids"] for p in pairs2])
        for p in pairs1:
            self.assertTrue(1 <= len(p["answer_ids"]) <= 3)
            self.assertTrue(20 <= len(p["prompt_ids"]) <= 160)
            self.assertTrue(1 <= len(p["mem_ids"]) <= 16)
            # prompt never contains the answer token ids (no copy shortcut in training pairs)
            self.assertTrue(set(p["answer_ids"]).isdisjoint(set(p["prompt_ids"])))

    def test_max_pos_roundtrip(self):
        import shutil, tempfile
        bank = MemoryTokenBank(32, n_tokens=4, rank=8, max_pos=512).eval()
        tmp = Path(tempfile.mkdtemp(prefix="bb_mto_"))
        try:
            save_memory_token_bank(tmp / "b.pt", bank, meta={"unit": True})
            b2, meta = load_memory_token_bank(tmp / "b.pt")
            self.assertTrue(meta.get("unit"))
            self.assertEqual(b2.max_pos, 512)
            self.assertEqual(b2.pool_pos.numel(), 512)
            x = torch.randn(1, 7, 32)
            self.assertTrue(torch.allclose(bank.write(x), b2.write(x), atol=1e-6))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestOpenVocabArtifactAndProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = json.loads((ROOT / "memory_tokens_openvocab_results.json").read_text(encoding="utf-8"))
        cls.bank_path = ROOT / cls.res["bank_path"]

    @unittest.skipUnless((ROOT / "runs/metal_16k/memory_token_bank_openvocab.pt").exists(),
                         "local checkpoint artifact not present (large .pt files are gitignored)")
    def test_artifact_exists_and_small(self):
        self.assertTrue(self.bank_path.exists())
        self.assertLess(self.res["bank_params"], 1_000_000)
        self.assertEqual(self.res["bank_sha256"], gs.sha256_file(self.bank_path))
        bank, meta = load_memory_token_bank(self.bank_path, device="cpu")
        self.assertEqual(bank.max_pos, 512)
        self.assertTrue(meta.get("open_vocab"))
        self.assertEqual(int(bank.n_tokens), self.res["config"]["n_tokens"])

    def test_frozen_benchmark_untouched_and_base_reproduced(self):
        meta = json.loads(gs.TASKS_META_PATH.read_text(encoding="utf-8"))
        self.assertEqual(gs.sha256_file(gs.TASKS_PATH), meta["tasks_sha256"])
        self.assertEqual(self.res["frozen_protocol"]["suite"], gs.SUITE_NAME)
        self.assertTrue(self.res["frozen_protocol"]["frozen_tasks_unchanged"])
        self.assertTrue(self.res["frozen_protocol"]["frozen_cortex_unchanged"])
        for fam in ("cloze_open", "cloze_mc", "paraphrase"):
            chk = self.res["base_recompute_vs_frozen"][fam]
            self.assertEqual(chk["matched_rows"], 144)
            self.assertEqual(chk["correct_mismatches"], 0)
            self.assertLess(chk["max_abs_nll_diff"], 1e-3)

    def test_evaluation_covers_methods_and_honest_controls(self):
        for fam in ("cloze_open", "cloze_mc", "paraphrase"):
            fo = self.res["results"][fam]
            for m in mto.METHODS:
                self.assertIn(m, fo)
                self.assertEqual(fo[m]["n"], 144)
            self.assertIn("rows", fo["memory_tokens"])
            self.assertIn("content_controls", self.res)
            self.assertIn(fam, self.res["content_controls"])
            self.assertIn("vs_wrongbook", self.res["content_controls"][fam])
            self.assertIn("vs_null", self.res["content_controls"][fam])
        # key test is reported honestly either way; require explicit verdict
        kt = self.res["key_test"]
        self.assertIn("verdict", kt)
        self.assertIn("verdict_vs_base", kt)
        self.assertIn("content_specific", kt["cloze_open"])
        # no shared answer pool: all 144 gold words unique
        self.assertEqual(self.res["stratified"]["cloze_open"]["memory_tokens"]
                         ["answer_tokens"]["1"]["n"] +
                         self.res["stratified"]["cloze_open"]["memory_tokens"]
                         ["answer_tokens"].get("2", {}).get("n", 0) +
                         self.res["stratified"]["cloze_open"]["memory_tokens"]
                         ["answer_tokens"].get("3", {}).get("n", 0), 144)


if __name__ == "__main__":
    unittest.main()
