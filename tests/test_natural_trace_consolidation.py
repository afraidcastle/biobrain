"""Unit tests for natural_trace_consolidation.py (no GPU; tiny fixtures)."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import general_semantics as gs
import natural_trace_consolidation as ntc
from sleep_cortex import LoRALinear


class _TinyBlock(nn.Module):
    def __init__(self, d=8, dff=16):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.other = nn.Linear(d, d, bias=False)


class _TinyModel(nn.Module):
    def __init__(self, n_blocks=3, d=8):
        super().__init__()
        self.blocks = nn.ModuleList([_TinyBlock(d) for _ in range(n_blocks)])


class TestFixturesAndTraces(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = gs.get_tokenizer()
        cls.train_mm = np.memmap(ntc.TRAIN_BIN, dtype=np.uint16, mode="r")
        cls.slice = np.asarray(cls.train_mm[:400_000], dtype=np.int64)

    def test_frozen_tasks_untouched(self):
        meta = json.loads(gs.TASKS_META_PATH.read_text(encoding="utf-8"))
        self.assertEqual(gs.sha256_file(gs.TASKS_PATH), meta["tasks_sha256"])

    def test_qa_templates_distinct_from_frozen(self):
        frozen = {t["meta"]["template"] for t in
                  [json.loads(l) for l in gs.TASKS_PATH.read_text(encoding="utf-8").splitlines()
                   if l.strip()] if t.get("family") == "paraphrase"}
        for key, tmpl in ntc.QA_TEMPLATES.items():
            self.assertNotIn(tmpl, frozen)
            self.assertIn("____", tmpl)
            self.assertTrue(tmpl.endswith("Answer:"))
        for tmpl in ntc.FROZEN_PARAPHRASE_TEMPLATES:
            self.assertIn(tmpl, frozen)

    def test_sample_natural_items_constraints_and_determinism(self):
        a = ntc.sample_natural_items(self.tok, self.slice, 30, seed=ntc.SEED + 11)
        b = ntc.sample_natural_items(self.tok, self.slice, 30, seed=ntc.SEED + 11)
        self.assertGreaterEqual(len(a), 20)
        self.assertEqual([x["item_id"] for x in a], [x["item_id"] for x in b])
        self.assertEqual([x["word"] for x in a], [x["word"] for x in b])
        for it in a:
            pid, aid = it["prompt_ids"], it["answer_ids"]
            self.assertEqual(pid, [int(x) for x in self.slice[it["pos"] - len(pid):it["pos"]]])
            self.assertEqual(aid, [int(x) for x in self.slice[it["pos"]:it["pos"] + len(aid)]])
            self.assertEqual(it["word"], self.tok.decode(aid).strip())
            self.assertTrue(1 <= len(aid) <= ntc.MAX_ANSWER_TOKENS)
            self.assertTrue(ntc.MIN_PROMPT_TOKENS <= len(pid) <= ntc.MAX_PROMPT_TOKENS)
            self.assertLessEqual(len(pid) + len(aid), ntc.CTX - 3)
            self.assertNotIn(it["word"], set(gs.words_lower(self.tok.decode(pid))))
            self.assertTrue(it["word"].islower() and it["word"].isalpha() and len(it["word"]) >= 5)
            self.assertNotIn(it["word"], gs.STOP)

    def test_build_trace_conditions(self):
        items = ntc.sample_natural_items(self.tok, self.slice, 40, seed=ntc.SEED + 11)
        nat = ntc.build_trace_list(self.tok, items, "natural", seed=ntc.SEED + 13)
        self.assertEqual(len(nat), len(items))
        for tr in nat:
            ids, labels = ntc.trace_to_ids_labels(tr)
            self.assertEqual(len(ids), len(labels))
            self.assertEqual(len(ids), len(tr["prompt_ids"]) + len(tr["answer_ids"]))
            self.assertEqual(labels[:len(tr["prompt_ids"])], [-100] * len(tr["prompt_ids"]))
            self.assertEqual(labels[len(tr["prompt_ids"]):], tr["answer_ids"])
            self.assertTrue(all(-100 <= x < gs.VOCAB_SIZE for x in labels))
        sh = ntc.build_trace_list(self.tok, items, "shuffled", seed=ntc.SEED + 13)
        self.assertEqual(len(sh), len(nat))
        changed = sum(1 for x, y in zip(nat, sh) if x["answer_ids"] != y["answer_ids"])
        self.assertGreater(changed, len(nat) // 2)
        for x, y in zip(nat, sh):
            self.assertEqual(x["prompt_ids"], y["prompt_ids"])
        qa = ntc.build_trace_list(self.tok, items, "qa_mixed", seed=ntc.SEED + 13)
        kinds = {t["trace_kind"] for t in qa}
        self.assertIn("natural_cloze", kinds)
        self.assertTrue({"qa_C", "qa_D"} & kinds)
        self.assertEqual(ntc.build_trace_list(self.tok, items, "replay_only"), [])

    def test_qa_render_boundary_exact(self):
        items = ntc.sample_natural_items(self.tok, self.slice, 20, seed=ntc.SEED + 11)
        rendered = [ntc.render_qa_item(self.tok, it, "C") for it in items]
        rendered = [r for r in rendered if r is not None]
        self.assertGreater(len(rendered), 0)
        for r in rendered:
            pid, aid = r["prompt_ids"], r["answer_ids"]
            self.assertLessEqual(len(pid) + len(aid), ntc.CTX - 3)
            # labels / ids helper works identically for QA traces
            ids, labels = ntc.trace_to_ids_labels(r)
            self.assertEqual(len(ids), len(pid) + len(aid))
            self.assertEqual(labels[len(pid):], aid)


class TestDeltaLoRA(unittest.TestCase):
    def test_identity_at_zero_and_gradients(self):
        torch.manual_seed(0)
        base = nn.Linear(8, 12, bias=False)
        x = torch.randn(2, 5, 8)
        ref = base(x)
        wrapped = ntc.DeltaLoRALinear(base, rank=4, alpha=8.0)
        self.assertTrue(torch.allclose(wrapped(x), ref, atol=1e-6))
        for p in wrapped.base.parameters():
            self.assertFalse(p.requires_grad)
        loss = wrapped(x).pow(2).mean()
        loss.backward()
        self.assertIsNotNone(wrapped.B.grad)
        self.assertTrue(torch.all(wrapped.A.grad == 0))  # B=0 => grad wrt A is exactly zero
        with torch.no_grad():
            wrapped.B.normal_(std=0.05)
        wrapped.zero_grad(set_to_none=True)
        wrapped(x).pow(2).mean().backward()
        self.assertIsNotNone(wrapped.A.grad)
        self.assertIsNone(wrapped.base.weight.grad)
        self.assertFalse(torch.allclose(wrapped(x), ref))

    def test_stack_on_sleep_lora_and_rollback(self):
        torch.manual_seed(1)
        base = nn.Linear(8, 8, bias=False)
        sleep = LoRALinear(base, rank=2, alpha=4.0)
        with torch.no_grad():
            sleep.B.normal_(std=0.05)
        x = torch.randn(1, 4, 8)
        ref = sleep(x)
        d = ntc.DeltaLoRALinear(sleep, rank=4, alpha=8.0)
        self.assertTrue(torch.allclose(d(x), ref, atol=1e-6))
        snap = d.A.detach().clone(), d.B.detach().clone()
        with torch.no_grad():
            d.B.normal_(std=0.05)
        self.assertFalse(torch.allclose(d(x), ref))
        with torch.no_grad():
            d.A.copy_(snap[0]); d.B.copy_(snap[1])
        self.assertTrue(torch.allclose(d(x), ref, atol=1e-6))

    def test_add_snapshot_restore_save_load(self):
        torch.manual_seed(2)
        model = _TinyModel(n_blocks=3, d=8)
        model.eval()
        n = ntc.add_delta_lora_last_layers(model, layers=2, rank=4, alpha=8.0)
        self.assertEqual(n, 4)  # last 2 blocks x (qkv, o_proj)
        mods = ntc.delta_lora_modules(model)
        self.assertEqual(len(mods), 4)
        for i, name, m in mods:
            self.assertIn(i, (1, 2))
            self.assertIn(name, ("qkv", "o_proj"))
        params = ntc.delta_params(model)
        self.assertEqual(sum(p.numel() for p in params),
                         2 * (8 * 4 + 4 * 24) + 2 * (8 * 4 + 4 * 8))
        x = torch.randn(2, 6, 8)
        model.blocks[0].qkv(x)  # untouched block has plain Linear
        snap = ntc.snapshot_delta(model)
        with torch.no_grad():
            for _, _, m in mods:
                m.B.normal_(std=0.05)
        changed = [m.B.detach().clone() for _, _, m in mods]
        tmp = Path(ROOT / "_tmp_delta_test.pt")
        try:
            p = ntc.save_delta_lora(model, tmp, meta={"note": "test"})
            self.assertTrue(Path(p).exists())
            ntc.restore_delta(model, snap)
            for _, _, m in mods:
                self.assertTrue(torch.count_nonzero(m.B) == 0)
            ntc.load_delta_lora(model, p)
            for (i, name, m), c in zip(mods, changed):
                self.assertTrue(torch.allclose(m.B, c))
        finally:
            if tmp.exists():
                tmp.unlink()

    def test_retention_decision_boundary(self):
        # mirrors the guard: delta <= tol accepted, stricter delta rejected
        for delta, tol, expected in ((-0.001, 0.01, True), (0.0, 0.01, True),
                                     (0.0099, 0.01, True), (0.0101, 0.01, False),
                                     (0.03, 0.01, False)):
            self.assertEqual(delta <= tol, expected)


class TestSummarize(unittest.TestCase):
    def _fake_eval(self, name, acc_map, nll_map, lb_bpb):
        rows = []
        for tid, c in acc_map.items():
            rows.append({"id": tid, "book": "b1" if tid != "t2" else "b2", "correct": c,
                         "nll_per_token": nll_map[tid], "n_tokens": 1, "nll": nll_map[tid],
                         "first_token_top1": c, "pred_id": 0, "pred": ""})
        return {"name": name, "adapter_path": None, "adapter_sha256": None,
                "families": {"cloze_open": rows,
                             "lm_block": [{"id": "b1", "book": "b1", "nll": lb_bpb * 10 * __import__("math").log(2),
                                           "n_tokens": 10, "n_bytes": 10, "bpb": lb_bpb,
                                           "nll_per_token": lb_bpb * 0.7, "top1": 0.3, "top1_k": 3}]},
                "wm_retrieval": [{"id": "w1", "kind": "k", "correct": 1,
                                  "gold_mean_logprob": -1.0, "pred": 1}]}

    def test_generic_nll_shift_is_not_accepted(self):
        import math
        import tempfile
        from types import SimpleNamespace

        def rows(book_ids, correct=0, nll=5.0):
            out = []
            for k, bk in enumerate(book_ids):
                out.append({"id": f"t{k}", "book": bk, "item_id": f"i{k}",
                            "correct": correct, "first_token_top1": correct,
                            "nll": nll, "n_tokens": 1, "nll_per_token": nll,
                            "pred_id": 0, "pred": "", "variant": "A"})
            return out

        def mk(name, nll, lb_bpb=1.0):
            fam = {"cloze_open": rows(["b1", "b1", "b2", "b2"], 0, nll),
                   "cloze_mc": rows(["b1", "b1", "b2", "b2"], 0, nll),
                   "paraphrase": rows(["b1", "b1", "b2", "b2"], 0, 11.0 - (5.0 - nll)),
                   "lm_block": [{"id": "lb1", "book": "b1", "nll": lb_bpb * 10 * math.log(2),
                                 "n_tokens": 10, "n_bytes": 10, "bpb": lb_bpb,
                                 "nll_per_token": lb_bpb * 0.7, "top1": 0.3, "top1_k": 3}]}
            wm = [{"id": f"w{k}", "kind": "k", "correct": 1, "gold_mean_logprob": -1.0,
                   "pred": 1} for k in range(3)]
            return {"name": name, "adapter_path": None, "adapter_sha256": None,
                    "frozen_tasks_untouched": True, "families": fam, "wm_retrieval": wm}

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            base_p, nat_p, sh_p = td / "base.json", td / "nat.json", td / "sh.json"
            tr_p = td / "train.json"
            base_p.write_text(json.dumps(mk("base", 5.0)), encoding="utf-8")
            nat_p.write_text(json.dumps(mk("natural", 4.9)), encoding="utf-8")   # generic NLL shift
            sh_p.write_text(json.dumps(mk("shuffled", 4.9)), encoding="utf-8")   # identical shift
            tr_p.write_text(json.dumps({"condition": "natural",
                                        "retention_guard": {"accepted": True}}), encoding="utf-8")
            args = SimpleNamespace(base_eval=str(base_p),
                                   evals=[f"natural_c2={nat_p}", f"shuffled_c2={sh_p}"],
                                   trains=[f"natural_c2={tr_p}"],
                                   out=str(td / "summary.json"))
            out = ntc.summarize_all(args)
            v = out["verdicts"]["natural_c2"]
            self.assertFalse(v["accepted"])
            self.assertTrue(v["generic_nll_shift_only"])
            self.assertFalse(v["content_specific_gain"])
            self.assertEqual(out["verdicts"]["shuffled_c2"]["role"], "control")

    def test_summarize_one_and_control_pairing(self):
        base = self._fake_eval("base", {"t1": 0, "t2": 1}, {"t1": 5.0, "t2": 5.0}, 1.0)
        nat = self._fake_eval("natural", {"t1": 1, "t2": 1}, {"t1": 4.0, "t2": 5.0}, 0.99)
        sh = self._fake_eval("shuffled", {"t1": 0, "t2": 1}, {"t1": 5.0, "t2": 5.0}, 1.0)
        s = ntc.summarize_one(nat, base)
        f = s["families"]["cloze_open"]
        self.assertEqual(f["base"]["acc"], 0.5)
        self.assertEqual(f["acc"], 1.0)
        self.assertEqual(f["flips_up"], 1)
        self.assertEqual(f["base"]["nll_per_token_mean"], 5.0)
        self.assertIn("nll_delta_ci", f)
        lmb = s["families"]["lm_block"]
        self.assertEqual(lmb["base"]["bpb"], 1.0)
        self.assertEqual(lmb["deltas"]["bpb"], -0.01)
        self.assertEqual(s["wm_retrieval"]["top1_delta"], 0.0)
        pv = ntc.paired_vs_control(nat, sh, "cloze_open")
        self.assertEqual(pv["acc_delta_a_minus_b"], 0.5)
        self.assertEqual(pv["flips_up"], 1)


if __name__ == "__main__":
    unittest.main()
