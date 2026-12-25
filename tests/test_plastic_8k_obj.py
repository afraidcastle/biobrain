"""CPU unit tests for the 6L/8k objective repair module (card t_14581379)."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import plastic_8k as p8  # noqa: E402
import plastic_8k_obj as obj  # noqa: E402


class TestConfigAndRefs(unittest.TestCase):
    def test_config_mirror_matches_constants(self):
        p = ROOT / "configs" / "plastic_8k_obj.json"
        self.assertTrue(p.exists())
        cfg = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(cfg, obj.config_mirror_dict())
        self.assertEqual(cfg["schema"], "plastic_8k_obj_config_v1")
        self.assertEqual(cfg["card"], "t_14581379")
        self.assertEqual(cfg["architecture"]["params"], 13870848)
        self.assertEqual(cfg["architecture"]["arch_arm"], "p0")
        self.assertEqual(cfg["budget"]["steps"], 68359)
        self.assertEqual(cfg["budget"]["tokens_per_step"], 4096)
        self.assertEqual(cfg["budget"]["tokens_total"], 279998464)
        self.assertEqual(cfg["arms"], list(obj.ARMS))
        self.assertLessEqual(len(obj.ARMS), 4)
        self.assertEqual(cfg["frozen_assets"], obj.FROZEN)
        self.assertEqual(cfg["parent"]["parent_lam_ep"], 1.0)
        self.assertEqual(cfg["optim"]["lr"], p8.LR)
        self.assertEqual(cfg["optim"]["lr_min"], p8.LR_MIN)
        self.assertEqual(cfg["optim"]["warmup"], p8.WARMUP)

    def test_arm_specs_budget_and_lambdas(self):
        self.assertEqual(obj.ARMS, ("obj-ntp-only", "obj-ep-0.0", "obj-ep-0.01", "obj-ep-0.1"))
        self.assertEqual([obj.ARM_SPECS[a]["lam_ep"] for a in obj.ARMS], [0.0, 0.0, 0.01, 0.1])
        self.assertEqual(obj.ARM_SPECS["obj-ntp-only"]["mix"], "ntp16")
        self.assertEqual(obj.ARM_SPECS["obj-ntp-only"]["ntp_targets_per_step"], 4096)
        self.assertEqual(obj.ARM_SPECS["obj-ntp-only"]["episode_stream_tokens_per_step"], 0)
        for a in ("obj-ep-0.0", "obj-ep-0.01", "obj-ep-0.1"):
            s = obj.ARM_SPECS[a]
            self.assertEqual(s["mix"], "parent_50_50")
            self.assertEqual(s["ntp_targets_per_step"], 2048)
            self.assertEqual(s["episode_stream_tokens_per_step"], 2048)
        for a in obj.ARMS:
            s = obj.ARM_SPECS[a]
            self.assertEqual(s["ntp_targets_per_step"] + s["episode_stream_tokens_per_step"],
                             obj.TOKENS_PER_STEP)
            self.assertEqual(obj.objective_cfg(a)["tokens_total"], 279998464)
            self.assertEqual(obj.objective_cfg(a)["steps"], 68359)
        self.assertEqual(obj.TOKENS_TOTAL, 279998464)
        self.assertNotIn("p0", obj.ARMS)  # parent lambda=1.0 reference is read-only, not an arm

    def test_frozen_ruler_and_parent_reference(self):
        tasks, meta, by_fam, tsha = p8.load_dev_tasks()
        self.assertEqual(tsha, obj.FROZEN["dev_tasks_sha256"])
        self.assertTrue(tsha.startswith("013f9f75d411f01f"))
        self.assertEqual(len(tasks), 696)
        refs = obj.refs_check(write=False)
        self.assertTrue(refs["ok"])
        self.assertEqual(refs["checks"]["dev_ruler"]["n_tasks"], 696)
        self.assertTrue(refs["checks"]["parent_reference_files"]["ok"])
        self.assertEqual(refs["checks"]["parent_eval"]["families"]["lm_block"]["got"]["bpb"], 2.09935)
        self.assertEqual(refs["checks"]["parent_val"]["checks"]["val_nll_ok"], True)


class TestArchitecture(unittest.TestCase):
    def test_model_matches_parent_p0_and_cortex_init(self):
        from train_cortex import CortexLM
        obj.p8.seed_all(obj.SEED)
        m, cfg = obj.build_model(seed=obj.SEED)
        self.assertEqual(m.num_params(), 13870848)
        self.assertEqual(len(m.plastic), 0)
        self.assertEqual(m.kind, "none")
        self.assertTrue(torch.equal(m.head.weight, m.tok_emb.weight))
        obj.p8.seed_all(obj.SEED)
        ref, cfg_ref = p8.build_model("p0", seed=obj.SEED)
        sd, sdref = m.state_dict(), ref.state_dict()
        self.assertEqual(set(sd), set(sdref))
        for k in sdref:
            self.assertTrue(torch.equal(sd[k], sdref[k]), f"differs from parent p0 at {k}")
        obj.p8.seed_all(obj.SEED)
        ct = CortexLM({k: cfg[k] for k in ("vocab_size", "d_model", "n_layers", "n_heads", "d_ff",
                                          "ctx", "dropout")})
        sdct = ct.state_dict()
        for k in sdct:
            self.assertTrue(torch.equal(sd[k], sdct[k]), f"differs from CortexLM at {k}")
        mt, _ = obj.build_model(seed=obj.SEED, tiny=True)
        self.assertEqual(mt.kind, "none")
        self.assertLess(mt.num_params(), m.num_params())
        del m, ref, ct, mt

    def test_derived_anchor_windows_layout(self):
        win_row = [[100 + j, 1000 + j] for j in range(8)] + [[5000, 77], [9000, 78]]
        der = obj.derived_anchor_windows(win_row)
        self.assertEqual(len(der), 8)
        self.assertEqual([o for o, _ in der],
                         [5000, 5256, 5512, 5768, 9000, 9256, 9512, 9768])
        self.assertTrue(all(b == 77 for _, b in der[:4]))
        self.assertTrue(all(b == 78 for _, b in der[4:]))


class TestObjectiveStep(unittest.TestCase):
    def _synthetic(self):
        rng = np.random.default_rng(3)
        mm = rng.integers(0, 500, size=8192, dtype=np.uint16)
        n_ep = 4
        kind = np.array([0, 1, 0, 1], dtype=np.int8)
        off = np.zeros(n_ep, dtype=np.int32)
        q = np.zeros(n_ep, dtype=np.int16)
        p = np.zeros(n_ep, dtype=np.int16)
        L = np.array([2, 1, 1, 2], dtype=np.int8)
        gold = np.zeros((n_ep, 3), dtype=np.int16)
        for i in range(n_ep):
            q[i] = 900
            for j in range(L[i]):
                gold[i, j] = int(mm[900 + j])
            if kind[i] == 0:
                p[i] = 400
                mm[400:400 + 3] = mm[900:903]
            else:
                p[i] = 850
                mm[850:850 + 3] = mm[900:903]
        eps = {"kind": kind, "off": off, "q": q, "p": p, "L": L, "gold": gold}
        win_row = [[200 + 300 * j, 1000 + j] for j in range(8)] + [[4000, 55], [5000, 56]]
        return mm, win_row, eps

    def test_parent_equivalence_lambda_linearity_and_grads(self):
        mm, win_row, eps = self._synthetic()
        dev = torch.device("cpu")
        obj.p8.seed_all(obj.SEED)
        model, _ = obj.build_model(seed=obj.SEED, tiny=True, device=dev)
        base = {k: v.detach().clone() for k, v in model.state_dict().items()}

        def reset():
            model.load_state_dict(base)
            model.train()
            model.zero_grad(set_to_none=True)

        # parent equivalence at lambda_ep = 1.0 (loss, CE terms, grad)
        reset()
        p_loss_t, p_info = p8.train_step_loss(model, mm, win_row, eps, 0, dev)
        p_loss_t.backward()
        p_loss = float(p_loss_t.detach())
        pg = {n: (p.grad.detach().clone() if p.grad is not None else None)
              for n, p in model.named_parameters()}
        reset()
        o_loss_t, o_info = obj.obj_step_loss(model, mm, win_row, eps, 0, dev,
                                             arm="obj-ep-0.01", lam_ep=1.0)
        o_loss_t.backward()
        og = {n: (p.grad.detach().clone() if p.grad is not None else None)
              for n, p in model.named_parameters()}
        self.assertAlmostEqual(float(o_loss_t.detach()), p_loss, places=5)
        self.assertAlmostEqual(o_info["ce_ntp"], p_info["ce_ntp"], places=5)
        self.assertAlmostEqual(o_info["ce_ep"], p_info["ce_ep"], places=5)
        self.assertEqual(o_info["ep_n_scored"], p_info["ep_n_scored"])
        for k in pg:
            if pg[k] is None:
                self.assertIsNone(og[k])
            else:
                self.assertLess(float((pg[k] - og[k]).abs().max()), 1e-6, k)

        # lambda linearity + zero gradient at lambda 0 + flow at positive lambda
        reset()
        l0, i0 = obj.obj_step_loss(model, mm, win_row, eps, 0, dev, arm="obj-ep-0.0")
        l0.backward()
        g0 = {n: (p.grad.detach().clone() if p.grad is not None else None)
              for n, p in model.named_parameters()}
        self.assertAlmostEqual(float(l0.detach()), i0["ce_ntp"], places=6)
        self.assertEqual(i0["lam_ep"], 0.0)
        # pure NTP gradient (manual 8-window forward)
        reset()
        xs = np.stack([np.asarray(mm[int(w[0]):int(w[0]) + obj.CTX], dtype=np.int64)
                       for w in win_row[:8]])
        ys = np.stack([np.asarray(mm[int(w[0]) + 1:int(w[0]) + obj.CTX + 1], dtype=np.int64)
                       for w in win_row[:8]])
        lg, _h, _s, _l = model.forward_chunk(torch.from_numpy(xs), state=None)
        ce = F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), torch.from_numpy(ys).reshape(-1))
        ce.backward()
        gn = {n: (p.grad.detach().clone() if p.grad is not None else None)
              for n, p in model.named_parameters()}
        for k in g0:
            self.assertLess(float((g0[k] - gn[k]).abs().max()), 1e-6, k)
        # lambda 0.01 / 0.1 losses = ce_ntp + lam * ce_ep
        for arm, lam in (("obj-ep-0.01", 0.01), ("obj-ep-0.1", 0.1)):
            reset()
            l, inf = obj.obj_step_loss(model, mm, win_row, eps, 0, dev, arm=arm)
            self.assertAlmostEqual(float(l.detach()), inf["ce_ntp"] + lam * inf["ce_ep"], places=5)
            self.assertEqual(inf["ce_long"] is not None, True)
            self.assertEqual(inf["ce_short"] is not None, True)
            self.assertTrue(0.0 <= inf["ep_tok_acc"] <= 1.0)
            self.assertTrue(0.0 <= inf["ep_span_acc"] <= 1.0)
            self.assertEqual(inf["ntp_targets"], 2048)
            self.assertEqual(inf["episode_stream_tokens"], 2048)
        reset()
        l1, _i1 = obj.obj_step_loss(model, mm, win_row, eps, 0, dev, arm="obj-ep-0.1")
        l1.backward()
        g1 = {n: (p.grad.detach().clone() if p.grad is not None else None)
              for n, p in model.named_parameters()}
        mx = max(float((g1[k] - g0[k]).abs().max()) for k in g0
                 if g1[k] is not None and g0[k] is not None)
        self.assertGreater(mx, 1e-7)

        # obj-ntp-only == manual 16-window NTP CE
        reset()
        lo_t, io = obj.obj_step_loss(model, mm, win_row, eps, 0, dev, arm="obj-ntp-only")
        lo_t.backward()
        self.assertEqual(io["ntp_targets"], 4096)
        self.assertEqual(io["episode_stream_tokens"], 0)
        self.assertIsNone(io["ce_ep"])
        self.assertIsNone(io["ep_tok_acc"])
        pairs = [(int(win_row[j][0]), int(win_row[j][1])) for j in range(8)] + \
            obj.derived_anchor_windows(win_row)
        reset()
        xs = np.stack([np.asarray(mm[o:o + obj.CTX], dtype=np.int64) for o, _ in pairs])
        ys = np.stack([np.asarray(mm[o + 1:o + obj.CTX + 1], dtype=np.int64) for o, _ in pairs])
        lg, _h, _s, _l = model.forward_chunk(torch.from_numpy(xs), state=None)
        ce = F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), torch.from_numpy(ys).reshape(-1))
        self.assertAlmostEqual(float(lo_t.detach()), float(ce.detach()), places=6)
        del model

    def test_objective_checks_real_step(self):
        mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
        win = p8.load_windows()
        eps = p8.load_episodes()
        checks = obj.objective_checks(mm, win["steps_data"][0], eps, torch.device("cpu"))
        self.assertTrue(checks["all_ok"])
        self.assertEqual(checks["parent_equivalence_lam1"]["max_grad_abs_diff"], 0.0)
        self.assertEqual(checks["zero_episode_grad_at_lam0"]["max_grad_abs_diff_vs_pure_ntp"], 0.0)
        self.assertGreater(checks["episode_gradient_flows_lam0.1"]["max_grad_abs_diff_vs_lam0"], 0.0)
        self.assertEqual(checks["ntp_only_16w_equivalence"]["ntp_targets"], 4096)


class TestEpisodeProbe(unittest.TestCase):
    def test_probe_build_deterministic_and_valid(self):
        m1 = obj.build_probe()
        d1 = np.load(obj.PROBE_PATH, allow_pickle=False)
        a1 = {k: d1[k].copy() for k in d1.files}
        d1.close()
        m2 = obj.build_probe()
        d2 = np.load(obj.PROBE_PATH, allow_pickle=False)
        a2 = {k: d2[k].copy() for k in d2.files}
        d2.close()
        self.assertEqual(m1["n_episodes"], 128)
        self.assertEqual(m1["n_long"], 64)
        self.assertEqual(m1["n_short"], 64)
        for k in ("kind", "off", "q", "p", "L", "gold", "draws"):
            self.assertTrue(np.array_equal(a1[k], a2[k]), k)
        self.assertGreaterEqual(int(a1["draws"].min()), 1)
        self.assertEqual(int((a1["kind"] == 0).sum()), 64)
        self.assertEqual(int((a1["kind"] == 1).sum()), 64)
        self.assertTrue(bool(((a1["L"] >= 1) & (a1["L"] <= 3)).all()))
        self.assertTrue(bool((a1["q"] >= p8.EP_Q_MIN).all()))
        # geometry: long distance 300-1000 outside final chunk; short 8-186 inside final chunk
        for i in range(len(a1["off"])):
            q, pp, L, kind = int(a1["q"][i]), int(a1["p"][i]), int(a1["L"][i]), int(a1["kind"][i])
            self.assertLessEqual(pp + L, q)
            if kind == 0:
                self.assertTrue(300 <= q - pp <= 1000)
                self.assertLessEqual(pp + L, 768)
            else:
                self.assertTrue(8 <= q - pp <= 186)
                self.assertGreaterEqual(pp, 768)
        # report the independent audit result recorded in audit_obj.json if present
        audit_path = obj.AUDIT_PATH
        if audit_path.exists():
            au = json.loads(audit_path.read_text(encoding="utf-8"))
            self.assertTrue(au["probe"]["ok"])
            self.assertEqual(au["probe"]["overlap_with_train_anchor_streams"], 0)
            self.assertEqual(au["probe"]["heldout_shingle_hits"], 0)
            self.assertEqual(au["leakage"]["n_windows_with_heldout_shingle"], 0)
            self.assertEqual(au["leakage"]["n_episode_anchors_with_heldout_shingle"], 0)

    def test_probe_eval_tiny_model(self):
        probe = obj.load_probe()
        mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
        obj.p8.seed_all(obj.SEED)
        model, _ = obj.build_model(seed=obj.SEED, tiny=True, device=torch.device("cpu"))
        res = obj.eval_episode_probe(model, mm, probe, torch.device("cpu"), batch=32, use_amp=False)
        self.assertEqual(res["n_episodes"], 128)
        for key in ("overall", "long", "short"):
            r = res[key]
            self.assertTrue(math.isfinite(r["ce_per_token"]))
            self.assertTrue(0.0 <= r["tok_top1"] <= 1.0)
            self.assertTrue(0.0 <= r["span_exact"] <= 1.0)
        self.assertEqual(res["long"]["n_episodes"], 64)
        self.assertEqual(res["short"]["n_episodes"], 64)
        self.assertIn("unigram", res)
        self.assertTrue(math.isfinite(res["unigram"]["overall"]["ce_per_token"]))
        self.assertGreater(res["unigram"]["overall"]["ce_per_token"], 3.0)
        self.assertGreater(res["overall"]["ce_per_token"], 1.0)
        del model


class TestTrainAndGuards(unittest.TestCase):
    def test_tiny_train_writes_artifacts_and_eval_guard(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "tiny-arm"
            ns = SimpleNamespace(arm="obj-ep-0.1", budget="full", resume=False, max_steps=2,
                                 max_seconds=None, log_every=1, val_every=0,
                                 out_dir=str(out_dir), device="cpu", tiny=True)
            tr = obj.train_cmd(ns)
            self.assertEqual(tr["step"], 2)
            self.assertTrue(tr["completed"])  # custom 2-step target reached
            self.assertFalse(tr["preregistered"])
            self.assertTrue((out_dir / "ckpt.pt").exists())
            self.assertTrue((out_dir / "train_log.jsonl").exists())
            self.assertTrue((out_dir / "run_meta.json").exists())
            # a partial / tiny checkpoint must never be evaluable as full evidence
            with self.assertRaises(RuntimeError):
                obj._load_full_ckpt(out_dir / "ckpt.pt")
            log = [json.loads(l) for l in (out_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(log[0]["lam_ep"], 0.1)
            self.assertEqual(log[0]["ntp_targets"], 2048)
            self.assertIn("ep_tok_acc", log[0])
            self.assertIn("ce_ep", log[0])


class TestSummarizeSynthetic(unittest.TestCase):
    N_BOOKS = 8
    N_ITEMS = 12

    def _make_world(self, td: Path, arm_bpb: dict, arm_short_span: dict):
        rng = np.random.default_rng(11)

        def fam_rows(fam, correct_p, bpb_map):
            out = {}
            for ti, arm in enumerate(["parent"] + list(obj.ARMS)):
                rows = []
                for bi in range(self.N_BOOKS):
                    for i in range(self.N_ITEMS):
                        id_ = f"{fam}:pg{bi}:{i:02d}"
                        if fam == "lm_block":
                            nll = float(bpb_map[arm]) * math.log(2) * 3.705
                            rows.append({"id": id_, "book": f"pg{bi}", "n_tokens": 64,
                                         "nll": nll * 64, "nll_per_token": nll,
                                         "bpb": float(bpb_map[arm]), "top1": 0.3})
                        else:
                            r = np.random.default_rng(bi * 1000 + i * 17 + ti)
                            corr = int(r.random() < correct_p(arm))
                            rows.append({"id": id_, "book": f"pg{bi}", "correct": corr,
                                         "nll_per_token": float(3.0 + 0.5 * (1 - corr))})
                out[arm] = rows
            return out

        p_parent = 0.5
        p_arm = {"parent": 0.5, "obj-ntp-only": 0.75, "obj-ep-0.0": 0.72,
                 "obj-ep-0.01": 0.70, "obj-ep-0.1": 0.68}
        parent_bpb = {"parent": 2.09935}
        arm_bpb_ext = dict(parent_bpb)
        arm_bpb_ext.update(arm_bpb)
        fams = {}
        for fam in ("cloze_open", "cloze_mc", "recall_far", "recall_near"):
            fams[fam] = fam_rows(fam, lambda a, f=fam: p_arm[a], arm_bpb_ext)
        fams["lm_block"] = fam_rows("lm_block", lambda a: 0.5, arm_bpb_ext)

        def summary_of(rows, fam):
            if fam == "lm_block":
                nt = sum(r["n_tokens"] for r in rows)
                mean_nll = sum(r["nll"] for r in rows) / nt
                return {"n_blocks": len(rows), "n_tokens": nt,
                        "mean_nll_per_token": round(mean_nll, 5),
                        "bpb": round(mean_nll / math.log(2) / 3.705, 5),
                        "top1": 0.3, "bytes_per_token": 3.705}
            n = len(rows)
            c = sum(r["correct"] for r in rows)
            return {"n": n, "correct": c, "acc": round(c / n, 4),
                    "mean_nll_per_token": round(float(np.mean([r["nll_per_token"] for r in rows])), 5)}

        # ---- parent eval/val/results
        pdir = td / "parent"
        pdir.mkdir(parents=True, exist_ok=True)
        pe = {"schema": "plastic_8k_eval_v1", "arm": "p0", "params": 13870848, "added_params": 0,
              "train_step": obj.STEPS, "tasks_sha256": obj.FROZEN["dev_tasks_sha256"],
              "checkpoint_sha256": "parentckpt", "config": {"plastic_kind": "none"},
              "families": {fam: {"rows": fams[fam]["parent"], "summary": summary_of(fams[fam]["parent"], fam)}
                           for fam in p8.FAMILIES}}
        (pdir / "eval_p0.json").write_text(json.dumps(pe), encoding="utf-8")
        pv = {"schema": "plastic_8k_val_v1", "arm": "p0", "step": obj.STEPS,
              "val_nll": 5.288773, "val_bpb": 2.0594, "val_top1": 0.15068,
              "n_tokens": 245760, "val_bin_sha256": obj.FROZEN["val_bin_sha256"],
              "checkpoint_sha256": "parentckpt"}
        (pdir / "val_p0.json").write_text(json.dumps(pv), encoding="utf-8")
        pr = {"schema": "plastic_8k_results_v1", "card": "t_b68d52d0", "seed": obj.SEED,
              "dev_tasks_sha256": obj.FROZEN["dev_tasks_sha256"],
              "arms": {"p0": {"summaries": {"lm_block": {"bpb": 2.09935}}}},
              "bars": {"verdict": "NULL"}}
        (pdir / "results.json").write_text(json.dumps(pr), encoding="utf-8")

        # ---- arm artifacts
        full = td / "full"
        for arm in obj.ARMS:
            adir = full / arm
            adir.mkdir(parents=True, exist_ok=True)
            (full / "evals").mkdir(parents=True, exist_ok=True)
            (full / "val").mkdir(parents=True, exist_ok=True)
            (full / "probes").mkdir(parents=True, exist_ok=True)
            ck = f"ck_{arm}"
            ev = {"schema": "plastic_8k_obj_eval_v1", "arm": arm, "objective": obj.objective_cfg(arm),
                  "params": 13870848, "added_params": 0, "checkpoint_sha256": ck,
                  "train_step": obj.STEPS, "tasks_sha256": obj.FROZEN["dev_tasks_sha256"],
                  "config": {"plastic_kind": "none"},
                  "families": {fam: {"rows": fams[fam][arm], "summary": summary_of(fams[fam][arm], fam)}
                               for fam in p8.FAMILIES}, "elapsed_s": 1.0}
            (full / "evals" / f"eval_{arm}.json").write_text(json.dumps(ev), encoding="utf-8")
            vb = round(float(arm_bpb[arm]) * 0.98, 4)
            val = {"schema": "plastic_8k_obj_val_v1", "arm": arm, "step": obj.STEPS,
                   "objective": obj.objective_cfg(arm), "checkpoint_sha256": ck,
                   "val_nll": round(vb * math.log(2) * 3.705, 6), "val_bpb": vb, "val_top1": 0.25,
                   "n_tokens": 245760, "val_bin_sha256": obj.FROZEN["val_bin_sha256"]}
            (full / "val" / f"val_{arm}.json").write_text(json.dumps(val), encoding="utf-8")
            se = float(arm_short_span[arm])
            probe = {"schema": "plastic_8k_obj_probe_eval_v1", "arm": arm, "n_episodes": 128,
                     "objective": obj.objective_cfg(arm), "checkpoint_sha256": ck,
                     "train_step": obj.STEPS,
                     "overall": {"n_episodes": 128, "n_tokens": 250, "ce_per_token": 5.0,
                                 "tok_top1": se, "span_exact": se},
                     "long": {"n_episodes": 64, "n_tokens": 125, "ce_per_token": 8.5,
                              "tok_top1": 0.0, "span_exact": 0.0},
                     "short": {"n_episodes": 64, "n_tokens": 125, "ce_per_token": 2.0,
                               "tok_top1": se, "span_exact": se},
                     "unigram": {"overall": {"n_tokens": 250, "ce_per_token": 8.7, "tok_top1": 0.03},
                                 "long": {"n_tokens": 125, "ce_per_token": 8.7, "tok_top1": 0.03},
                                 "short": {"n_tokens": 125, "ce_per_token": 8.7, "tok_top1": 0.03}},
                     "elapsed_s": 1.0}
            (full / "probes" / f"probe_{arm}.json").write_text(json.dumps(probe), encoding="utf-8")
            tr_ = {"schema": "plastic_8k_obj_train_v1", "arm": arm, "objective": obj.objective_cfg(arm),
                   "completed": True, "preregistered": True, "step": obj.STEPS,
                   "target_steps": obj.STEPS, "tokens_seen": obj.TOKENS_TOTAL,
                   "tokens_per_step": obj.TOKENS_PER_STEP, "train_seconds": 1000.0,
                   "tok_per_s": 280000.0, "peak_vram_mb": 900.0, "n_params": 13870848,
                   "n_added_params": 0, "ckpt_sha256": ck}
            (adir / "train.json").write_text(json.dumps(tr_), encoding="utf-8")
            rec = {"step": obj.STEPS, "loss": 5.0, "ce_ntp": 5.0, "ce_ep": 3.0,
                   "ce_long": 6.0, "ce_short": 1.0, "ep_tok_acc": 0.5, "ep_span_acc": 0.4}
            vrec = {"type": "val", "step": obj.STEPS, "val_nll": 5.0}
            (adir / "train_log.jsonl").write_text(json.dumps(rec) + "\n" + json.dumps(vrec) + "\n",
                                                  encoding="utf-8")
        return full, pdir

    def _run(self, arm_bpb, arm_short_span):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            full, pdir = self._make_world(tdp, arm_bpb, arm_short_span)
            old = (obj.FULL_DIR, obj.PARENT_EVAL, obj.PARENT_VAL, obj.PARENT_RESULTS,
                   obj.PARENT_P1_TRAIN, obj.OUT_JSON_FULL, obj.OUT_MD_FULL)
            obj.FULL_DIR = full
            obj.PARENT_EVAL = pdir / "eval_p0.json"
            obj.PARENT_VAL = pdir / "val_p0.json"
            obj.PARENT_RESULTS = pdir / "results.json"
            obj.PARENT_P1_TRAIN = pdir / "missing_p1.json"
            obj.OUT_JSON_FULL = tdp / "res.json"
            obj.OUT_MD_FULL = tdp / "res.md"
            try:
                res = obj.summarize_cmd(SimpleNamespace(budget="full", skip_ref_verify=True))
                md = (tdp / "res.md").read_text(encoding="utf-8")
                js = json.loads((tdp / "res.json").read_text(encoding="utf-8"))
            finally:
                (obj.FULL_DIR, obj.PARENT_EVAL, obj.PARENT_VAL, obj.PARENT_RESULTS,
                 obj.PARENT_P1_TRAIN, obj.OUT_JSON_FULL, obj.OUT_MD_FULL) = old
            return res, js, md

    def test_adopt_candidate_when_recovered_and_episode_learned(self):
        res, js, md = self._run(
            arm_bpb={"obj-ntp-only": 1.42, "obj-ep-0.0": 1.50, "obj-ep-0.01": 1.46, "obj-ep-0.1": 1.41},
            arm_short_span={"obj-ntp-only": 0.10, "obj-ep-0.0": 0.10,
                            "obj-ep-0.01": 0.40, "obj-ep-0.1": 0.55})
        self.assertEqual(res["verdict"]["reading"], "OBJECTIVE_REPAIRED_ADOPT_CANDIDATE")
        self.assertEqual(res["verdict"]["adoption_candidate"], "obj-ep-0.1")
        self.assertTrue(res["language_health"]["obj-ep-0.1"]["language_recovered"])
        self.assertEqual(res["language_health"]["obj-ep-0.1"]["band"], "FULL_RECOVERY")
        self.assertTrue(res["episode_diagnostics"]["obj-ep-0.1"]["episode_learning_preserved"])
        self.assertEqual(res["language_health"]["parent_p0_read_only"]["lm_block_bpb"], 2.09935)
        self.assertIn("language_health", js)
        self.assertIn("Decision rule", md)

    def test_ntp_only_no_recovery_reading(self):
        res, _js, _md = self._run(
            arm_bpb={"obj-ntp-only": 2.05, "obj-ep-0.0": 2.04, "obj-ep-0.01": 2.03, "obj-ep-0.1": 2.01},
            arm_short_span={"obj-ntp-only": 0.5, "obj-ep-0.0": 0.5,
                            "obj-ep-0.01": 0.5, "obj-ep-0.1": 0.5})
        self.assertEqual(res["verdict"]["reading"],
                         "NTP_ONLY_ALSO_NOT_RECOVERED_INVESTIGATE_IMPL_LR_BATCH")
        self.assertIsNone(res["verdict"]["adoption_candidate"])
        self.assertEqual(res["language_health"]["obj-ntp-only"]["band"], "NO_RECOVERY")

    def test_language_recovery_kills_episode_learning_tradeoff(self):
        res, _js, _md = self._run(
            arm_bpb={"obj-ntp-only": 1.42, "obj-ep-0.0": 1.50, "obj-ep-0.01": 1.46, "obj-ep-0.1": 1.41},
            arm_short_span={"obj-ntp-only": 0.0, "obj-ep-0.0": 0.0, "obj-ep-0.01": 0.0, "obj-ep-0.1": 0.0})
        self.assertEqual(res["verdict"]["reading"],
                         "LANGUAGE_RECOVERY_KILLS_EPISODE_LEARNING_TRADEOFF")
        self.assertTrue(res["language_health"]["obj-ntp-only"]["language_recovered"])
        self.assertEqual(res["episode_diagnostics"]["obj-ntp-only"]["episode_learning"], "EPISODES_KILLED")
        self.assertIsNone(res["verdict"]["adoption_candidate"])

    def test_partial_recovery_band_and_ntp_only_candidate(self):
        res, _js, _md = self._run(
            arm_bpb={"obj-ntp-only": 1.70, "obj-ep-0.0": 1.95, "obj-ep-0.01": 1.90, "obj-ep-0.1": 1.88},
            arm_short_span={"obj-ntp-only": 0.30, "obj-ep-0.0": 0.10,
                            "obj-ep-0.01": 0.10, "obj-ep-0.1": 0.10})
        self.assertEqual(res["language_health"]["obj-ntp-only"]["band"], "PARTIAL_RECOVERY")
        self.assertEqual(res["language_health"]["obj-ep-0.0"]["band"], "NO_RECOVERY")
        self.assertEqual(res["verdict"]["reading"], "OBJECTIVE_REPAIRED_ADOPT_CANDIDATE")
        self.assertEqual(res["verdict"]["adoption_candidate"], "obj-ntp-only")
        self.assertEqual(res["episode_diagnostics"]["obj-ep-0.1"]["episode_learning"], "EPISODES_PARTIAL")


if __name__ == "__main__":
    unittest.main()
