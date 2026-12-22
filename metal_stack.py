"""metal_stack.py — modern inference stack for the merged BioBrain model.

One frozen 16k cortex hosts multiple LoRA experts (base / sleep / task) via a
single LoRA bank (no second copy of the 33.7M backbone), a learned router reads
prompt features + cortex state to choose the expert, and a controller combines:
  * task path      -> task LoRA expert + propose/verify
  * verbatim path  -> SpanStore / exact channel (context-stable)
  * prose path     -> sleep LoRA expert + gated episodic memory (gate v2)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
from cortex_v2 import OwnBrain, find_tokenizer
from lora_bank import LoRABankModel

FEATURE_DIM = 12


def numeric_features(prompt):
    """12 cheap prompt features (task vs prose routing)."""
    s = str(prompt)
    n = max(len(s), 1)
    words = re.findall(r"[A-Za-z]+", s)
    digits = sum(c.isdigit() for c in s)
    return np.array([
        len(s) / 100.0,
        len(words) / 20.0,
        digits / 10.0,
        digits / n,
        s.count("?") / 2.0,
        1.0 if "Answer:" in s else 0.0,
        1.0 if "Sort" in s else 0.0,
        1.0 if "->" in s else 0.0,
        s.count(",") / 5.0,
        sum(c.isupper() for c in s) / n,
        sum(len(w) for w in words) / max(len(words), 1) / 10.0,
        s.count(" ") / 30.0,
    ], dtype=np.float32)


class MetalRouter:
    """Tiny MLP router over numeric prompt features (+ optional cortex state)."""

    def __init__(self, input_dim=FEATURE_DIM, hidden=24, threshold=0.5, meta=None):
        self.input_dim = int(input_dim)
        self.hidden = int(hidden)
        self.threshold = float(threshold)
        self.meta = dict(meta or {})
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden), nn.SiLU(),
            nn.Linear(self.hidden, 2))
        self.x_mean = torch.zeros(self.input_dim)
        self.x_std = torch.ones(self.input_dim)

    def _tensor(self, X):
        t = torch.tensor(np.asarray(X, dtype=np.float32))
        if t.dim() == 1:
            t = t.unsqueeze(0)
        return t

    def fit(self, X, y, steps=300, lr=1e-2, weight_decay=1e-4, seed=0):
        torch.manual_seed(int(seed))
        Xt = self._tensor(X)
        self.x_mean = Xt.mean(0)
        self.x_std = Xt.std(0).clamp_min(1e-6)
        Xz = (Xt - self.x_mean) / self.x_std
        Y = torch.tensor(np.asarray(y, dtype=np.int64).reshape(-1))
        opt = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        self.net.train()
        for _ in range(int(steps)):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(self.net(Xz), Y)
            loss.backward()
            opt.step()
        self.net.eval()
        return self

    def predict_proba(self, X):
        self.net.eval()
        with torch.inference_mode():
            Xt = self._tensor(X)
            Xz = (Xt - self.x_mean) / self.x_std
            p = torch.softmax(self.net(Xz), dim=-1)[:, 1]
        return p.cpu().numpy()

    def route(self, X):
        p = float(self.predict_proba(X)[0])
        return "task" if p >= self.threshold else "prose", p

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "kind": "metal_router_v1",
            "input_dim": self.input_dim,
            "hidden": self.hidden,
            "threshold": self.threshold,
            "meta": self.meta,
            "state_dict": self.net.state_dict(),
            "x_mean": self.x_mean,
            "x_std": self.x_std,
        }, path)
        return str(path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("kind") != "metal_router_v1":
            raise ValueError(f"not a metal router: {path}")
        r = cls(input_dim=ck["input_dim"], hidden=ck["hidden"],
                threshold=ck.get("threshold", 0.5), meta=ck.get("meta"))
        r.net.load_state_dict(ck["state_dict"])
        r.x_mean = ck["x_mean"]
        r.x_std = ck["x_std"]
        r.net.eval()
        return r


class MetalCortex:
    """OwnCortex-compatible view over one backbone + multiple LoRA experts."""

    def __init__(self, checkpoint, adapters, tokenizer_path=None, device=None):
        self.checkpoint_path = str(checkpoint)
        self.bank = LoRABankModel.load(str(checkpoint), adapters, device=device)
        self.model = self.bank.model
        self.model.eval()
        self.cfg = dict(getattr(self.model, "cfg", {}) or {})
        p = next(self.model.parameters())
        self.device = p.device
        self.d = int(self.cfg.get("d_model", self.cfg.get("d", getattr(self.model, "d", 512))))
        self.V = int(self.cfg.get("vocab_size", getattr(self.model, "vocab_size", 16384)))
        self.ctx = int(self.cfg.get("ctx", 256))
        self.max_ctx = self.ctx
        self.tok_path = find_tokenizer(self.cfg, tokenizer_path)
        self.tok = Tokenizer.from_file(str(self.tok_path))
        self.name = "metal_16k_bank"
        self.adapters = list(self.bank.adapters)
        self.active_expert = "base"
        self.lora_loaded = True
        self.lora_path = "lora_bank:" + ",".join(self.adapters)
        self.lora_meta = {"experts": list(self.adapters), "active": "base"}
        self.lora_error = None
        self.bank.set_expert("base")

    def set_expert(self, name):
        self.bank.set_expert(name)
        self.active_expert = name
        self.lora_meta = {"experts": list(self.adapters), "active": name}

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tok.decode([int(i) for i in ids])

    @torch.inference_mode()
    def hidden_logits(self, ids):
        if not torch.is_tensor(ids):
            ids = torch.tensor([int(i) for i in ids], dtype=torch.long)
        dev = next(self.model.parameters()).device
        x = ids.to(dev).long().unsqueeze(0)
        if x.shape[1] > self.max_ctx:
            x = x[:, -self.max_ctx:]
        logits, _, h = self.model(x)
        return h[0].float(), logits[0].float()

    @torch.inference_mode()
    def state_vector(self, ids):
        h, _ = self.hidden_logits(ids)
        v = h.mean(0)
        return (v / v.norm().clamp_min(1e-6)).cpu().numpy().astype(np.float32)


class MetalStack:
    """Merged runtime: single LoRA-bank cortex + learned router + 10x memory."""

    def __init__(self, checkpoint=None, memory_path=None, exact_memory_path=None,
                 span_memory_path=None, gate_artifact=None, sleep_lora=None,
                 task_lora=None, router_path=None, tokenizer_path=None,
                 device=None, use_router=True, span_min_suffix=12):
        root = ROOT
        self.checkpoint = str(checkpoint or root / "runs/abl_16k_fullkv_gelu_full/best.pt")
        adapters = {"base": None}
        if sleep_lora and Path(sleep_lora).exists():
            adapters["sleep"] = str(sleep_lora)
        elif (root / "runs/abl_16k_fullkv_gelu_full/sleep_lora.pt").exists():
            adapters["sleep"] = str(root / "runs/abl_16k_fullkv_gelu_full/sleep_lora.pt")
        if task_lora and Path(task_lora).exists():
            adapters["task"] = str(task_lora)
        elif (root / "runs/ret_lora64_replay_16k_gelu/star_lora.pt").exists():
            adapters["task"] = str(root / "runs/ret_lora64_replay_16k_gelu/star_lora.pt")
        self.cortex = MetalCortex(self.checkpoint, adapters,
                                  tokenizer_path=tokenizer_path, device=device)
        mem = Path(memory_path or root / "cortex_v2/episodic_memory_16k_x10_compressed.pt")
        exact = Path(exact_memory_path or root / "cortex_v2/episodic_memory_16k_x10_raw.pt")
        span = Path(span_memory_path or root / "cortex_v2/span_memory_16k_x10.pt")
        gate_path = Path(gate_artifact or root / "cortex_v2/memory_gate_16k_x10_compressed_v2.json")
        gate_art = json.loads(gate_path.read_text(encoding="utf-8"))
        self.gate_artifact = gate_art
        t0 = __import__("time").time()
        self.brain = OwnBrain(
            self.cortex, memory_path=mem if mem.exists() else None,
            exact_memory_path=exact if exact.exists() else None,
            span_memory_path=span if span.exists() else None,
            gate_threshold=float(gate_art.get("threshold", 0.65)),
            gate_feature=gate_art.get("feature", "margin38"),
            gate_thresholds_by_len=gate_art.get("thresholds_by_len") or None,
            span_min_suffix=int(span_min_suffix),
            allow_protected_write=False)
        self.brain_load_s = __import__("time").time() - t0
        self.router = None
        if use_router:
            rp = Path(router_path or root / "runs/metal_16k/router.pt")
            if rp.exists():
                self.router = MetalRouter.load(rp)
        self.router_path = str(router_path or root / "runs/metal_16k/router.pt")
        self.bridge_gate = None
        bp = root / "runs/metal_16k/bridge_gate.pt"
        if bp.exists():
            try:
                from bridge_readout import BridgeGate
                self.bridge_gate = BridgeGate.load(bp)
            except Exception:
                self.bridge_gate = None

    # ------------------------------------------------------------- features
    def features(self, prompt):
        base = numeric_features(prompt)
        if self.router is None or self.router.input_dim == FEATURE_DIM:
            return base
        ids = self.cortex.encode(str(prompt))
        idle = self.cortex.active_expert
        if idle != "base":
            self.cortex.set_expert("base")
        try:
            hv = self.cortex.state_vector(ids)
        finally:
            if idle != "base":
                self.cortex.set_expert(idle)
        n = self.router.input_dim - FEATURE_DIM
        return np.concatenate([base, hv[:n].astype(np.float32)])

    def route(self, prompt):
        if self.router is not None:
            x = self.features(prompt)
            kind, prob = self.router.route(x)
            return {"kind": kind, "expert": "task" if kind == "task" else "sleep",
                    "task_prob": float(prob), "router": "metal_router"}
        # fallback deterministic rule if router missing
        s = str(prompt).strip().lower()
        is_task = ("sort" in s and "smallest" in s) or s.endswith("answer:") or \
                  bool(re.search(r"\d+\s*[+\-*/]\s*\d+", s))
        return {"kind": "task" if is_task else "prose",
                "expert": "task" if is_task else "sleep",
                "task_prob": 1.0 if is_task else 0.0, "router": "fallback"}

    def prepare(self, prompt):
        """Route + set the matching LoRA expert; returns routing info."""
        r = self.route(prompt)
        if r["expert"] in self.cortex.adapters:
            self.cortex.set_expert(r["expert"])
        return r

    # ---------------------------------------------------------- inference
    @torch.inference_mode()
    def bridge_decide(self, prompt, router_task_prob=0.0):
        """Learned biology->metal bridge: use gist memory iff bridge AND gate-v2 agree."""
        if self.bridge_gate is None:
            return None
        from bridge_readout import extract_bridge_features
        ids = (self.cortex.encode(prompt) if isinstance(prompt, str)
               else [int(x) for x in prompt])
        f, payload = extract_bridge_features(
            self.cortex, self.brain, ids, router_task_prob=router_task_prob,
            return_payload=True)
        p = float(self.bridge_gate.predict_proba(f)[0])
        gate_ok = bool(payload.get("gate_ok", False))
        use = bool(p >= float(self.bridge_gate.threshold) and gate_ok)
        alpha = float(self.bridge_gate.alpha_max * p) if use else 0.0
        return {"use": use, "prob": p, "alpha": alpha, "gate_ok": gate_ok,
                "gate_score": float(payload.get("gate_score", 0.0))}

    @torch.inference_mode()
    def generate(self, prompt, tokens=48, temperature=0.75, top_k=40,
                 use_memory=True, use_span=True, use_bridge=True, **kw):
        r = self.prepare(prompt)
        gate_decision = None
        alpha = None
        bridge_info = None
        if use_memory and self.brain.episodes > 0 and r.get("kind") == "task":
            # task prompts use the task expert; episodic memory is not used
            gate_decision = (False, 0.0)
            alpha = 0.0
        elif use_memory and use_bridge and self.bridge_gate is not None:
            bridge_info = self.bridge_decide(prompt, router_task_prob=r.get("task_prob", 0.0))
            if bridge_info is not None:
                gate_decision = (bridge_info["use"], bridge_info["prob"])
                alpha = bridge_info["alpha"]
        txt = self.brain.generate_text(
            prompt, tokens=int(tokens), temperature=temperature, top_k=top_k,
            use_memory=use_memory and self.brain.episodes > 0,
            use_span=bool(use_span and self.brain.span_memory is not None),
            span_min_suffix=self.brain.span_min_suffix,
            gate_decision=gate_decision,
            alpha=(self.brain.alpha if alpha is None else alpha), **kw)
        r["bridge"] = bridge_info
        return txt, r

    # (Task proposal/verification is driven through verifier.propose_verify +
    # task_solve in chat; MetalStack exposes prepare()/generate()/exact_recall.)
