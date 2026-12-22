"""continual.py — continuous (lifetime) self-learning for the BioBrain.

No separate training phase. Three behaviours, all persisted to bio_brain.pt:

  wake    observe(x, y): infer; if the prediction is surprising
          (1 - cos(output, target) >= surprise_threshold) or explicitly taught,
          take a small error-gated delta update and store the episode.
  sleep   consolidate(): bounded replay of stored episodes at a low learning
          rate, synaptic growth for structurally unreachable associations,
          optional conservative prune, verified on a probe set and rolled back
          if the probe gets worse.
  persist save()/load(): brain weights + replay buffer + drives + counters live
          in the same checkpoint, so "continuous" lives across sessions, not in
          an always-running process.

Waking is event-gated: a confident, correct recall changes no weights at all.
"""

from __future__ import annotations

import random
from collections import deque
from pathlib import Path

import torch

from bio_brain import (
    BioBrain, word_to_stimulus, context_to_stimulus, k_wta,
    CHECKPOINT_PATH, STEPS, K_HIDDEN,
)
from auto_train import hidden_code, grow_unreachable_synapses
from drive_brain import DriveSystem

DEFAULT_CFG = dict(
    surprise_threshold=0.35,    # 1 - cos(output, target); correct recalls are < 0.25
    confidence_threshold=0.15,  # best - second-best cosine; known >= 0.18, novel <= 0.06
    wake_lr=0.08,
    wake_passes=4,
    sleep_lr=0.02,
    sleep_passes=1,
    sleep_sample=64,
    sleep_allow_growth=True,
    sleep_allow_prune=False,    # off by default; verification guard protects it
    prune_threshold=0.01,
    probe_tolerance=0.0,        # allowed probe loss before a sleep is rolled back
    buffer_capacity=512,
)


class ReplayBuffer:
    """Episodic buffer of (input, target) episodes: deduped, surprise-weighted."""

    def __init__(self, capacity: int = 512):
        self.capacity = capacity
        self.items: dict[tuple[str, str], dict] = {}

    def add(self, x: str, y: str | None = None, surprise: float = 0.0,
            context=None):
        key = (x, y)
        ctx = list(context) if context is not None else None
        if key in self.items:
            it = self.items[key]
            it["surprise"] = max(it["surprise"], float(surprise))
            it["count"] += 1
            if ctx is not None:
                it["context"] = ctx
            return
        if len(self.items) >= self.capacity:
            victim = min(self.items,
                         key=lambda k: self.items[k]["surprise"] * self.items[k]["count"]
                         + 1e-6 * (0 if k == key else 1))
            del self.items[victim]
        self.items[key] = {"x": x, "y": y, "context": ctx,
                           "surprise": float(surprise), "count": 1}

    def sample(self, n: int, rng: random.Random) -> list[dict]:
        keys = list(self.items)
        if not keys:
            return []
        return [dict(self.items[k]) for k in rng.sample(keys, min(n, len(keys)))]

    def __len__(self) -> int:
        return len(self.items)

    def to_list(self) -> list[dict]:
        return [dict(v) for v in self.items.values()]

    def load_list(self, rows: list[dict]):
        self.items = {}
        for r in rows or []:
            if "x" in r and "y" in r:
                ctx = r.get("context")
                self.items[(r["x"], r["y"])] = {
                    "x": r["x"], "y": r["y"],
                    "context": list(ctx) if ctx is not None else None,
                    "surprise": float(r.get("surprise", 0.0)),
                    "count": int(r.get("count", 1)),
                }


class ContinualBrain:
    """BioBrain + episodic buffer + drives + gated plasticity + sleep."""

    def __init__(self, brain: BioBrain | None = None, vocab: dict | None = None,
                 probe_pairs=None, checkpoint=CHECKPOINT_PATH, **cfg):
        self.cfg = dict(DEFAULT_CFG)
        self.cfg.update(cfg)
        self.brain = brain if brain is not None else BioBrain()
        self.checkpoint = Path(checkpoint)
        self.vocab = dict(vocab or {})
        self.probe_pairs = list(probe_pairs) if probe_pairs else []
        self.buffer = ReplayBuffer(self.cfg["buffer_capacity"])
        self.drives = DriveSystem("balanced")
        self.seen_inputs: set[str] = set()
        self.stats = {"wake_events": 0, "wake_updates": 0, "taught": 0,
                      "sleep_cycles": 0, "sleep_rollbacks": 0}
        self._rng = random.Random(0)

    # ------------------------------------------------------------------ readout
    def _scores(self, o: torch.Tensor) -> list[tuple[float, str]]:
        o = o.detach()
        on = float(o.norm()) + 1e-6
        out = []
        for w, p in self.vocab.items():
            sim = float((o * p).sum()) / (on * (float(p.norm()) + 1e-6))
            out.append((sim, w))
        out.sort(reverse=True)
        return out

    def infer_stimulus(self, stimulus: torch.Tensor):
        """Return (predicted word, confidence margin, top similarity, o)."""
        if stimulus.sum() == 0:
            return "unknown", 0.0, 0.0, torch.zeros_like(stimulus)
        h = hidden_code(self.brain, stimulus)
        o = torch.relu(self.brain.w2(h))
        s = self._scores(o)
        if not s or s[0][0] <= 0.2:          # same threshold as decode_activity
            return "unknown", 0.0, (s[0][0] if s else 0.0), o
        best = s[0][0]
        margin = best - (s[1][0] if len(s) > 1 else 0.0)
        return s[0][1], margin, best, o

    def infer(self, x: str):
        return self.infer_stimulus(word_to_stimulus(x))

    def context_stimulus(self, context) -> torch.Tensor:
        """Stimulus for a sequence of recent words (context -> next-word input)."""
        for w in context:
            self.vocab.setdefault(w, word_to_stimulus(w))
        return context_to_stimulus(deque(context, maxlen=5), self.vocab)

    def _stimulus_of(self, x: str, context=None) -> torch.Tensor:
        if context is not None:
            return self.context_stimulus(context)
        return word_to_stimulus(x)

    @staticmethod
    def surprise(o: torch.Tensor, target: torch.Tensor) -> float:
        o, target = o.detach(), target.detach()
        cos = float((o * target).sum()) / (
            (float(o.norm()) + 1e-6) * (float(target.norm()) + 1e-6))
        return max(0.0, min(1.0, 1.0 - cos))

    # ------------------------------------------------------------------- drives
    def _update_drives(self, surprise=0.0, novelty=0.0, repetition=0.0,
                       interaction=0.0):
        d = self.drives
        d.curiosity = min(1.0, max(0.0, d.curiosity + 0.10 * surprise
                                  + 0.05 * novelty - 0.01))
        d.boredom = min(1.0, max(0.0, d.boredom + 0.02 * (1.0 - surprise)
                                - 0.15 * novelty - 0.05 * surprise
                                - 0.05 * interaction))
        d.knowledge = min(1.0, max(0.0, d.knowledge + 0.05 * (1.0 - surprise)
                                   - 0.005))
        d.social = min(1.0, max(0.0, d.social + 0.05 * interaction - 0.005))

    # ------------------------------------------------------------------ learning
    def _learn(self, x, y, passes: int, lr: float,
               stimulus: torch.Tensor | None = None):
        stim = stimulus if stimulus is not None else word_to_stimulus(x)
        tgt = (word_to_stimulus(y) > 0.5).float()
        for _ in range(passes):
            h = hidden_code(self.brain, stim)
            o = torch.relu(self.brain.w2(h))
            self.brain.w2.delta_update(h, o, tgt, lr=lr)

    def observe(self, x: str | None = None, y: str | None = None, *,
                context=None, stimulus: torch.Tensor | None = None,
                interaction: float = 0.0, force: bool = False) -> dict:
        """One waking event.

        x        : input word (or omit when `context` / `stimulus` is given)
        y        : the actual next word / correction, if the world supplies one
        context  : recent words -> learned as a context stimulus (sequences)
        stimulus : explicit precomputed stimulus
        Weights change only if y is given and (force or surprise >= threshold).
        """
        if context is not None:
            context = list(context)
            for w in context:
                self.vocab.setdefault(w, word_to_stimulus(w))
            if x is None:
                x = " ".join(context)
        if y is not None:
            self.vocab.setdefault(y, word_to_stimulus(y))
        if stimulus is None:
            if context is not None:
                stimulus = self.context_stimulus(context)
            else:
                self.vocab.setdefault(x, word_to_stimulus(x))
                stimulus = word_to_stimulus(x)

        pred, conf, best, o = self.infer_stimulus(stimulus)
        surprise = self.surprise(o, word_to_stimulus(y)) if y is not None else None
        novelty = 0.0 if x in self.seen_inputs else 1.0
        self.seen_inputs.add(x)
        repetition = 1.0 if (x, y) in self.buffer.items else 0.0
        self.stats["wake_events"] += 1

        learned = False
        if y is not None and (force or surprise >= self.cfg["surprise_threshold"]):
            self._learn(x, y, passes=self.cfg["wake_passes"],
                        lr=self.cfg["wake_lr"], stimulus=stimulus)
            self.buffer.add(x, y, surprise, context=context)
            self.stats["wake_updates"] += 1
            learned = True

        self._update_drives(surprise=surprise or 0.0, novelty=novelty,
                            repetition=repetition, interaction=interaction)
        return {"input": x, "prediction": pred, "confidence": conf,
                "correct": (pred == y) if y is not None else None,
                "surprise": surprise, "learned": learned,
                "drives": self.drives.get_state()}

    # ------------------------------------------------------------------ probing
    def evaluate(self, pairs=None):
        pairs = self.probe_pairs if pairs is None else pairs
        if not pairs:
            return None
        ok = 0
        for x, y in pairs:
            self.vocab.setdefault(x, word_to_stimulus(x))
            self.vocab.setdefault(y, word_to_stimulus(y))
            pred, _, _, _ = self.infer(x)
            ok += int(pred == y)
        return ok / len(pairs)

    def seed_buffer(self, pairs, surprise: float = 0.9):
        """Bootstrap replay memory from the pairs the brain already knows."""
        for x, y in pairs:
            self.vocab.setdefault(x, word_to_stimulus(x))
            self.vocab.setdefault(y, word_to_stimulus(y))
            self.buffer.add(x, y, surprise)

    # ------------------------------------------------------------------- sleep
    @torch.no_grad()
    def _prune(self, threshold: float = 0.01) -> int:
        w2 = self.brain.w2
        mask = w2.mask
        weak = (mask > 0) & ((w2.weight * mask).abs() < threshold)
        removed = 0
        for row in range(w2.out_features):
            cols = torch.where(weak[row])[0]
            if cols.numel() == 0:
                continue
            keep = torch.where((mask[row] > 0) & ~weak[row])[0]
            if keep.numel() == 0:      # never isolate an output row entirely
                cols = cols[:-1]
            mask[row, cols] = 0.0
            w2.weight.data[row, cols] = 0.0
            removed += int(cols.numel())
        return removed

    def consolidate(self, passes=None, sample=None, lr=None,
                    allow_growth=None, allow_prune=None) -> dict:
        """Bounded offline consolidation ("sleep") with a verification guard."""
        cfg = self.cfg
        passes = cfg["sleep_passes"] if passes is None else passes
        sample = cfg["sleep_sample"] if sample is None else sample
        lr = cfg["sleep_lr"] if lr is None else lr
        allow_growth = cfg["sleep_allow_growth"] if allow_growth is None else allow_growth
        allow_prune = cfg["sleep_allow_prune"] if allow_prune is None else allow_prune

        before = self.evaluate()
        snapshot = {k: v.detach().clone() for k, v in self.brain.state_dict().items()}

        items = self.buffer.sample(sample, self._rng)
        episodes = [(it, self._stimulus_of(it["x"], it.get("context")))
                    for it in items]
        if not episodes:
            return {"replayed": 0, "passes": passes, "lr": lr,
                    "grown": 0, "pruned": 0, "probe_before": before,
                    "probe_after": before, "accepted": True}

        grown = 0
        if allow_growth:
            codes = {i: hidden_code(self.brain, stim)
                     for i, (_, stim) in enumerate(episodes)}
            pairs_g = [(i, it["y"]) for i, (it, _) in enumerate(episodes)]
            grown = grow_unreachable_synapses(self.brain, codes, self.vocab, pairs_g)

        for _ in range(passes):
            for it, stim in episodes:
                self._learn(it["x"], it["y"], passes=1, lr=lr, stimulus=stim)

        pruned = self._prune(cfg["prune_threshold"]) if allow_prune else 0

        after = self.evaluate()
        accepted = True
        if before is not None and after < before - cfg["probe_tolerance"]:
            self.brain.load_state_dict(snapshot)
            after = before
            accepted = False
            self.stats["sleep_rollbacks"] += 1
        self.stats["sleep_cycles"] += 1
        return {"replayed": len(episodes), "passes": passes, "lr": lr,
                "grown": grown, "pruned": pruned, "probe_before": before,
                "probe_after": after, "accepted": accepted}

    # --------------------------------------------------------------- persistence
    def save(self, path=None) -> Path:
        path = Path(path) if path is not None else self.checkpoint
        state = {
            "model": self.brain.state_dict(),
            "life": {
                "buffer": self.buffer.to_list(),
                "drives": self.drives.get_state(),
                "stats": dict(self.stats),
                "seen_inputs": sorted(self.seen_inputs),
                "vocab_words": sorted(self.vocab),
            },
        }
        torch.save(state, path)
        return path

    def load(self, path=None) -> bool:
        path = Path(path) if path is not None else self.checkpoint
        if not path.exists():
            return False
        try:
            data = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            data = torch.load(path, map_location="cpu", weights_only=False)
        self.brain.load_state_dict(data["model"])
        life = data.get("life") or {}
        if life:
            self.buffer.load_list(life.get("buffer", []))
            for k, v in (life.get("drives") or {}).items():
                if hasattr(self.drives, k):
                    setattr(self.drives, k, float(v))
            self.stats.update(life.get("stats", {}))
            self.seen_inputs = set(life.get("seen_inputs", []))
            for w in life.get("vocab_words", []):
                self.vocab.setdefault(w, word_to_stimulus(w))
        return True

    def status(self) -> dict:
        return {
            "edges_w1": int(self.brain.w1.mask.sum()),
            "edges_w2": int(self.brain.w2.mask.sum()),
            "buffer": len(self.buffer),
            "drives": self.drives.get_state(),
            "stats": dict(self.stats),
        }
