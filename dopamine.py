"""dopamine.py — tonic/phasic dopamine controller for selective attention.

- Low tonic dopamine -> narrow, selective attention (higher focus gain).
- Novelty (unseen token bigrams) -> phasic burst -> transiently relaxes focus.
- Accuracy / solved task -> reward prediction error -> phasic burst +
  reward trace that gates plasticity of the distractor suppressor.
"""
from __future__ import annotations

from collections import OrderedDict


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


class DopamineSystem:
    def __init__(self, tonic=0.25, phasic_decay=0.80, novelty_gain=0.35,
                 reward_gain=0.55, trace_decay=0.90, value_lr=0.05,
                 seen_limit=20000):
        self.tonic = float(tonic)
        self.phasic = 0.0
        self.phasic_decay = float(phasic_decay)
        self.novelty_gain = float(novelty_gain)
        self.reward_gain = float(reward_gain)
        self.reward_trace = 0.0
        self.trace_decay = float(trace_decay)
        self.value = 0.25
        self.value_lr = float(value_lr)
        self._seen = OrderedDict()
        self.seen_limit = int(seen_limit)

    # ------------------------------------------------------------- dynamics
    def level(self):
        return float(_clamp(self.tonic + self.phasic, 0.0, 1.5))

    def focus_gain(self):
        """Low dopamine -> stronger suppression (>1); high -> exploration (<1)."""
        return float(_clamp(1.0 + 1.6 * (0.5 - self.level()), 0.6, 2.2))

    def plasticity_gain(self):
        """Dopamine reward trace gates how strongly success updates the suppressor."""
        return float(_clamp(1.0 + 2.0 * self.reward_trace, 1.0, 3.0))

    def observe_tokens(self, token_lists):
        """Compute mean fraction of novel token bigrams; updates seen set."""
        fracs = []
        for toks in token_lists:
            toks = [int(t) for t in toks]
            if len(toks) < 2:
                continue
            bg = list(zip(toks[:-1], toks[1:]))
            new = sum(1 for b in bg if b not in self._seen)
            fracs.append(new / max(len(bg), 1))
            for b in bg:
                if b in self._seen:
                    continue
                self._seen[b] = 1
                if len(self._seen) > self.seen_limit:
                    self._seen.popitem(last=False)
        novelty = sum(fracs) / len(fracs) if fracs else 0.0
        return float(_clamp(novelty, 0.0, 1.0))

    def observe(self, novelty=0.0, accuracy=None, reward=None):
        """Update phasic dopamine and reward trace for one step/event."""
        nov = float(_clamp(novelty, 0.0, 1.0))
        rpe = 0.0
        if accuracy is not None:
            acc = float(_clamp(accuracy, 0.0, 1.0))
            rpe = acc - self.value
            self.value = float(_clamp(self.value + self.value_lr * rpe, 0.0, 1.0))
        r = float(reward) if reward is not None else 0.0
        # dopamine bursts from novelty and positive reward prediction error
        burst = self.novelty_gain * nov + self.reward_gain * max(0.0, rpe) + self.reward_gain * max(0.0, r)
        self.phasic = max(0.0, self.phasic * self.phasic_decay + burst)
        self.reward_trace = max(0.0, self.reward_trace * self.trace_decay
                                 + 0.6 * max(0.0, rpe) + 0.4 * max(0.0, r))
        return {"level": round(self.level(), 4), "phasic": round(self.phasic, 4),
                "focus_gain": round(self.focus_gain(), 4),
                "plasticity_gain": round(self.plasticity_gain(), 4),
                "rpe": round(rpe, 4), "value": round(self.value, 4),
                "novelty": round(nov, 4), "reward_trace": round(self.reward_trace, 4)}

    def decay(self):
        self.phasic *= self.phasic_decay
        self.reward_trace *= self.trace_decay

    def baseline_focus_gain(self):
        """Focus gain at tonic baseline (no novelty/reward burst)."""
        return float(_clamp(1.0 + 1.6 * (0.5 - self.tonic), 0.6, 2.2))

    def reset_phasic(self):
        self.phasic = 0.0

    def state(self):
        return {"tonic": round(self.tonic, 4), "phasic": round(self.phasic, 4),
                "level": round(self.level(), 4),
                "focus_gain": round(self.focus_gain(), 4),
                "plasticity_gain": round(self.plasticity_gain(), 4),
                "reward_trace": round(self.reward_trace, 4),
                "value": round(self.value, 4)}
