"""cortisol.py — stress/cortisol drive from rolling accuracy.

Low accuracy (below threshold) raises cortisol; recovery lets it decay.
Cortisol boosts daydreaming by shifting the low-focus threshold up, extending
the daydream cap, and deepening relaxation in HypnagogicPivot.
"""
from __future__ import annotations

from collections import deque


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


class CortisolSystem:
    def __init__(self, baseline=0.15, accuracy_threshold=0.60, window=30,
                 rise=0.25, decay=0.04):
        self.baseline = float(baseline)
        self.level = float(baseline)
        self.accuracy_threshold = float(accuracy_threshold)
        self.window = int(window)
        self.rise = float(rise)
        self.decay = float(decay)
        self.history = deque(maxlen=self.window)

    def observe(self, accuracy):
        a = float(_clamp(accuracy, 0.0, 1.0))
        self.history.append(a)
        rolling = sum(self.history) / max(len(self.history), 1)
        deficit = max(0.0, self.accuracy_threshold - rolling)
        if deficit > 0.0:
            self.level = _clamp(self.level + self.rise * deficit, 0.0, 1.0)
        else:
            self.level = _clamp(self.level - self.decay * (0.5 + rolling), 0.0, 1.0)
        return self.state()

    def boost(self):
        """Daydream boost parameters for HypnagogicPivot."""
        return {
            "threshold_shift": 0.35 * self.level,
            "duration_bonus": int(round(6.0 * self.level)),
            "relax_drop": 0.25 * self.level,
        }

    def state(self):
        rolling = sum(self.history) / max(len(self.history), 1) if self.history else None
        return {"level": round(self.level, 4),
                "rolling_accuracy": None if rolling is None else round(rolling, 4),
                "threshold": self.accuracy_threshold,
                "boost": {k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in self.boost().items()}}
