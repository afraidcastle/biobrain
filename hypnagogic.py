"""hypnagogic.py — subject pivot + hypnagogic daydream state machine.

Focused state: sharp attention (focus_gain >= 1).
Low focus drive: enters a capped daydream (relaxed focus_gain < 1) where
exploration is broadened.  A token strongly associated with the subject vector
snaps back to focused, boosts focus, and nudges the subject vector toward that
token (subject pivot).
"""
from __future__ import annotations

import math


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def _norm(v):
    n = math.sqrt(sum(x * x for x in v))
    if n <= 1e-12:
        return list(v)
    return [x / n for x in v]


def _cos(a, b):
    return sum(x * y for x, y in zip(a, b))


class HypnagogicPivot:
    def __init__(self, subject_vec, low_focus=0.30, snap_threshold=0.65,
                 max_daydream=12, daydream_relax=0.55, snap_focus_gain=1.6,
                 pivot_rate=0.08, min_focus_steps=3):
        self.subject_vec = _norm([float(x) for x in subject_vec])
        self.low_focus = float(low_focus)
        self.snap_threshold = float(snap_threshold)
        self.max_daydream = int(max_daydream)
        self.daydream_relax = float(daydream_relax)
        self.snap_focus_gain = float(snap_focus_gain)
        self.pivot_rate = float(pivot_rate)
        self.min_focus_steps = int(min_focus_steps)
        self.state = "focused"
        self.daydream_left = 0
        self.focus_lock = 0
        self.snaps = 0
        self.daydreams = 0
        self.pivots = 0
        self.trace = []

    def association(self, token_vec):
        return float(_cos(self.subject_vec, _norm([float(x) for x in token_vec])))

    def _pivot(self, token_vec):
        tv = _norm([float(x) for x in token_vec])
        r = self.pivot_rate
        self.subject_vec = _norm([(1.0 - r) * s + r * t
                                  for s, t in zip(self.subject_vec, tv)])
        self.pivots += 1

    def step(self, focus_level, token_vec=None, association=None, stress=0.0):
        if association is None:
            if token_vec is None:
                raise ValueError("token_vec or association required")
            assoc = self.association(token_vec)
        else:
            assoc = float(association)
        st = float(_clamp(stress, 0.0, 1.0))
        eff_low_focus = self.low_focus + 0.35 * st
        eff_max_daydream = self.max_daydream + int(round(6.0 * st))
        eff_relax = max(0.25, self.daydream_relax - 0.25 * st)
        entered = False
        snap = False
        pivot = False
        if self.state == "focused" and self.focus_lock <= 0 and focus_level < eff_low_focus:
            self.state = "daydream"
            self.daydream_left = eff_max_daydream
            self.daydreams += 1
            entered = True
        if self.state == "daydream":
            if assoc >= self.snap_threshold:
                self.state = "focused"
                self.daydream_left = 0
                self.focus_lock = self.min_focus_steps
                self.snaps += 1
                if token_vec is not None:
                    self._pivot(token_vec)
                snap = True
                pivot = token_vec is not None
            else:
                if not entered:
                    self.daydream_left -= 1
                if self.daydream_left <= 0:
                    self.state = "focused"
                    self.focus_lock = 0  # will daydream again if focus remains low
        else:
            if self.focus_lock > 0:
                self.focus_lock -= 1
            if assoc >= self.snap_threshold:
                if token_vec is not None:
                    self._pivot(token_vec)  # strong subject word pivots thought
                    pivot = True
        if self.state == "daydream":
            focus_gain = eff_relax
        elif snap:
            focus_gain = self.snap_focus_gain
        else:
            focus_gain = 1.0
        rec = {"state": self.state, "association": round(assoc, 4),
               "focus_gain": round(focus_gain, 4), "entered_daydream": entered,
               "snap": snap, "pivot": pivot,
               "daydream_left": int(self.daydream_left)}
        self.trace.append(rec)
        return rec

    def state_dict(self):
        return {"state": self.state, "daydream_left": self.daydream_left,
                "focus_lock": self.focus_lock, "snaps": self.snaps,
                "daydreams": self.daydreams, "pivots": self.pivots}
