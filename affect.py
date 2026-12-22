"""affect.py — appraisal -> affect (valence / arousal / mood) from events + drives.

Drives are slow needs (curiosity, social, boredom, knowledge). Affect is the
fast evaluation of what just happened, appraised relative to those needs:

    valence  [-1, 1]   how well things are going (competence, reward, repetition)
    arousal  [0, 1]    how energised / alert (surprise, novelty, boredom restlessness)
    mood                categorical label derived from (valence, arousal)

Appraisal inputs (all 0..1): surprise, novelty, accuracy (competence/goal
progress), repetition. Drives bias the appraisal (a curious brain finds surprise
rewarding; a bored brain finds repetition aversive).

Outputs for the rest of the brain:
    temperature_scale()   sampling-temperature multiplier for thought/speech
    replay_priority()     how strongly episodes get replayed during sleep (0.5..1.5)
    state()               dict with everything (for logs / chat)
    save()/load()         persist valence/arousal across process restarts (JSON)
"""
import json
import math

AFFECT_STATE = "affect_state.json"


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


class Affect:
    def __init__(self, valence=0.0, arousal=0.3, lr=0.35, arousal_decay=0.9):
        self.valence = float(valence)
        self.arousal = float(arousal)
        self.lr = float(lr)
        self.arousal_decay = float(arousal_decay)
        self.history = []

    def appraise(self, surprise=0.5, novelty=0.5, accuracy=0.5, repetition=0.0, drives=None):
        """Update affect from an appraisal event. Returns self.state()."""
        d = drives or {}
        curiosity = float(d.get("curiosity", 0.5))
        boredom = float(d.get("boredom", 0.0))
        # valence target: competence good; surprise rewarding only as far as curious;
        # repetition aversive in proportion to boredom; uncurious surprise aversive
        v_target = (
            1.2 * (accuracy - 0.5)
            + 0.6 * (novelty - 0.3) * (curiosity - 0.35)
            - 0.5 * repetition * (0.5 + boredom)
            - 0.35 * surprise * (1.0 - curiosity)
        )
        v_target = _clamp(v_target, -1.0, 1.0)
        a_target = _clamp(0.15 + 0.7 * surprise + 0.4 * novelty + 0.35 * boredom, 0.0, 1.0)
        self.valence = _clamp(self.valence + self.lr * (v_target - self.valence), -1.0, 1.0)
        self.arousal = _clamp(self.arousal * self.arousal_decay
                              + (1.0 - self.arousal_decay) * a_target, 0.0, 1.0)
        st = self.state()
        self.history.append(st)
        return st

    def mood(self):
        v, a = self.valence, self.arousal
        if v >= 0.15 and a >= 0.55:
            return "excited"
        if v >= 0.15:
            return "content"
        if v <= -0.15 and a >= 0.55:
            return "uneasy"
        if v <= -0.15:
            return "low"
        if a >= 0.55:
            return "curious"
        if a <= 0.2:
            return "calm"
        return "settled"

    def temperature_scale(self):
        """Sampling temperature multiplier: more restless/aroused -> warmer,
        content -> cooler (concentrated)."""
        return round(_clamp(0.85 + 0.55 * self.arousal - 0.25 * self.valence, 0.5, 1.6), 3)

    def replay_priority(self):
        """Sleep replay weighting: curious/aroused/worried brains replay more."""
        return round(_clamp(0.8 + 0.5 * self.arousal + 0.25 * max(0.0, -self.valence), 0.5, 1.6), 3)

    def state(self):
        return {"valence": round(self.valence, 3), "arousal": round(self.arousal, 3),
                "mood": self.mood(), "temperature_scale": self.temperature_scale(),
                "replay_priority": self.replay_priority()}

    # ----------------------------------------------------------- persistence
    def save(self, path=AFFECT_STATE):
        """Persist the slow affective variables (valence, arousal) to JSON."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"version": 1, "valence": self.valence, "arousal": self.arousal}, f, indent=1)
        return str(path)

    @classmethod
    def load(cls, path=AFFECT_STATE, **kwargs):
        """Load persisted valence/arousal; returns a fresh Affect if no file."""
        try:
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
            return cls(valence=float(d.get("valence", 0.0)),
                       arousal=float(d.get("arousal", kwargs.get("arousal", 0.3))),
                       lr=kwargs.get("lr", 0.35), arousal_decay=kwargs.get("arousal_decay", 0.9))
        except Exception:
            return cls(**kwargs)
