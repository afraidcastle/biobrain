"""mind.py — integrative cognitive loop:
drives + appraisal/affect + global workspace + semantic cortex.

One cycle:
  1. PROPOSE  — semantic cortex spreads activation from the concepts currently
                in the global workspace (weighted by their salience); curiosity
                boosts unfamiliar candidates, refractory penalty blocks loops.
  2. ATTEND   — candidates compete by softmax; temperature is scaled by the
                current affect (arousal warms, content cools) and by boredom.
  3. APPRAISE — the chosen thought is compared to the prediction: surprise (how
                unexpected), novelty, coherence (how strongly the spread expected
                it) and repetition are appraised against the current drives,
                updating valence/arousal/mood.
  4. BROADCAST— the thought enters the global workspace (decay/competition keeps
                only a few items), drives update (curiosity/social/boredom/
                knowledge), and the loop repeats.

Usage
    python3.13 mind.py --input "cat" --steps 12
    python3.13 mind.py --input "hello friend" --steps 10 --personality explorer
    python3.13 mind.py --input "sleep" --steps 10 --json mind_trace.json
"""
import argparse
import json
import math
import random
import re
from collections import Counter, deque
from pathlib import Path

import torch

from affect import Affect
from confidence import distribution_confidence, decision_margin
from drive_brain import DriveSystem
from neocortex import SemanticCortex, load_codes
from workspace import GlobalWorkspace

MIND_STATE = Path("mind_state.json")


class Mind:
    def __init__(self, seed=0, personality="balanced", capacity=5,
                 temp=0.18, refractory=0.5, memory_bridge=None, abstain_threshold=0.05,
                 cortex=False, cortex_weight=0.75, sem=None):
        if sem is not None:
            self.sem = sem
        else:
            codes = load_codes()
            if not codes:
                raise SystemExit("word_codes.json not found — run: python3.13 neocortex.py --build")
            self.sem = SemanticCortex(codes)
        self.drives = DriveSystem(personality)
        self.affect = Affect()
        self.ws = GlobalWorkspace(capacity=capacity)
        self.rng = random.Random(seed)
        self.temp = float(temp)
        self.refractory = float(refractory)
        self.abstain_threshold = float(abstain_threshold)   # 0 = never abstain on low confidence
        self.abstain_events = 0
        self.seen = Counter()
        self.recent = deque(maxlen=4)
        self.trace = []
        # episodic/semantic memory bridge: None = auto-load from disk, False = off
        if memory_bridge is None:
            try:
                from memory_bridge import MemoryBridge
                memory_bridge = MemoryBridge.load_default()
            except Exception:
                memory_bridge = None
        self.bridge = memory_bridge if memory_bridge is not False else None
        self._kinds = {}
        # optional pretrained cortex: its next-word prior over the semantic lexicon
        # enters proposals and its probability is logged per thought
        self.context = deque(maxlen=12)
        self.cortex = None
        self.cortex_prior = None
        self.cortex_weight = float(cortex_weight)
        self._cortex_p = {}
        if cortex not in (None, False, "none", "off"):
            try:
                from pretrained_brain import PretrainedCortex, WordPrior
                if hasattr(cortex, "hidden_logits"):
                    self.cortex = cortex
                else:
                    name = "gpt2" if cortex in (True, "auto") else str(cortex)
                    self.cortex = PretrainedCortex(name)
                self.cortex_prior = WordPrior(self.cortex, self.sem.words)
            except Exception as e:
                self.cortex = None
                self.cortex_prior = None
                if cortex not in (True, "auto"):
                    print(f"[mind] pretrained cortex unavailable: {e}")

    # ----------------------------------------------------------- persistence
    # (workspace slots, affect, drives, seen counts, recent thoughts) -> JSON
    def state(self):
        return {
            "version": 1,
            "workspace": {"capacity": self.ws.capacity, "decay": self.ws.decay,
                          "threshold": self.ws.threshold, "max_age": self.ws.max_age,
                          "cycle": self.ws.cycle, "slots": self.ws.contents()},
            "affect": {"valence": self.affect.valence, "arousal": self.affect.arousal},
            "drives": self.drives.get_state(),
            "seen": dict(self.seen), "recent": list(self.recent),
            "context": list(self.context),
            "temp": self.temp, "refractory": self.refractory,
            "abstain_threshold": self.abstain_threshold,
            "abstain_events": self.abstain_events,
        }

    def save(self, path=MIND_STATE):
        Path(path).write_text(json.dumps(self.state(), indent=1), encoding="utf-8")
        return str(path)

    def load_state(self, path=MIND_STATE):
        """Restore workspace slots, affect, drives and seen/recent counts."""
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        from workspace import Item
        w = d.get("workspace", {})
        self.ws.cycle = int(w.get("cycle", 0))
        self.ws.slots = [Item(**s) for s in w.get("slots", [])]
        a = d.get("affect", {})
        if a:
            self.affect.valence = float(a.get("valence", self.affect.valence))
            self.affect.arousal = float(a.get("arousal", self.affect.arousal))
        for k, val in (d.get("drives") or {}).items():
            if hasattr(self.drives, k) and isinstance(val, (int, float)):
                setattr(self.drives, k, float(val))
        self.seen = Counter({k: int(v) for k, v in (d.get("seen") or {}).items()})
        self.recent = deque(d.get("recent", []), maxlen=4)
        self.context = deque((d.get("context") or list(self.recent))[-12:], maxlen=12)
        self.abstain_events = int(d.get("abstain_events", 0))
        return self

    @classmethod
    def load(cls, path=MIND_STATE, **kwargs):
        """New Mind; if `path` exists, restore the persisted cognitive state into it."""
        mind = cls(**kwargs)
        if Path(path).exists():
            mind.load_state(path)
            mind.restored_from = str(path)
        return mind

    # ------------------------------------------------------------ perception
    def hear(self, text):
        words = [w for w in re.findall(r"[a-z']+", text.lower()) if w in self.sem.w2i]
        cands = [{"key": w, "kind": "percept", "salience": 0.9, "source": "input"} for w in words]
        self.ws.step(cands)
        for w in words:
            self.seen[w] += 1
        if words:
            self.context.extend(words)
        if words and not any(s.key == words[-1] for s in self.ws.slots):
            self.ws.step([{"key": words[-1], "kind": "percept", "salience": 1.0, "source": "input"}])
        # episodic/semantic memory: if a concept is recognised, what followed it
        # before enters the workspace as "recall" items
        if self.bridge is not None and words:
            extra = []
            for w in words:
                for nw, p in self.bridge.recall(w, k=3):
                    extra.append({"key": nw, "kind": "recall",
                                  "salience": min(1.0, 0.40 + 0.45 * p),
                                  "source": f"memory:{w}"})
            if extra:
                self.ws.step(extra)
        return words

    def _update_drives(self, novelty, repetition, coherence, surprise):
        """Homeostatic drive dynamics for the thinking loop (same DriveSystem
        state, gentler rates): curiosity is sated by novelty and grows when
        bored; knowledge grows with coherence; social decays without input."""
        d = self.drives
        cur = d.curiosity + 0.035 + 0.03 * d.boredom - 0.12 * novelty - 0.02 * repetition
        d.curiosity = max(0.05, min(1.0, cur))
        bor = d.boredom + 0.02 * repetition + 0.02 * (1.0 - novelty) - 0.07 * novelty
        d.boredom = max(0.0, min(1.0, bor))
        kno = d.knowledge + 0.06 * coherence - 0.02
        d.knowledge = max(0.05, min(1.0, kno))
        d.social = max(0.05, min(1.0, d.social - 0.01))

    # -------------------------------------------------------------- thinking
    def _propose(self):
        act = {s.key: s.salience for s in self.ws.slots
               if s.kind in ("percept", "thought", "recall")}
        if not act:
            return []
        drive = {}
        for w, s in act.items():
            i = self.sem.w2i.get(w)
            if i is None or s <= 0:
                continue
            row = self.sem.M[i]
            k = min(12, row.numel())
            vals, idx = torch.topk(row, k)
            for v, j in zip(vals.tolist(), idx.tolist()):
                if v <= 0.05:
                    continue
                nw = self.sem.words[j]
                drive[nw] = max(drive.get(nw, 0.0), s * v)
        # memory proposals: what usually followed a recognised concept
        mem_drive = {}
        if self.bridge is not None:
            for w, s in act.items():
                if not self.bridge.has(w):
                    continue
                for nw, p in self.bridge.recall(w, k=5):
                    mem_drive[nw] = max(mem_drive.get(nw, 0.0), s * p * 1.5)
        merged, kinds = {}, {}
        for w, v in drive.items():
            merged[w] = v; kinds[w] = "spread"
        for w, v in mem_drive.items():
            if v > merged.get(w, 0.0):
                merged[w] = v; kinds[w] = "recall"
        # pretrained cortex prior: p_GPT2(next word | recent thought context),
        # normalised to the top word, added to the proposal scores
        ctx_probs = {}
        if self.cortex_prior is not None:
            ctx_text = " ".join(list(self.context)[-10:])
            try:
                raw_p = self.cortex_prior.distribution(ctx_text)
                mx = max(raw_p.values()) or 1.0
                ctx_probs = {w: p / mx for w, p in raw_p.items() if p > 1e-6}
                for w, pn in ctx_probs.items():
                    if pn < 0.03:
                        continue
                    bonus = self.cortex_weight * pn
                    if w in merged:
                        merged[w] += bonus
                    else:
                        merged[w] = bonus
                        kinds[w] = "cortex"
            except Exception:
                ctx_probs = {}
        self._cortex_p = ctx_probs
        self._kinds = kinds
        if not merged:
            return []
        d = self.drives.get_state()
        curiosity = d["curiosity"]
        last = self.recent[-1] if self.recent else None
        scored = []
        for w, base in merged.items():
            if w == last:
                continue                              # no immediate repeat
            novelty = 1.0 / (1.0 + self.seen[w])
            sc = base * (1.0 + 0.6 * curiosity * novelty)
            if w in self.recent:
                sc -= self.refractory * 0.8
            if sc > 0.05:
                scored.append((w, sc))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:20]

    def _attend(self, scored):
        temp = max(self.temp * self.affect.temperature_scale() + 0.5 * self.drives.boredom, 1e-3)
        ws = torch.tensor([s for _, s in scored], dtype=torch.float)
        p = torch.softmax(ws / temp, dim=0)
        conf = float(distribution_confidence(p))        # 1 - H/log(K) of candidates
        dmargin = float(decision_margin(p))
        g = torch.Generator().manual_seed(self.rng.randrange(10 ** 9))
        k = int(torch.multinomial(p, 1, generator=g))
        return scored[k][0], float(p[k]), temp, conf, dmargin

    def tick(self, step):
        scored = self._propose()
        if not scored:
            rec = {"step": step, "thought": None, "note": "I don't know (no candidates)",
                   "confidence": 0.0}
            self.trace.append(rec)
            return rec
        thought, p_sel, temp, conf, dmargin = self._attend(scored)
        if self.abstain_threshold > 0.0 and conf < self.abstain_threshold:
            # low confidence: say "I don't know" instead of asserting a thought
            self.abstain_events += 1
            rec = {"step": step, "thought": None, "confidence": round(conf, 3),
                   "margin": round(dmargin, 3), "p": round(p_sel, 3),
                   "note": (f"I don't know (confidence {conf:.2f} < "
                            f"{self.abstain_threshold:.2f})")}
            self.trace.append(rec)
            return rec
        top_s = scored[0][1]
        chosen_s = dict(scored)[thought]
        coherence = float(chosen_s / max(top_s, 1e-6))       # 0..1 how expected
        surprise = 1.0 - coherence
        novelty = 1.0 if self.seen[thought] == 0 else 0.0
        repetition = 1.0 if thought in self.recent else 0.0
        self._update_drives(novelty=novelty, repetition=repetition,
                            coherence=coherence, surprise=surprise)
        aff = self.affect.appraise(surprise=surprise, novelty=novelty,
                                   accuracy=coherence, repetition=repetition,
                                   drives=self.drives.get_state())
        sal = 0.55 + 0.25 * aff["temperature_scale"] / 1.6
        src = self._kinds.get(thought, "spread")
        kind = "recall" if src == "recall" else "thought"
        slot_src = "memory" if kind == "recall" else ("cortex" if src == "cortex" else "spread")
        self.ws.step([{"key": thought, "kind": kind, "salience": sal, "source": slot_src}])
        self.seen[thought] += 1
        self.recent.append(thought)
        self.context.append(thought)
        rec = {"step": step, "thought": thought, "kind": kind, "source": src,
               "p": round(p_sel, 3),
               "confidence": round(conf, 3), "margin": round(dmargin, 3),
               "temp": round(temp, 3),
               "coherence": round(coherence, 3), "surprise": round(surprise, 3),
               "novelty": novelty, "repetition": repetition,
               "workspace": [(s.key, s.kind, round(s.salience, 2)) for s in self.ws.slots],
               "affect": aff, "drives": self.drives.get_state()}
        if self.cortex_prior is not None:
            rec["cortex_p"] = round(float(self._cortex_p.get(thought, 0.0)), 3)
        self.trace.append(rec)
        return rec

    def run(self, text, steps=12):
        words = self.hear(text)
        chain = list(words)
        if not words:
            # none of the input words exist in the semantic lexicon: say so
            self.trace.append({"step": 0, "thought": None, "confidence": 0.0,
                               "note": "I don't know (no known words in input)"})
            return ["(I don't know)"]
        for i in range(steps):
            rec = self.tick(i)
            if rec.get("thought"):
                chain.append(rec["thought"])
            elif str(rec.get("note", "")).startswith("I don't know"):
                # abstained (too shallow a proposal set): end the chain with an
                # explicit "I don't know" instead of guessing or looping forever
                chain.append("(I don't know)")
                break
        return chain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, default="cat")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--personality", type=str, default="balanced",
                    choices=["balanced", "explorer", "socialite", "sage"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--capacity", type=int, default=5)
    ap.add_argument("--cortex", type=str, default="auto",
                    help="pretrained cortex next-word prior: auto|gpt2|<hf model>|none")
    ap.add_argument("--no-cortex", action="store_true",
                    help="disable the pretrained cortex prior (spread + memory only)")
    ap.add_argument("--cortex-weight", type=float, default=0.75)
    ap.add_argument("--trace", action="store_true", help="print one line per cognitive cycle")
    ap.add_argument("--no-memory", action="store_true",
                    help="disable episodic/semantic memory bridge into the workspace")
    ap.add_argument("--abstain-threshold", type=float, default=0.05,
                    help="say 'I don't know' when candidate confidence 1-H/log(K) is below this (0 = never)")
    ap.add_argument("--state", type=str, default=str(MIND_STATE),
                    help="JSON file where the cognitive state is persisted after the run")
    ap.add_argument("--no-restore", action="store_true",
                    help="ignore an existing state file (start from a fresh mind)")
    ap.add_argument("--json", type=str, default=None, help="write full trace to this file")
    args = ap.parse_args()
    cortex_arg = (False if (args.no_cortex or args.cortex.lower() in ("none", "off", ""))
                  else args.cortex)

    mind = Mind.load(path=args.state, seed=args.seed, personality=args.personality,
                     capacity=args.capacity,
                     memory_bridge=False if args.no_memory else None,
                     abstain_threshold=args.abstain_threshold,
                     cortex=cortex_arg, cortex_weight=args.cortex_weight)
    if args.no_restore:
        mind = Mind(seed=args.seed, personality=args.personality, capacity=args.capacity,
                    memory_bridge=False if args.no_memory else None,
                    abstain_threshold=args.abstain_threshold,
                    cortex=cortex_arg, cortex_weight=args.cortex_weight)
        mind.restored_from = None
    if getattr(mind, "restored_from", None):
        print(f"[state] restored cognitive state from {mind.restored_from} "
              f"(ws {len(mind.ws)} slots, mood {mind.affect.mood()}, "
              f"drives {mind.drives.get_state()})")
    if mind.bridge is not None:
        print(f"[memory] bridge loaded: {mind.bridge.info()}")
    if mind.cortex is not None:
        pr = mind.cortex_prior
        print(f"[cortex] {mind.cortex.model_name} pretrained prior loaded "
              f"(d={mind.cortex.d}, V={mind.cortex.V}, covers "
              f"{len(pr.words)}/{len(mind.sem.words)} lexicon words)")
    chain = mind.run(args.input, steps=args.steps)
    if not args.no_restore:
        mind.save(args.state)
        print(f"[state] saved cognitive state -> {args.state}")
    print(f"[mind:{args.personality}] {args.input!r} -> " + " -> ".join(chain))
    if args.trace:
        for rec in mind.trace:
            if rec.get("thought") is None:
                print(f"  step {rec['step']}: {rec.get('note')}")
                continue
            a = rec["affect"]
            ws = " ".join(f"{k}({kd[0]}):{s}" for k, kd, s in rec["workspace"])
            tag = "(recall) " if rec.get("kind") == "recall" else ""
            cP = f" ctx {rec['cortex_p']:.2f}" if "cortex_p" in rec else ""
            print(f"  step {rec['step']:>2}: thought {tag}{rec['thought']:<12} "
                  f"conf {rec.get('confidence', 0):.2f} "
                  f"coh {rec['coherence']:.2f} surp {rec['surprise']:.2f}{cP} "
                  f"| mood {a['mood']:<8} v{a['valence']:+.2f} a{a['arousal']:.2f} temp {rec['temp']:.2f} "
                  f"| drives {rec['drives']} | ws [{ws}]")
    print(f"[final] mood {mind.affect.state()['mood']} valence {mind.affect.valence:+.2f} "
          f"arousal {mind.affect.arousal:.2f} temp_scale {mind.affect.temperature_scale()} "
          f"| drives {mind.drives.get_state()} | dominant {mind.drives.get_dominant_drive()}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"input": args.input, "chain": chain, "trace": mind.trace,
                       "final_affect": mind.affect.state(), "final_drives": mind.drives.get_state()},
                      f, indent=1)
        print(f"[saved] {args.json}")

if __name__ == "__main__":
    main()
