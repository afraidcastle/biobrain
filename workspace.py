"""workspace.py — capacity-limited global workspace (working memory).

A small slot buffer inspired by Global Workspace Theory: many modules
(perception, semantic cortex, episodic recall, drives, affect) can propose
items; only a few win access, are "broadcast" to everyone, and decay unless
refreshed. Nothing here is learned — this is the brain's blackboard.

    ws = GlobalWorkspace(capacity=5, decay=0.85, threshold=0.08, max_age=12)
    ws.step([{"key": "cat", "kind": "percept", "salience": 0.9, "source": "input"}])
    ws.top(2)         # -> [Item, Item]  (broadcast)
    ws.contents()     # -> list of dicts

Behaviour
    - every cycle all slots decay (salience *= decay) and age += 1
    - stale slots (salience < threshold or age > max_age) are evicted
    - a repeated key+kind refreshes (salience = min(1, old + new), age = 0)
    - competition: after merging, only the top `capacity` items survive
"""
from dataclasses import dataclass, asdict
import json


@dataclass
class Item:
    key: str
    kind: str = "concept"
    salience: float = 0.5
    age: int = 0
    source: str = ""


class GlobalWorkspace:
    def __init__(self, capacity=5, decay=0.85, threshold=0.08, max_age=12,
                 broadcast_threshold=0.25):
        self.capacity = int(capacity)
        self.decay = float(decay)
        self.threshold = float(threshold)
        self.max_age = int(max_age)
        self.broadcast_threshold = float(broadcast_threshold)
        self.slots: list[Item] = []
        self.cycle = 0
        self.broadcast_log: list[dict] = []
        self.dropped = 0

    # ---------------------------------------------------------------- update
    def step(self, candidates=None, dt: int = 1):
        """One cognitive cycle. candidates: list of Item or dicts with key/kind/
        salience/source. Returns the broadcast list (top items above threshold)."""
        self.cycle += 1
        for it in self.slots:
            it.salience *= self.decay ** dt
            it.age += dt
        self.slots = [it for it in self.slots
                      if it.salience >= self.threshold and it.age <= self.max_age]

        for c in (candidates or []):
            if isinstance(c, Item):
                key, kind, sal, src = c.key, c.kind, c.salience, c.source
            else:
                key = c["key"]; kind = c.get("kind", "concept")
                sal = float(c.get("salience", 0.5)); src = c.get("source", "")
            if sal < self.threshold:
                continue
            ex = next((s for s in self.slots if s.key == key and s.kind == kind), None)
            if ex is not None:
                ex.salience = min(1.0, ex.salience + sal)
                ex.age = 0
                if src:
                    ex.source = src
            else:
                self.slots.append(Item(key=key, kind=kind, salience=min(1.0, sal),
                                       age=0, source=src))

        self.slots.sort(key=lambda s: s.salience, reverse=True)
        if len(self.slots) > self.capacity:
            self.dropped += len(self.slots) - self.capacity
            self.slots = self.slots[:self.capacity]
        bc = [it for it in self.slots if it.salience >= self.broadcast_threshold]
        self.broadcast_log.append({"cycle": self.cycle,
                                   "broadcast": [(it.key, it.kind, round(it.salience, 3)) for it in bc]})
        return bc

    # ------------------------------------------------------------- read-out
    def top(self, n=None):
        n = self.capacity if n is None else n
        return list(self.slots[:n])

    def has(self, key, kind=None):
        return any(s.key == key and (kind is None or s.kind == kind) for s in self.slots)

    def contents(self):
        return [asdict(it) for it in self.slots]

    def keys(self, kind=None):
        return [s.key for s in self.slots if kind is None or s.kind == kind]

    def __len__(self):
        return len(self.slots)

    # ----------------------------------------------------------- persistence
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"capacity": self.capacity, "decay": self.decay,
                       "threshold": self.threshold, "max_age": self.max_age,
                       "cycle": self.cycle, "slots": self.contents()}, f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        ws = cls(capacity=d["capacity"], decay=d["decay"], threshold=d["threshold"],
                 max_age=d["max_age"])
        ws.cycle = d.get("cycle", 0)
        ws.slots = [Item(**s) for s in d.get("slots", [])]
        return ws
