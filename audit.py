# audit.py
import torch
from bio_brain import BioBrain, word_to_stimulus, k_wta, load_brain, CHECKPOINT_PATH

STEPS, K_HIDDEN = 15, 15
PAIRS = [
    ("hello","hi"), ("hi","hello"), ("good morning","hello"),
    ("good night","bye"), ("thank you","welcome"), ("sorry","ok"),
    ("please","yes"), ("how are you","good"), ("who are you","bio brain"),
    ("what is this","book"), ("cat","meow"), ("dog","woof"),
    ("apple","eat"), ("water","drink"), ("book","read"),
    ("bed","sleep"), ("go","stop"),
]

def hidden_code(brain, word):
    brain.hidden_layer.reset_state()
    acc = torch.zeros(brain.hidden_size)
    s = word_to_stimulus(word)
    for _ in range(STEPS):
        acc += brain.hidden_layer(brain.w1(s))
    return k_wta(acc, k=K_HIDDEN)

brain = BioBrain()
load_brain(brain, CHECKPOINT_PATH)

codes, blocked = {}, 0
print("=== reachability audit ===")
for x, y in PAIRS:
    h = hidden_code(brain, x)
    codes[x] = h
    active = torch.where(h > 0)[0]
    reachable = brain.w2.mask[:, active].sum(dim=1) > 0
    target_bits = torch.where(word_to_stimulus(y) > 0)[0]
    missing = [int(b) for b in target_bits if not reachable[b]]
    if missing:
        blocked += 1
        print(f"❌ {x:<12} -> {y:<12} NO PATH to output bits {missing}")
    else:
        print(f"✅ {x:<12} -> {y:<12} all target bits reachable")
print(f"\nstructurally unlearnable: {blocked}/{len(PAIRS)}")

print("\n=== worst hidden-code collisions ===")
w = list(codes)
ov = [(int(((codes[a] > 0) & (codes[b] > 0)).sum()), a, b)
      for i, a in enumerate(w) for b in w[i+1:]]
for n, a, b in sorted(ov, reverse=True)[:8]:
    print(f"{n:>2}/15 shared: {a} <-> {b}")