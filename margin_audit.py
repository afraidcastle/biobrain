# eval_bits.py
import torch
from bio_brain import (BioBrain, word_to_stimulus, stimulus_to_word,
                       k_wta, load_brain, CHECKPOINT_PATH)

STEPS, K_HIDDEN, K_OUT = 15, 15, 4
PAIRS = [
    ("hello","hi"), ("hi","hello"), ("good morning","hello"),
    ("good night","bye"), ("thank you","welcome"), ("sorry","ok"),
    ("please","yes"), ("how are you","good"), ("who are you","bio brain"),
    ("what is this","book"), ("cat","meow"), ("dog","woof"),
    ("apple","eat"), ("water","drink"), ("book","read"),
    ("bed","sleep"), ("go","stop"),
]

brain = BioBrain()
print("checkpoint loaded:", load_brain(brain, CHECKPOINT_PATH))
vocab = {w: word_to_stimulus(w) for p in PAIRS for w in p}

@torch.no_grad()
def run():
    correct = bits = 0
    for x, y in PAIRS:
        brain.hidden_layer.reset_state()
        acc = torch.zeros(brain.hidden_size)
        s = word_to_stimulus(x)
        for _ in range(STEPS):
            acc += brain.hidden_layer(brain.w1(s))
        h = k_wta(acc, k=K_HIDDEN)
        o = torch.relu(brain.w2(h))
        top = torch.topk(o, K_OUT).indices
        tgt = word_to_stimulus(y) > 0
        hit = int(sum(bool(tgt[i]) for i in top))
        got = stimulus_to_word(k_wta(o, k=K_OUT), vocab)
        ok = got == y
        correct += ok; bits += hit
        print(f"{'OK ' if ok else 'BAD'} {x:<12}->{y:<12} bits {hit}/4  got '{got}'  "
              f"hidden_active={int((h>0).sum())}")
    print(f"\nwords {correct}/{len(PAIRS)}   bits {bits}/{4*len(PAIRS)}")

run()