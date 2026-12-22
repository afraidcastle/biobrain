# decode_compare.py
import torch
from bio_brain import (BioBrain, word_to_stimulus, stimulus_to_word, k_wta,
                       load_brain, CHECKPOINT_PATH, decode_activity)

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
print("loaded:", load_brain(brain, CHECKPOINT_PATH))
vocab = {w: word_to_stimulus(w) for p in PAIRS for w in p}

@torch.no_grad()
def run():
    a = b = 0
    for x, y in PAIRS:
        brain.hidden_layer.reset_state()
        acc = torch.zeros(brain.hidden_size)
        s = word_to_stimulus(x)
        for _ in range(STEPS):
            acc += brain.hidden_layer(brain.w1(s))
        o = torch.relu(brain.w2(k_wta(acc, k=K_HIDDEN)))

        binar = stimulus_to_word(k_wta(o, k=K_OUT), vocab)
        graded = decode_activity(o, vocab)
        a += binar == y
        b += graded == y

        mark = "  " if binar == graded else "->"
        print(f"{mark} {x:<12}->{y:<12} binary='{binar}'  graded='{graded}'")

        if binar != y or graded != y:
            scores = sorted(
                ((float((o * p).sum() / (o.norm() * p.norm() + 1e-6)), w)
                 for w, p in vocab.items()), reverse=True)[:2]
            print(f"      top-2 graded: {scores[0][1]}={scores[0][0]:.3f}  "
                  f"{scores[1][1]}={scores[1][0]:.3f}")
    print(f"\nbinary {a}/17   graded {b}/17")

run()