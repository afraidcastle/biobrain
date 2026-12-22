import torch
import torch.nn as nn
import torch.nn.functional as F
from bio_brain import (
    BioBrain, word_to_stimulus, decode_activity,
    load_brain, CHECKPOINT_PATH, STEPS, K_HIDDEN, k_wta,
)

# ---------- special tokens ----------
PAD, BOS, EOS = 0, 1, 2
SPECIAL = {"<pad>": PAD, "<bos>": BOS, "<eos>": EOS}


from brain_dataset import get_speech_training_for_cortex, get_emotion_tokens

BOOTSTRAP = get_speech_training_for_cortex()  # all 40 examples
EMOTIONS = get_emotion_tokens()


def build_vocab(sentences):
    words = set(SPECIAL.keys())
    words.update(f"<{e}>" for e in EMOTIONS)          # emotion tokens
    for _, concept, s in sentences:
        words.add(concept)                             # concept tokens (e.g. meow)
        words.update(s.split())
    w2i = {w: i for i, w in enumerate(sorted(words))}
    i2w = {i: w for w, i in w2i.items()}
    return w2i, i2w


class SpeechCortex(nn.Module):
    """Broca's area: a small GRU that turns (emotion, concept) into fluent words."""

    def __init__(self, vocab_size, embed_dim=32, hidden_dim=64):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        o, hidden = self.gru(self.embed(x), hidden)
        return self.out(o), hidden

    def train_step(self, prompt_ids, target_ids, optim):
        full = prompt_ids + target_ids
        x = torch.tensor([full[:-1]])                 # feed everything except last token
        logits, _ = self.forward(x)                   # [1, len(full)-1, vocab]

        # logits[i] predicts full[i+1]. The target starts at full[len(prompt)].
        # So the predicting positions start at index len(prompt)-1.
        start = len(prompt_ids) - 1
        pred = logits[0, start:, :]                   # [len(target), vocab]
        y = torch.tensor(target_ids)                  # [len(target)]

        loss = F.cross_entropy(pred, y)
        optim.zero_grad(); loss.backward(); optim.step()
        return loss.item()

    @torch.no_grad()
    def generate(self, prompt_ids, i2w, max_len=12, temperature=0.8):
        self.eval()
        logits, hidden = self.forward(torch.tensor([prompt_ids]))
        nxt = logits[0, -1]
        words = []
        for _ in range(max_len):
            p = F.softmax(nxt / temperature, dim=-1)
            idx = int(torch.multinomial(p, 1).item())
            if idx == EOS:
                break
            words.append(i2w[idx])
            logits, hidden = self.forward(torch.tensor([[idx]]), hidden)
            nxt = logits[0, -1]
        return " ".join(words)


class Cortex(nn.Module):
    """Hippocampus (SNN) + Limbic (emotion) + Broca (speech), wired together."""

    def __init__(self, hippocampus, speech, w2i, i2w, concept_vocab):
        super().__init__()
        self.hippocampus = hippocampus
        self.speech = speech
        self.w2i, self.i2w = w2i, i2w
        self.concept_vocab = concept_vocab

    def _run_hippocampus(self, text):
        stimulus = word_to_stimulus(text)
        self.hippocampus.hidden_layer.reset_state()
        acc = torch.zeros(self.hippocampus.hidden_size)
        for _ in range(STEPS):
            acc += self.hippocampus.hidden_layer(self.hippocampus.w1(stimulus))
        h = k_wta(acc, k=K_HIDDEN)
        o = torch.relu(self.hippocampus.w2(h))
        return decode_activity(o, self.concept_vocab)

    @torch.no_grad()
    def speak(self, text, emotion="calm"):
        # 1. hippocampus: what concept does this evoke?
        concept = self._run_hippocampus(text)
        # 2. limbic: emotional tone (plug your DriveSystem here)
        emo_tok = f"<{emotion}>"
        # 3. broca: build prompt <bos> <emotion> <concept> and generate
        prompt = [BOS, self.w2i.get(emo_tok, BOS)]
        if concept in self.w2i:
            prompt.append(self.w2i[concept])
        sentence = self.speech.generate(prompt, self.i2w)
        return concept, emotion, sentence


def train_broca(speech, w2i, epochs=300):
    optim = torch.optim.Adam(speech.parameters(), lr=1e-3)
    for ep in range(epochs):
        total = 0.0
        for emo, concept, sentence in BOOTSTRAP:
            prompt = [BOS, w2i[f"<{emo}>"]]
            if concept in w2i:
                prompt.append(w2i[concept])
            target = [w2i[w] for w in sentence.split()] + [EOS]
            total += speech.train_step(prompt, target, optim)
        if (ep + 1) % 50 == 0:
            print(f"[broca epoch {ep+1}] loss {total/len(BOOTSTRAP):.3f}")


def main():
    # load the trained hippocampus
    hippo = BioBrain()
    print("hippocampus loaded:", load_brain(hippo, CHECKPOINT_PATH))

    # build the speech module
    w2i, i2w = build_vocab(BOOTSTRAP)
    speech = SpeechCortex(vocab_size=len(w2i))
    print("[training Broca's area on seed data...]")
    train_broca(speech, w2i, epochs=300)

    # concept vocabulary the hippocampus knows
    concept_vocab = {w: word_to_stimulus(w) for _, _, s in BOOTSTRAP
                     for w in s.split()}
    for pair in [("apple","eat"), ("book","read"), ("bed","sleep"),
                 ("water","drink"), ("cat","meow"), ("hello","hi")]:
        concept_vocab[pair[0]] = word_to_stimulus(pair[0])
        concept_vocab[pair[1]] = word_to_stimulus(pair[1])

    cortex = Cortex(hippo, speech, w2i, i2w, concept_vocab)

    print("\n=== Cortex speaking ===")
    while True:
        try:
            text = input("\nYou> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if text in {"exit", "quit"}:
            break
        emotion = input("Emotion (social/curious/bored/calm)> ").strip().lower() or "calm"
        concept, emo, sentence = cortex.speak(text, emotion)
        print(f"[hippocampus] concept = '{concept}'")
        print(f"[limbic]      tone    = '{emo}'")
        print(f"[broca]       speech  = '{sentence}'")


if __name__ == "__main__":
    main()