import torch
from bio_brain import BioBrain, word_to_stimulus, CHECKPOINT_PATH
from continual import ContinualBrain


def get_a1_english_dataset():
    return [
        ("hello", "hi"), ("hi", "hello"), ("good morning", "hello"),
        ("good night", "bye"), ("thank you", "welcome"), ("sorry", "ok"),
        ("please", "yes"), ("how are you", "good"), ("who are you", "bio brain"),
        ("what is this", "book"), ("cat", "meow"), ("dog", "woof"),
        ("apple", "eat"), ("water", "drink"), ("book", "read"),
        ("bed", "sleep"), ("go", "stop"),
    ]


def main():
    dataset = get_a1_english_dataset()
    known_vocab = {w: word_to_stimulus(w) for pair in dataset for w in pair}

    life = ContinualBrain(vocab=known_vocab, probe_pairs=dataset,
                          checkpoint=CHECKPOINT_PATH)
    if life.load():
        print(f"[Loaded life | w1={int(life.brain.w1.mask.sum())} "
              f"w2={int(life.brain.w2.mask.sum())} edges | "
              f"buffer={len(life.buffer)}]")
    else:
        print("[Initialized fresh brain — no checkpoint]")
    if len(life.buffer) == 0:
        life.seed_buffer(dataset)

    print("\n=== Biological Neural Simulator (continual) ===")
    print("Commands: /sleep /save /load /stats /reset  |  'exit' to quit\n")

    while True:
        try:
            user_input = input("Stimulus> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n[Interrupted]")
            break

        if not user_input:
            continue
        if user_input in {"exit", "quit"}:
            break

        if user_input == "/stats":
            st = life.status()
            print(f"[w1={st['edges_w1']} w2={st['edges_w2']} | buffer={st['buffer']} "
                  f"| drives={st['drives']} | {st['stats']}]")
            continue
        if user_input == "/sleep":
            r = life.consolidate()
            print(f"[sleep] replayed={r['replayed']} grown={r['grown']} "
                  f"pruned={r['pruned']} probe {r['probe_before']} -> {r['probe_after']} "
                  f"accepted={r['accepted']}")
            life.save()
            continue
        if user_input == "/save":
            life.save()
            print("[Saved]")
            continue
        if user_input == "/load":
            print("[Loaded]" if life.load() else "[No checkpoint found]")
            continue
        if user_input == "/reset":
            life = ContinualBrain(vocab=known_vocab, probe_pairs=dataset,
                                  checkpoint=CHECKPOINT_PATH)
            print("[Reset to untrained]")
            continue

        # Waking inference — confident, correct recalls change no weights
        pred, conf, best, _ = life.infer(user_input)
        print(f"Brain> {pred}")
        if conf < life.cfg["confidence_threshold"]:
            print(f"  [low confidence {conf:.2f} — not a well-established association]")

        # Teaching / correction: stored in the replay buffer for sleep
        try:
            teach = input("Teach? (y/n)> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if pred == "unknown" or teach == "y":
            try:
                correct = input("Correct response> ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                break
            if not correct:
                continue
            info = life.observe(user_input, correct, interaction=1.0, force=True)
            print(f"[Taught '{user_input}' → '{correct}' | surprise={info['surprise']:.2f} "
                  f"| w2 edges={int(life.brain.w2.mask.sum())}]")
        else:
            # Confident answer: log the event (drives, seen inputs), no plasticity
            life.observe(user_input, pred if pred != "unknown" else None,
                         interaction=1.0)

    life.save()
    print("[Saved life state — learning persists across sessions]")


if __name__ == "__main__":
    main()
