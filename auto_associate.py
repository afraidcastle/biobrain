import torch
import time
import json
import random
from pathlib import Path
from datetime import datetime
from collections import deque
from bio_brain import (
    BioBrain, word_to_stimulus, decode_activity, context_to_stimulus, k_wta,
    save_brain, load_brain, CHECKPOINT_PATH, STEPS, K_HIDDEN,
)
from continual import ContinualBrain

# Use brain_dataset if available, fallback to built-in vocabulary
try:
    from brain_dataset import get_dream_vocabulary, get_all_association_pairs
except ImportError:
    def get_all_association_pairs():
        return []

    def get_dream_vocabulary():
        return [
            "hello", "hi", "good morning", "good night", "thank you", "sorry",
            "please", "how are you", "who are you", "what is this", "cat", "dog",
            "apple", "water", "book", "bed", "go", "stop", "meow", "woof",
            "eat", "drink", "read", "sleep", "welcome", "ok", "yes", "bio brain",
            "happy", "sad", "angry", "tired", "hungry", "thirsty", "scared",
            "excited", "rain", "sun", "snow", "wind", "fire", "ice", "storm",
            "love", "hate", "peace", "dream", "thought", "idea", "friend",
            "mother", "teacher", "student", "doctor", "tree", "flower", "bird",
        ]


def run_autonomous_brain(
    duration_hours: float = 24,
    dream_interval_seconds: int = 60,
    context_window: int = 5,
    log_file: str = "brain_associations.jsonl",
    noise_level: float = 0.3,
):
    """
    Autonomous associative brain: dreams + interaction, graded readout.

    Key behaviours:
      - Graded decoding (decode_activity) instead of binarized top-k
      - Same STEPS/K_HIDDEN as training for consistent hidden codes
      - Neural noise for creative association during dreams
      - No automatic pruning (checkpoint protected)
      - LTD on teaching calls to match training
    """
    device = "cpu"
    brain = BioBrain().to(device)

    if load_brain(brain, CHECKPOINT_PATH):
        print(f"[Loaded brain | w1={int(brain.w1.mask.sum())} w2={int(brain.w2.mask.sum())} edges]")
    else:
        print("[Initialized fresh brain — no checkpoint found]")

    seed_words = get_dream_vocabulary()
    vocab = {w: word_to_stimulus(w) for w in seed_words}
    context = deque(maxlen=context_window)

    # Lifetime state: same brain + replay buffer + drives as interact.py
    probe_pairs = get_all_association_pairs()
    life = ContinualBrain(brain=brain, vocab=vocab, probe_pairs=probe_pairs,
                          checkpoint=CHECKPOINT_PATH)
    life.load()
    if len(life.buffer) == 0:
        life.seed_buffer(probe_pairs)

    log_path = Path(log_file)
    log_path.write_text("")

    start_time = time.time()
    end_time = start_time + duration_hours * 3600
    dream_count = 0
    interaction_count = 0

    print(f"\n=== Autonomous Brain for {duration_hours}h | noise σ={noise_level} ===")
    print(f"Vocabulary: {len(seed_words)} words")
    print(f"Dream every {dream_interval_seconds}s | context window {context_window}")
    print(f"Logging to {log_path}")
    print("\nCommands: /status /dream /sleep /save /noise <v> /exit\n")

    last_dream_time = time.time()

    def process(combined, apply_noise=True):
        """Forward pass with graded readout. Same STEPS/K_HIDDEN as training."""
        brain.hidden_layer.reset_state()
        acc = torch.zeros(brain.hidden_size)
        for _ in range(STEPS):
            acc += brain.hidden_layer(brain.w1(combined))
        if apply_noise and noise_level > 0:
            acc = acc + torch.randn_like(acc) * noise_level
        h_code = k_wta(acc, k=K_HIDDEN)
        o_activity = torch.relu(brain.w2(h_code))
        return decode_activity(o_activity, vocab), h_code, o_activity

    while time.time() < end_time:
        # ─────────────────── DREAM ───────────────────
        if time.time() - last_dream_time >= dream_interval_seconds:
            print("\n" + "=" * 60)
            print(f"[DREAM {dream_count + 1}]  (noise σ={noise_level})")
            print("=" * 60)

            dream_seed = random.choice(list(context)) if context else random.choice(seed_words)
            print(f"Seed: '{dream_seed}'")
            chain = [dream_seed]
            current = dream_seed

            for step in range(10):
                stimulus = word_to_stimulus(current)
                ctx = context_to_stimulus(context, vocab)
                combined = k_wta(stimulus + ctx, k=10)

                next_word, _, _ = process(combined, apply_noise=True)
                chain.append(next_word)
                print(f"  {step + 1}. {current} → {next_word}")

                context.append(next_word)
                current = next_word
                if next_word == "unknown":
                    break

            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "timestamp": datetime.now().isoformat(),
                    "type": "dream",
                    "dream_number": dream_count + 1,
                    "seed": dream_seed,
                    "chain": chain,
                    "context": list(context),
                    "noise_level": noise_level,
                }) + "\n")

            dream_count += 1
            last_dream_time = time.time()
            print("=" * 60 + "\n")

        # ─────────────────── INTERACTION ───────────────────
        try:
            user_input = input("You> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n[Interrupted]")
            break

        if user_input == "/exit":
            break
        elif user_input == "/status":
            print(f"\n[Status] elapsed {(time.time() - start_time) / 3600:.2f}h")
            print(f"  dreams={dream_count} interactions={interaction_count}")
            print(f"  context={list(context)}")
            print(f"  edges w1={int(brain.w1.mask.sum())} w2={int(brain.w2.mask.sum())}")
            print(f"  noise σ={noise_level}\n")
            continue
        elif user_input == "/dream":
            last_dream_time = 0
            continue
        elif user_input == "/sleep":
            print("\n[SLEEP] bounded replay consolidation")
            r = life.consolidate()
            life.save()
            print(f"[Sleep done: replayed={r['replayed']} grown={r['grown']} "
                  f"pruned={r['pruned']} probe {r['probe_before']} -> {r['probe_after']} "
                  f"accepted={r['accepted']}]\n")
            continue
        elif user_input == "/save":
            life.save()
            print("[Checkpoint saved]\n")
            continue
        elif user_input.startswith("/noise"):
            parts = user_input.split()
            if len(parts) == 2:
                try:
                    noise_level = max(0.0, min(float(parts[1]), 1.0))
                    print(f"[noise σ={noise_level}]\n")
                except ValueError:
                    print("[usage: /noise <value>]\n")
            else:
                print(f"[noise σ={noise_level}]\n")
            continue
        elif not user_input:
            continue

        interaction_count += 1
        context.append(user_input)

        stimulus = word_to_stimulus(user_input)
        ctx = context_to_stimulus(context, vocab)
        combined = k_wta(stimulus + ctx, k=10)

        response, h_code, o_activity = process(combined, apply_noise=True)
        print(f"Brain> {response}")
        context.append(response)

        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "timestamp": datetime.now().isoformat(),
                "type": "interaction",
                "interaction_number": interaction_count,
                "input": user_input,
                "output": response,
                "context": list(context),
            }) + "\n")

        try:
            teach = input("Teach? (y/n)> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if teach == "y":
            try:
                correct = input("Correct response> ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                break
            if correct:
                info = life.observe(user_input, correct, stimulus=combined,
                                    interaction=1.0, force=True)
                print(f"[Taught '{user_input}' → '{correct}' | "
                      f"surprise={info['surprise']:.2f} | "
                      f"w2 edges={int(brain.w2.mask.sum())}]\n")
        else:
            life.observe(user_input, None, stimulus=combined, interaction=1.0)
            print()

    life.save()
    print(f"\n=== Session complete: {(time.time() - start_time) / 3600:.2f}h, "
          f"{dream_count} dreams, {interaction_count} interactions ===")
    print(f"Log: {log_path}")


if __name__ == "__main__":
    run_autonomous_brain(duration_hours=24, dream_interval_seconds=60,
                         context_window=5, noise_level=0.3)