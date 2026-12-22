"""Curriculum trainer: stage-by-stage learning with cumulative replay.

Uses the same two-phase scheme as auto_train.py:
  1. hidden-layer warmup  — Oja normalized Hebbian (w1)
  2. readout training     — error-gated Hebbian, replayed over all seen pairs (w2)
"""
import torch
from bio_brain import (
    BioBrain, word_to_stimulus, stimulus_to_word, decode_activity, k_wta,
    save_brain, load_brain, CHECKPOINT_PATH,
    INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE, K_WTA_HIDDEN, K_WTA_OUTPUT,
    STEPS, K_HIDDEN,
)
from brain_dataset import get_curriculum_order, get_all_association_pairs
from auto_train import (hidden_code, encode_vocab, pretrain_hidden,
                        train_readout, grow_unreachable_synapses)


def curriculum_train(epochs_per_dataset: int = 50):
    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()
        print("[Deleted old checkpoint - starting fresh]")

    brain = BioBrain()
    print(f"[Initialized fresh brain: {INPUT_SIZE} -> {HIDDEN_SIZE} -> {OUTPUT_SIZE}]")

    curriculum = get_curriculum_order()
    all_vocab = {}
    all_pairs = []

    print(f"\n{'='*60}")
    print("CURRICULUM TRAINING (Oja hidden + error-gated readout)")
    print(f"{'='*60}\n")

    for dataset_idx, (dataset_name, dataset) in enumerate(curriculum, 1):
        print(f"\n{'='*60}")
        print(f"[DATASET {dataset_idx}/{len(curriculum)}]: {dataset_name}")
        print(f"Pairs: {len(dataset)} | Epochs: {epochs_per_dataset} "
              f"| Replay: {len(all_pairs)} pairs")
        print(f"{'='*60}\n")

        for word in [w for pair in dataset for w in pair]:
            all_vocab.setdefault(word, word_to_stimulus(word))
        all_pairs.extend(dataset)

        # Phase 1: self-organise hidden layer as the vocabulary grows
        codes = pretrain_hidden(brain, all_vocab, None, epochs=3, lr=0.02)
        grow_unreachable_synapses(brain, codes, all_vocab, all_pairs)
        # Phase 2: learn the readout on every pair seen so far (replay = no forgetting)
        train_readout(brain, codes, all_vocab, all_pairs,
                      epochs=epochs_per_dataset, lr=0.05, verbose=False)

        correct = 0
        for input_word, target_word in dataset:
            got = decode_activity(
                torch.relu(brain.w2(codes[input_word])), all_vocab)
            correct += got == target_word
        print(f"[{dataset_name}] Accuracy: {correct}/{len(dataset)} "
              f"({100 * correct / len(dataset):.1f}%)")
        save_brain(brain, CHECKPOINT_PATH)

    print(f"\n{'='*60}")
    print("FINAL EVALUATION: All Datasets Combined")
    print(f"{'='*60}\n")
    codes = encode_vocab(brain, all_vocab)
    correct = 0
    for input_word, target_word in all_pairs:
        response = decode_activity(torch.relu(brain.w2(codes[input_word])), all_vocab)
        status = "✅" if response == target_word else "❌"
        if response == target_word:
            correct += 1
        print(f"{status} '{input_word:<15}' -> '{response:<15}' (Target: '{target_word}')")

    final_accuracy = 100 * correct / len(all_pairs)
    print(f"\n{'='*60}")
    print(f"FINAL ACCURACY: {correct}/{len(all_pairs)} ({final_accuracy:.1f}%)")
    print(f"Total Synapses: w1={int(brain.w1.mask.sum())}, w2={int(brain.w2.mask.sum())}")
    print(f"{'='*60}")


if __name__ == "__main__":
    curriculum_train(epochs_per_dataset=50)
