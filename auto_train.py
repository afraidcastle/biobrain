import torch
from pathlib import Path
from bio_brain import (
    BioBrain, word_to_stimulus, decode_activity, k_wta,
    save_brain, CHECKPOINT_PATH, STEPS, K_HIDDEN,
)
from brain_dataset import get_training_pairs_for_snn, get_curriculum_order

SEED = 42


def hidden_code(brain, stimulus):
    """Sparse rate code of the hidden layer: count spikes over STEPS, keep top-K."""
    brain.hidden_layer.reset_state()
    acc = torch.zeros(brain.hidden_size)
    for _ in range(STEPS):
        acc += brain.hidden_layer(brain.w1(stimulus))
    return k_wta(acc, k=K_HIDDEN)


def recall(brain, stimulus, vocab):
    """Graded decode. Same STEPS/K_HIDDEN as training."""
    h_code = hidden_code(brain, stimulus)
    o_activity = torch.relu(brain.w2(h_code))
    return decode_activity(o_activity, vocab)


def recall_bits(brain, stimulus, target, k=4):
    h_code = hidden_code(brain, stimulus)
    o_activity = torch.relu(brain.w2(h_code))
    top = torch.topk(o_activity, k).indices
    tgt = target > 0.5
    return int(sum(bool(tgt[i]) for i in top))


def evaluate(brain, dataset, vocab, verbose=True):
    correct = 0
    bits = 0
    for x, y in dataset:
        stim = word_to_stimulus(x)
        target = word_to_stimulus(y)
        got = recall(brain, stim, vocab)
        ok = (got == y)
        correct += int(ok)
        bits += recall_bits(brain, stim, target)
        if verbose:
            print(f"{'✅' if ok else '❌'} '{x:<14}' -> '{got:<14}' (target '{y}')")
    pct = 100 * correct / len(dataset)
    print(f"Accuracy: {correct}/{len(dataset)} ({pct:.1f}%)  bits {bits}/{4*len(dataset)}")
    return correct


def encode_vocab(brain, vocab):
    return {w: hidden_code(brain, stim) for w, stim in vocab.items()}


@torch.no_grad()
def grow_unreachable_synapses(brain, codes, vocab, pairs, max_new=4):
    """Structural growth: if a target output bit has no masked synapse from the
    hidden units that a stimulus actually activates, sprout a few. This is the
    synaptogenesis half of grow_and_prune, applied before readout training so no
    association is structurally blocked (e.g. please -> yes bit 27)."""
    mask = brain.w2.mask
    sprouted = 0
    for x, y in pairs:
        active = torch.where(codes[x] > 0)[0]
        if active.numel() == 0:
            continue
        for bit in torch.where(vocab[y] > 0.5)[0].tolist():
            if float(mask[bit, active].sum()) > 0.0:
                continue
            pick = active[:max_new]
            mask[bit, pick] = 1.0
            brain.w2.weight.data[bit, pick] = 0.05
            sprouted += int(pick.numel())
    return sprouted


def pretrain_hidden(brain, vocab, pairs, epochs=8, lr=0.02):
    """Phase 1 — unsupervised Oja plasticity.

    Each word's stimulus is presented once per epoch; the hidden code it evokes
    reinforces its own synapses, normalised by the Oja term so weights stay
    bounded and each hidden unit keeps a selective receptive field.
    """
    words = sorted(vocab)
    for _ in range(epochs):
        for w in words:
            h = hidden_code(brain, vocab[w])
            brain.w1.oja_update(vocab[w], h, lr=lr)
    return encode_vocab(brain, vocab)


def train_readout(brain, codes, vocab, pairs, epochs=300, lr=0.05, verbose=True):
    """Phase 2 — error-gated Hebbian readout (w1 frozen, codes cached).

    w2_ij += lr * (target_j - actual_j) * h_i   (masked, weight-bounded)
    """
    mask = brain.w2.mask
    w = (brain.w2.weight.detach() * mask).clamp(-1.0, 1.0)
    for ep in range(epochs):
        for x, y in pairs:
            h = codes[x]
            tgt = (vocab[y] > 0.5).float()
            o = torch.relu(w @ h)
            w = (w + lr * torch.outer(tgt - o, h) * mask).clamp(-1.0, 1.0)
        if (ep + 1) % 100 == 0:
            w = w * 0.999
            if verbose:
                print(f"  [epoch {ep+1}/{epochs}] w2={int(mask.sum())} edges")
    brain.w2.weight.data.copy_(w)
    return brain


def auto_train(epochs: int = 300, stage: str = "all", prune_at_end: bool = False):
    torch.manual_seed(SEED)

    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()

    brain = BioBrain()

    if stage == "all":
        curriculum = get_curriculum_order()
        print(f"\n{'='*60}")
        print(f"FULL CURRICULUM: {len(curriculum)} stages, {epochs} epochs each")
        print(f"{'='*60}")
    else:
        pairs = get_training_pairs_for_snn(stage)
        curriculum = [(stage, pairs)]
        print(f"\n{'='*60}")
        print(f"SINGLE STAGE: '{stage}' ({len(pairs)} pairs), {epochs} epochs")
        print(f"{'='*60}")

    # Build complete vocabulary upfront
    all_vocab = {}
    for _, dataset in curriculum:
        for x, y in dataset:
            all_vocab[x] = word_to_stimulus(x)
            all_vocab[y] = word_to_stimulus(y)

    print(f"[Vocabulary: {len(all_vocab)} words]")
    print(f"[w1={int(brain.w1.mask.sum())} w2={int(brain.w2.mask.sum())} edges]")

    # ---- Phase 1: self-organise the hidden layer (Oja) ----
    print(f"\n--- Hidden-layer warmup (Oja normalized Hebbian) ---")
    codes = pretrain_hidden(brain, all_vocab, None, epochs=8, lr=0.02)
    print(f"[hidden codes ready for {len(codes)} words]")
    grown = grow_unreachable_synapses(brain, codes, all_vocab,
                                      get_training_pairs_for_snn("all"))
    print(f"[synaptogenesis: {grown} new w2 synapses | w2={int(brain.w2.mask.sum())} edges]")

    # ---- Phase 2: curriculum readout training with replay ----
    seen_pairs = []
    for stage_idx, (stage_name, dataset) in enumerate(curriculum, 1):
        print(f"\n--- Stage {stage_idx}/{len(curriculum)}: {stage_name} "
              f"({len(dataset)} pairs) ---")
        seen_pairs.extend(dataset)
        train_readout(brain, codes, all_vocab, seen_pairs, epochs=epochs, lr=0.05)

        print(f"\n  [Evaluation: {stage_name}]")
        evaluate(brain, dataset, all_vocab, verbose=(len(dataset) <= 20))

    save_brain(brain, CHECKPOINT_PATH)
    print(f"\n[saved | w1={int(brain.w1.mask.sum())} w2={int(brain.w2.mask.sum())}]")

    if prune_at_end:
        print("\n=== Conservative pruning ===")
        old = brain.w2.prune_threshold
        brain.w2.prune_threshold = 0.02
        stats = brain.w2.grow_and_prune()
        brain.w2.prune_threshold = old
        print(f"[sprouted={stats['sprouted']} pruned={stats['pruned']} edges={stats['edges']}]")
        save_brain(brain, CHECKPOINT_PATH)

    if stage == "all":
        print(f"\n{'='*60}")
        print("FULL EVALUATION: Per-stage breakdown")
        print(f"{'='*60}")
        for sname, sdata in curriculum:
            print(f"\n  [{sname}]")
            evaluate(brain, sdata, all_vocab, verbose=False)

        print(f"\n{'='*60}")
        print("FULL EVALUATION: Combined")
        print(f"{'='*60}\n")
        all_pairs = get_training_pairs_for_snn("all")
        evaluate(brain, all_pairs, all_vocab, verbose=False)


if __name__ == "__main__":
    auto_train(epochs=300, stage="all", prune_at_end=False)
