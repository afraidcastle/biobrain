import random
import hashlib
from pathlib import Path
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F

CHECKPOINT_PATH = Path("bio_brain.pt")
BACKUP_PATH = Path("bio_brain_backup.pt")

INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE = 64, 128, 64
STEPS    = 15
K_HIDDEN = 15

# Aliases / shared constants used by drive_brain.py, curriculum_train.py
# (brain_society.py now lives in _archive/legacy_demos/)
K_WTA_INPUT  = 8
K_WTA_HIDDEN = K_HIDDEN
K_WTA_OUTPUT = 4
MAX_FAN_OUT  = 32


class GrowingSparseSNNLayer(nn.Module):
    """Masked sparse layer: Hebbian learning + structural grow/prune."""

    def __init__(self, in_features: int, out_features: int, sprout_k: int = 2,
                 prune_threshold: float = 0.015, max_fan_out: int = 8,
                 ema_decay: float = 0.9, excitatory: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.sprout_k = sprout_k
        self.prune_threshold = prune_threshold
        self.max_fan_out = max_fan_out
        self.ema_decay = ema_decay
        self.excitatory = excitatory

        w = torch.randn(out_features, in_features) * 0.2
        if excitatory:
            w = w.abs()
        self.weight = nn.Parameter(w)

        mask = torch.zeros(out_features, in_features, dtype=torch.float32)
        for col in range(in_features):
            n = min(max_fan_out, out_features)
            rows = torch.randperm(out_features)[:n]
            mask[rows, col] = 1.0
        self.register_buffer("mask", mask)
        self.register_buffer("input_error_ema", torch.zeros(in_features))

    def forward(self, spikes: torch.Tensor) -> torch.Tensor:
        return F.linear(spikes, self.weight * self.mask)

    @torch.no_grad()
    def hebbian_update(self, pre_spikes: torch.Tensor, post_spikes: torch.Tensor,
                       lr: float = 0.025, ltd: float = 0.0):
        """Legacy raw Hebbian rule. Kept for compatibility; prefer oja_update /
        delta_update — the raw outer-product rule has no error term and saturates."""
        pre = pre_spikes.flatten()
        post = post_spikes.flatten()          # binary 0/1 required for the LTD term
        delta = torch.outer(post, pre)
        if ltd > 0.0:
            delta = delta - ltd * torch.outer(1.0 - post, pre)
        self.weight.add_(lr * delta * self.mask)
        self.weight.mul_(0.9995)
        self.weight.clamp_(0.0 if self.excitatory else -2.0, 2.0)

    @torch.no_grad()
    def oja_update(self, pre_spikes: torch.Tensor, post_spikes: torch.Tensor,
                   lr: float = 0.02, max_weight: float = 1.0):
        """Normalized Hebbian (Oja) rule for the hidden layer.

        w_ij += lr * post_i * (pre_j - w_ij)   (for active post rows)
        The -post*w term bounds each synapse, so the layer cannot run away to the
        clamp and lose its input selectivity (the old failure mode).
        """
        pre = (pre_spikes.flatten() > 0).float()
        post = (post_spikes.flatten() > 0).float()
        delta = post.unsqueeze(1) * (pre.unsqueeze(0) - self.weight)
        self.weight.add_(lr * delta * self.mask)
        self.weight.clamp_(0.0 if self.excitatory else -max_weight, max_weight)

    @torch.no_grad()
    def delta_update(self, pre_spikes: torch.Tensor,
                     post_actual: torch.Tensor, post_target: torch.Tensor,
                     lr: float = 0.05, decay: float = 1e-4,
                     max_weight: float = 1.0):
        """Three-factor / error-gated Hebbian rule: pre * (target - actual).

        This is a local delta rule (Widrow-Hoff). Unlike pure Hebbian storage it
        corrects wrong output bits instead of only reinforcing the right ones, so
        repeated presentations converge instead of saturating every row at the cap.
        """
        pre = (pre_spikes.flatten() > 0).float()
        err = post_target.flatten().float() - post_actual.flatten().float()
        self.weight.add_(lr * torch.outer(err, pre) * self.mask)
        if decay:
            self.weight.mul_(1.0 - decay)
        self.weight.clamp_(-max_weight, max_weight)

    @torch.no_grad()
    def supervised_hebbian(self, pre_spikes: torch.Tensor,
                           post_target: torch.Tensor, lr: float = 0.03):
        """Alias so older three-factor scripts don't crash (target treated as error)."""
        zeros = torch.zeros_like(post_target)
        self.delta_update(pre_spikes, zeros, post_target, lr=lr)

    @torch.no_grad()
    def record_local_error(self, pre_spikes: torch.Tensor,
                           post_actual: torch.Tensor, post_target: torch.Tensor):
        post_act = post_actual.flatten()
        post_targ = post_target.flatten()
        out_error = (post_targ - post_act).abs()
        in_error = out_error @ (self.weight * self.mask).abs()
        self.input_error_ema.mul_(self.ema_decay).add_(in_error * (1.0 - self.ema_decay))

    @torch.no_grad()
    def grow_and_prune(self) -> dict[str, int]:
        sprouted = 0
        pruned = 0

        k_inputs = min(self.sprout_k, self.in_features)
        top_inputs = torch.topk(self.input_error_ema, k=k_inputs).indices
        for col in top_inputs.tolist():
            active_rows = int((self.mask[:, col] > 0).sum().item())
            if active_rows >= self.max_fan_out:
                continue
            inactive_rows = torch.where(self.mask[:, col] == 0)[0]
            if inactive_rows.numel() == 0:
                continue
            n_add = min(self.sprout_k, inactive_rows.numel(),
                        self.max_fan_out - active_rows)
            perm = torch.randperm(inactive_rows.numel())[:n_add]
            chosen = inactive_rows[perm]
            self.mask[chosen, col] = 1.0
            self.weight[chosen, col].normal_(mean=0.0, std=0.08)
            if self.excitatory:
                self.weight[chosen, col].abs_()
            sprouted += chosen.numel()

        active_mag = self.weight.abs() * self.mask
        weak = (self.mask > 0) & (active_mag < self.prune_threshold)
        for col in range(self.in_features):
            active_count = int((self.mask[:, col] > 0).sum().item())
            if active_count <= 1:
                continue
            weak_rows = torch.where(weak[:, col])[0]
            if weak_rows.numel() == 0:
                continue
            order = torch.argsort(active_mag[weak_rows, col])
            to_drop = weak_rows[order[: active_count - 1]]
            self.mask[to_drop, col] = 0.0
            self.weight[to_drop, col] = 0.0
            pruned += to_drop.numel()

        return {"sprouted": sprouted, "pruned": pruned,
                "edges": int(self.mask.sum().item())}


class LIFNeuron(nn.Module):
    """Leaky integrate-and-fire neuron."""

    def __init__(self, size: int, tau: float = 0.85,
                 threshold: float = 1.0, reset: float = 0.0):
        super().__init__()
        self.tau = tau
        self.threshold = threshold
        self.reset = reset
        self.size = size
        self.register_buffer("v", torch.zeros(size))
        self.register_buffer("spike", torch.zeros(size))

    def forward(self, current: torch.Tensor) -> torch.Tensor:
        self.v = self.tau * self.v + current
        self.spike = (self.v >= self.threshold).float()
        self.v = torch.where(self.spike > 0, self.reset, self.v)
        return self.spike

    def reset_state(self):
        self.v.zero_()
        self.spike.zero_()


class BioBrain(nn.Module):
    def __init__(self, input_size: int = INPUT_SIZE,
                 hidden_size: int = HIDDEN_SIZE, output_size: int = OUTPUT_SIZE):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        # fan-out chosen so every target output bit is reachable (audit: 0/17 blocked)
        # and bit recall is perfect: 16/24 -> 429/440 bits, 32/48 -> 440/440.
        self.w1 = GrowingSparseSNNLayer(input_size, hidden_size,
                                        max_fan_out=32, excitatory=True)
        self.w2 = GrowingSparseSNNLayer(hidden_size, output_size, max_fan_out=48)
        self.hidden_layer = LIFNeuron(hidden_size)
        self.output_layer = LIFNeuron(output_size)

    def forward(self, x: torch.Tensor, steps: int = STEPS) -> list[torch.Tensor]:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        self.hidden_layer.reset_state()
        self.output_layer.reset_state()
        out = []
        for _ in range(steps):
            h = self.hidden_layer(self.w1(x))
            o = self.output_layer(self.w2(h))
            out.append(o.clone())
        return out

    @torch.no_grad()
    def homeostatic_sleep(self, target_rate: float = 0.1):
        """Gentle per-layer scaling. Explicit /sleep only — never mid-training."""
        for layer in (self.w1, self.w2):
            active = layer.mask > 0
            n = int(active.sum().item())
            if n == 0:
                continue
            current = (layer.weight * layer.mask).abs().sum() / n
            factor = (target_rate / (current + 1e-6)).clamp(0.95, 1.05)
            layer.weight.mul_(factor)


def k_wta(activity: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0 or (activity > 0).sum() == 0:
        return torch.zeros_like(activity)
    if (activity > 0).sum() <= k:
        return (activity > 0).float()
    _, idx = torch.topk(activity, k)
    mask = torch.zeros_like(activity)
    mask[idx] = 1.0
    return mask


def word_to_stimulus(word: str, size: int = INPUT_SIZE) -> torch.Tensor:
    word = word.strip().lower()
    stimulus = torch.zeros(size)
    hash_val = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
    rng = random.Random(hash_val)      # local RNG — no global side effects
    idx = rng.sample(range(size), k=max(3, size // 16))
    stimulus[idx] = 1.0
    return stimulus


def stimulus_to_word(stimulus: torch.Tensor, vocab: dict[str, torch.Tensor]) -> str:
    stimulus = stimulus.detach()
    if stimulus.sum() == 0:
        return "unknown"
    best_match, best_sim = "unknown", -1.0
    for word, pattern in vocab.items():
        sim = F.cosine_similarity(stimulus, pattern, dim=0).item()
        if sim > best_sim:
            best_sim, best_match = sim, word
    return best_match if best_sim > 0.2 else "unknown"


def context_to_stimulus(context: deque, vocab: dict[str, torch.Tensor],
                        size: int = INPUT_SIZE) -> torch.Tensor:
    stimulus = torch.zeros(size)
    if not context:
        return stimulus
    for i, word in enumerate(reversed(list(context))):   # most recent = strongest
        if word in vocab:
            stimulus += vocab[word] * (0.5 ** i)
    stimulus = stimulus / (stimulus.sum() + 1e-5)
    return k_wta(stimulus, k=8)


def save_brain(brain: BioBrain, path: Path):
    torch.save({"model": brain.state_dict()}, path)


def load_brain(brain: BioBrain, path: Path) -> bool:
    if not path.exists():
        return False
    data = torch.load(path, map_location="cpu", weights_only=True)
    brain.load_state_dict(data["model"])
    return True

def decode_activity(activity: torch.Tensor, vocab: dict[str, torch.Tensor],
                    min_sim: float = 0.2) -> str:
    """Decode from graded output activity rather than a binarized top-k pattern.
    Retains magnitude, so near-ties resolve by evidence strength instead of dict order."""
    a = activity.detach().flatten()
    if float(a.sum()) <= 0.0:
        return "unknown"
    a_norm = float(a.norm()) + 1e-6
    best_word, best_sim = "unknown", -1.0
    for word, pattern in vocab.items():
        p = pattern.flatten()
        sim = float((a * p).sum()) / (a_norm * (float(p.norm()) + 1e-6))
        if sim > best_sim:
            best_sim, best_word = sim, word
    return best_word if best_sim > min_sim else "unknown"