"""lora_bank.py — multi-expert LoRA bank over the frozen own cortex.

Wraps each Block linear (qkv/proj/fc1/fc2) so multiple saved LoRA adapters
(different ranks allowed) can be switched at inference without changing the
base weights. Expert 'base' = no adapter.

Usage:
    bank = LoRABankModel.load("runs/rental_8k/best.pt", {"base": None,
            "sleep": "runs/rental_8k/sleep_lora.pt",
            "task": "runs/ret_lora64_replay_8k/star_lora.pt"})
    bank.set_expert("task")
"""
import torch
import torch.nn as nn

from train_cortex import load_checkpoint


def _get_submodule(blk, name):
    if "." in name:
        parent_name, attr = name.split(".", 1)
        parent = getattr(blk, parent_name, None)
        return getattr(parent, attr, None) if parent is not None else None
    return getattr(blk, name, None)


def _set_submodule(blk, name, value):
    if "." in name:
        parent_name, attr = name.split(".", 1)
        setattr(getattr(blk, parent_name), attr, value)
    else:
        setattr(blk, name, value)


class LoRAExpertLinear(nn.Module):
    def __init__(self, base, experts):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.experts = nn.ParameterDict() if False else None
        self._experts = {}
        dev = base.weight.device
        self._experts[None] = None
        for name, payload in experts.items():
            if not payload:
                self._experts[name] = None
                continue
            A = payload[0].to(device=dev, dtype=torch.float32)
            B = payload[1].to(device=dev, dtype=torch.float32)
            self._experts[name] = (A, B, float(payload[2]))
        self.active = None

    def forward(self, x):
        y = self.base(x)
        p = self._experts.get(self.active)
        if p is None and self.active not in (None, "base"):
            p = self._experts.get(None)
        if p is not None:
            A, B, scale = p
            delta = (x.float() @ A) @ B
            y = y + (delta * scale).to(y.dtype)
        return y


class LoRABankModel:
    def __init__(self, model, adapters):
        self.model = model
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.adapters = list(adapters.keys())
        # collect flattened per-expert payloads keyed by (layer_idx, layer_name)
        parsed = {}
        for name in self.adapters:
            path = adapters[name]
            if path is None:
                continue
            ck = torch.load(path, map_location="cpu", weights_only=False)
            rank = int(ck["rank"]); alpha = float(ck["alpha"])
            scale = alpha / max(rank, 1)
            layers = {}
            for rec in ck.get("layers", []):
                key = (int(rec["layer"]), str(rec["name"]))
                layers[key] = (rec["A"].float(), rec["B"].float(), scale)
            parsed[name] = layers
        # Wrap every module named by any adapter (supports v1 and v2 blocks:
        # qkv / proj / o_proj / fc1 / fc2 / mlp.fc1 / mlp.fc2 / ...).
        self._linears = []
        for i, blk in enumerate(self.model.blocks):
            names = set()
            for layers in parsed.values():
                for (layer_idx, lname) in layers:
                    if int(layer_idx) == i:
                        names.add(str(lname))
            for lname in sorted(names):
                base = _get_submodule(blk, lname)
                if base is None or isinstance(base, LoRAExpertLinear):
                    continue
                experts = {}
                for name in self.adapters:
                    if name == "base" or name not in parsed:
                        continue
                    experts[name] = parsed[name].get((i, lname))
                wrapped = LoRAExpertLinear(base, experts)
                _set_submodule(blk, lname, wrapped)
                self._linears.append(wrapped)
        self.set_expert("base")

    @classmethod
    def load(cls, checkpoint, adapters, device=None):
        model, ck = load_checkpoint(checkpoint, device=device)
        return cls(model, adapters)

    def set_expert(self, name):
        if name not in self.adapters:
            raise KeyError(name)
        for m in getattr(self, "_linears", []):
            m.active = None if name == "base" else name
        self.active = name
