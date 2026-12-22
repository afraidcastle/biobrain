"""proto_lora_bank.py — LoRA expert bank + prompt router prototype (8k).

Experts: base / sleep (runs/rental_8k/sleep_lora.pt) / task
(runs/ret_lora64_replay_8k/star_lora.pt). Measures each expert on:
  * general val retention NLL/top1
  * sleep book held-out tails (pg1661/pg2147)
  * frozen task suite (arith_mcq, sort_numbers, arith_open greedy/pass@4)
Trains a tiny feature router (task vs prose) and reports routed selection vs
single-expert baselines. Usage: python3.13 proto_lora_bank.py
"""
import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from lora_bank import LoRABankModel
from sleep_cortex import eval_ids_own
from task_sft import eval_suite, gen_arith, gen_sort, make_example
from tasks_v1 import load_tasks

ROOT = Path(__file__).resolve().parent


class BankCortex:
    """Minimal OwnCortex-compatible view over a LoRABankModel."""
    def __init__(self, bank, base_cortex):
        self.bank = bank
        self.model = bank.model
        self.tok = base_cortex.tok
        self.V = base_cortex.V
        self.d = base_cortex.d
        self.ctx = base_cortex.ctx
        self.max_ctx = base_cortex.ctx
        self.device = base_cortex.device
        self.name = "lora_bank"

    def encode(self, text):
        return self.tok.encode(text).ids

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)

    @torch.inference_mode()
    def hidden_logits(self, ids):
        if not torch.is_tensor(ids):
            ids = torch.tensor(ids, dtype=torch.long)
        dev = next(self.model.parameters()).device
        x = ids.to(dev).long().unsqueeze(0)
        if x.shape[1] > self.max_ctx:
            x = x[:, -self.max_ctx:]
        logits, _, h = self.model(x)
        return h[0].float(), logits[0].float()


def features(prompt):
    s = str(prompt)
    n = max(len(s), 1)
    words = re.findall(r"[A-Za-z]+", s)
    digits = sum(c.isdigit() for c in s)
    return np.array([
        len(s) / 100.0,
        len(words) / 20.0,
        digits / 10.0,
        digits / n,
        s.count("?") / 2.0,
        1.0 if "Answer:" in s else 0.0,
        1.0 if "Sort" in s else 0.0,
        1.0 if "->" in s else 0.0,
        s.count(",") / 5.0,
        sum(c.isupper() for c in s) / n,
        sum(len(w) for w in words) / max(len(words), 1) / 10.0,
        s.count(" ") / 30.0,
    ], dtype=np.float32)


def train_router(val_txt, seed=11):
    rng = random.Random(seed)
    examples = []
    for _ in range(700):
        p, _ = make_example(rng, 0.2)
        examples.append((features(p), 1))       # task
    # prose examples: random sentences/slices from val text
    sents = [re.sub(r"\s+", " ", s).strip() for s in re.split(r"(?<=[.!?])\s+", val_txt.replace("\n", " "))]
    sents = [s for s in sents if 20 <= len(s) <= 220]
    for _ in range(700):
        s = rng.choice(sents)
        if rng.random() < 0.3:
            k = rng.randint(30, max(35, min(200, len(s))))
            s = s[:k]
        examples.append((features(s), 0))       # prose
    rng.shuffle(examples)
    X = torch.tensor(np.stack([e[0] for e in examples]))
    Y = torch.tensor([e[1] for e in examples], dtype=torch.long)
    net = nn.Sequential(nn.Linear(X.shape[1], 24), nn.SiLU(), nn.Linear(24, 2))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(300):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(net(X), Y)
        loss.backward(); opt.step()
    net.eval()
    return net


@torch.inference_mode()
def router_probs(net, prompts):
    X = torch.tensor(np.stack([features(p) for p in prompts]))
    return torch.softmax(net(X), dim=-1)[:, 1].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default="runs/rental_8k/best.pt")
    ap.add_argument("--tag", type=str, default="8k")
    ap.add_argument("--out", type=str, default="lora_bank_proto_results.json")
    args = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapters = {"base": None, "sleep": "runs/rental_8k/sleep_lora.pt",
                "task": "runs/ret_lora64_replay_8k/star_lora.pt"}
    bank = LoRABankModel.load(ROOT / args.checkpoint, adapters, device=str(dev))
    from cortex_v2 import OwnCortex
    base_cortex = OwnCortex(ROOT / args.checkpoint, device=str(dev), auto_lora=False)
    bc = BankCortex(bank, base_cortex)
    tasks = load_tasks()
    data_dir = ROOT / "corpus_v2" / f"v2_{args.tag}"
    val_arr = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    val_ids = [int(x) for x in val_arr[:1024]]
    sf = sorted((data_dir / "stream").glob("*.bin"))
    book_ids = {}
    for name, idx in (("book_a_tail", 4), ("book_b_tail", 5)):
        arr = np.memmap(sf[idx], dtype=np.uint16, mode="r")
        book_ids[name] = [int(x) for x in arr[6000:7024]]

    res = {"protocol": {"name": "lora_bank_proto_v1", "checkpoint": args.checkpoint,
                        "adapters": adapters, "built": time.strftime("%Y-%m-%dT%H:%M:%S")},
           "experts": {}}
    task_prompts = [t["prompt"] for t in tasks if t["kind"] in ("arith_mcq", "arith_open", "sort_numbers")]
    for name in ("base", "sleep", "task"):
        bank.set_expert(name)
        ev_val = eval_ids_own(bank.model, val_ids, device=dev)
        ev_books = {k: eval_ids_own(bank.model, ids, device=dev) for k, ids in book_ids.items()}
        suite = eval_suite(bc, bank.model, tasks, val_ids, dev)
        rec = {
            "val_retention": {"n": ev_val["n"], "nll": round(ev_val["nll"], 4),
                              "top1": round(ev_val["top1"], 4)},
            "book_tails": {k: {"nll": round(v["nll"], 4), "top1": round(v["top1"], 4)}
                           for k, v in ev_books.items()},
            "task_suite": suite,
        }
        res["experts"][name] = rec
        print(f"[{name:5s}] val nll {ev_val['nll']:.4f}/top1 {ev_val['top1']*100:.1f}% | "
              f"A tail {ev_books['book_a_tail']['nll']:.4f} B tail {ev_books['book_b_tail']['nll']:.4f} | "
              f"arith_mcq {suite['arith_mcq']['acc']*100:.1f}% sort {suite['sort_numbers']['acc']*100:.1f}% "
              f"arith_open greedy {suite['arith_open']['greedy']*100:.1f}% pass4 {suite['arith_open']['pass_at_4']*100:.1f}%",
              flush=True)

    # router
    val_txt = (ROOT / "corpus_v2" / "val.txt").read_text(encoding="utf-8", errors="ignore")[:500000]
    router = train_router(val_txt)
    sents = [re.sub(r"\s+", " ", s).strip() for s in re.split(r"(?<=[.!?])\s+", val_txt.replace("\n", " "))]
    sents = [s for s in sents if 40 <= len(s) <= 200]
    rng = random.Random(99)
    prose_eval = rng.sample(sents, 200)
    tp = router_probs(router, task_prompts)
    pp = router_probs(router, prose_eval)
    route = {
        "task_prompt_acc": round(float((tp >= 0.5).mean()), 4),
        "prose_acc": round(float((pp < 0.5).mean()), 4),
        "n_task_prompts": len(task_prompts), "n_prose_prompts": len(prose_eval),
    }
    print(f"[router] task-prompt acc {route['task_prompt_acc']*100:.1f}% | "
          f"prose acc {route['prose_acc']*100:.1f}%", flush=True)

    # routed metrics: task prompts -> task expert; prose -> sleep (if better val) else base
    prose_expert = "sleep" if res["experts"]["sleep"]["val_retention"]["nll"] < res["experts"]["base"]["val_retention"]["nll"] else "base"
    task_ex = res["experts"]["task"]
    prose_ex = res["experts"][prose_expert]
    routed = {
        "task_expert": "task", "prose_expert": prose_expert,
        "task_suite": task_ex["task_suite"],
        "prose_val_retention": prose_ex["val_retention"],
        "prose_book_tails": prose_ex["book_tails"],
    }
    res["router"] = {**route, **routed}
    print(f"[bank routed] task->task (arith greedy {task_ex['task_suite']['arith_open']['greedy']*100:.1f}%, "
          f"pass4 {task_ex['task_suite']['arith_open']['pass_at_4']*100:.1f}%, sort {task_ex['task_suite']['sort_numbers']['acc']*100:.1f}%); "
          f"prose->{prose_expert} (val nll {prose_ex['val_retention']['nll']:.4f}, "
          f"book tails {prose_ex['book_tails']['book_a_tail']['nll']:.4f}/{prose_ex['book_tails']['book_b_tail']['nll']:.4f})",
          flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    out_p = ROOT / args.out
    out_p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[saved] {out_p} ({res['seconds']}s)")


if __name__ == "__main__":
    main()
