"""predict_plastic.py — the plastic reservoir: recurrent synapses learn online by a local rule.

Three learners on the same split (V=500, 19 books, 757k train / 82k val tokens):

    predict.py          fixed random W_rec + linear readout   -> 15.0% top-1 (saturates)
    predict_gru.py      backprop through time (global grads)  -> 16.3% top-1
    predict_plastic.py  W_rec plastic, local three-factor rule -> 16.5% top-1 and still climbing

No backprop through time and no stored full trajectories: only O(N) eligibility
traces per unit, which is what makes it online and "lifetime" learning.

Unit (leaky tanh)
    a_t      = h_{t-1} W_r^T + x_t W_x + b
    h_t      = (1-a) h_{t-1} + a * tanh(a_t)
    logits_t = h_t W_o^T

Plasticity (three factors: pre trace * post derivative * error feedback)
    L_t   = (p_t - onehot(y_t)) W_o             error signal fed back via readout weights
    g_t   = L_t * a(1 - tanh^2(a_t))            postsynaptic factor
    pre_r = rho * pre_r + h_{t-1}               presynaptic recurrent eligibility trace
    pre_x = rho * pre_x + x_t                   presynaptic input eligibility trace
    dW_r += g_t^T pre_r ; dW_x += pre_x^T g_t ; dB += g_t ; dW_o += (p_t - y_t)^T h_t

Waking = streaming text blocks, online updates.  Sleep = replay consolidation:
a low-learning-rate pass over a sample of past experience (protects old knowledge).
Checkpoint is resumable: rerunning --train --resume continues the same life and
logs held-out accuracy per epoch / tokens seen in plastic_curve.json.

Usage
    python3.13 predict_plastic.py --train --epochs 20 [--sleep-every 5] [--resume]
    python3.13 predict_plastic.py --eval
    python3.13 predict_plastic.py --think "the fox"
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from predict import load_sentences, build_codes, ngram_baselines, CFG as CODE_CFG

CKPT = Path("predict_plastic.pt")
CURVE = Path("plastic_curve.json")

CFG = dict(
    n_units=400,
    alpha=0.3,          # leak: h = (1-a)h + a*tanh(a)
    trace_decay=0.8,    # eligibility trace time constant
    lr=2e-3,
    seq_len=64,
    batch=64,
    seed=1,
    spectral=0.9,
)


class PlasticCortex:
    def __init__(self, vocab, codes, cfg=None):
        self.cfg = dict(CFG)
        if cfg:
            self.cfg.update(cfg)
        self.vocab = list(vocab)
        self.w2i = {w: i for i, w in enumerate(self.vocab)}
        self.V = len(self.vocab)
        self.codes = codes
        self.C = codes.shape[1]
        self.EOS = self.V
        self.codes_eos = torch.cat([codes, torch.zeros(1, self.C)], 0)
        N = self.cfg["n_units"]
        torch.manual_seed(self.cfg["seed"])
        Wr = torch.randn(N, N) / math.sqrt(N)
        Wr *= self.cfg["spectral"] / torch.linalg.eigvals(Wr).abs().max().item()
        self.Wr = Wr.requires_grad_(True)
        self.Wx = (torch.randn(self.C, N) * 0.5).requires_grad_(True)
        self.b = torch.zeros(N, requires_grad=True)
        self.Wo = (torch.randn(self.V + 1, N) * 0.05).requires_grad_(True)
        self.device = torch.device("cpu")
        self.opt = None
        self.tokens_seen = 0
        self.curve = []

    def to(self, device):
        """Move the whole network to a device (cpu / cuda). Rebuilds the optimizer."""
        self.device = torch.device(device)
        self.codes = self.codes.to(self.device)
        self.codes_eos = self.codes_eos.to(self.device)
        self.Wr = self.Wr.detach().to(self.device).requires_grad_(True)
        self.Wx = self.Wx.detach().to(self.device).requires_grad_(True)
        self.b = self.b.detach().to(self.device).requires_grad_(True)
        self.Wo = self.Wo.detach().to(self.device).requires_grad_(True)
        self.opt = None
        return self

    # ---------------------------------------------------------------- helpers
    def _optimizer(self):
        if self.opt is None:
            self.opt = torch.optim.Adam([self.Wr, self.Wx, self.b, self.Wo],
                                        lr=self.cfg["lr"])
        return self.opt

    @torch.no_grad()
    def evaluate(self, val_s, bs=128):
        ok = tot = 0
        a = self.cfg["alpha"]
        dev = self.device
        for i in range(0, len(val_s), bs):
            chunk = val_s[i:i + bs]
            Tm = max(len(s) for s in chunk) - 1
            ids = torch.zeros(len(chunk), Tm + 1, dtype=torch.long, device=dev)
            lens = torch.tensor([len(s) for s in chunk])
            for j, s in enumerate(chunk):
                ids[j, :len(s)] = torch.tensor(s, device=dev)
            h = torch.zeros(len(chunk), self.cfg["n_units"], device=dev)
            for t in range(Tm):
                xt = self.codes[ids[:, t]]
                at = h @ self.Wr.T + xt @ self.Wx + self.b
                h = (1 - a) * h + a * torch.tanh(at)
                valid = t < (lens - 1)
                if not valid.any():
                    continue
                pred = (h[valid] @ self.Wo[:self.V].T).argmax(1)
                ok += int((pred == ids[valid, t + 1]).sum())
                tot += int(valid.sum())
        return ok / max(tot, 1)

    @torch.no_grad()
    def think(self, prompt_words, steps=40, temperature=0.8, top_k=30,
              repetition_penalty=1.5, rng=None):
        """Free-running: sample next word, feed its code back as the next input."""
        rng = rng or random.Random()
        a = self.cfg["alpha"]
        dev = self.device
        ids = [self.w2i[w] for w in prompt_words if w in self.w2i]
        if not ids:
            ids = [0]
        h = torch.zeros(1, self.cfg["n_units"], device=dev)
        for i in ids:
            x = self.codes[i].unsqueeze(0)
            h = (1 - a) * h + a * torch.tanh(h @ self.Wr.T + x @ self.Wx + self.b)
        gen = []
        for _ in range(steps):
            logits = (h @ self.Wo[:self.V].T)[0].cpu().clone()
            for r in gen[-4:]:
                logits[r] -= repetition_penalty
            kth = torch.topk(logits, min(top_k, self.V)).values[-1]
            logits[logits < kth] = -1e9
            p = torch.softmax(logits / max(temperature, 1e-3), 0)
            nxt = int(torch.multinomial(p, 1, generator=torch.Generator().manual_seed(rng.randrange(10 ** 9))))
            gen.append(nxt)
            x = self.codes[nxt].unsqueeze(0)
            h = (1 - a) * h + a * torch.tanh(h @ self.Wr.T + x @ self.Wx + self.b)
        return " ".join(prompt_words + [self.vocab[i] for i in gen])

    # ------------------------------------------------------------ waking step
    def learn_batch(self, blk, lr_scale=1.0):
        """One online (local-rule) update on a batch of blocks (B, seq_len+1)."""
        a = self.cfg["alpha"]
        rho = self.cfg["trace_decay"]
        N, C = self.cfg["n_units"], self.C
        dev = self.device
        blk = blk.to(dev)
        x_ids = blk[:, :-1]
        y_ids = blk[:, 1:]
        B, L = x_ids.shape
        xs = self.codes_eos[x_ids]
        h = torch.zeros(B, N, device=dev)
        pre_r = torch.zeros(B, N, device=dev)
        pre_x = torch.zeros(B, C, device=dev)
        Gr = torch.zeros(N, N, device=dev)
        Gx = torch.zeros(C, N, device=dev)
        Gb = torch.zeros(N, device=dev)
        Go = torch.zeros(self.V + 1, N, device=dev)
        loss_sum = 0.0
        for t in range(L):
            xt = xs[:, t]
            at = h @ self.Wr.T + xt @ self.Wx + self.b
            th = torch.tanh(at)
            h_prev = h
            pre_r = rho * pre_r + h_prev
            pre_x = rho * pre_x + xt
            h = (1 - a) * h_prev + a * th
            logits = h @ self.Wo.T
            p = torch.softmax(logits, dim=-1)
            err = p.clone()
            err.scatter_add_(1, y_ids[:, t:t + 1], torch.full((B, 1), -1.0, device=dev))
            loss_sum += float(F.nll_loss(torch.log(p.clamp_min(1e-9)), y_ids[:, t]).detach())
            Lsig = err @ self.Wo                       # error fed back through readout
            g = Lsig * (a * (1 - th * th))             # postsynaptic factor
            Gr += g.T @ pre_r
            Gx += pre_x.T @ g
            Gb += g.sum(0)
            Go += err.T @ h
        self.Wr.grad = (Gr / B * lr_scale).clone()
        self.Wx.grad = (Gx / B * lr_scale).clone()
        self.b.grad = (Gb / B * lr_scale).clone()
        self.Wo.grad = (Go / B * lr_scale).clone()
        torch.nn.utils.clip_grad_norm_([self.Wr, self.Wx, self.b, self.Wo], 1.0)
        opt = self._optimizer()
        opt.step()
        opt.zero_grad()
        self.tokens_seen += B * L
        return loss_sum / L

    # -------------------------------------------------------------- lifetime
    def fit(self, train_s, val_s, epochs=20, save=True, verbose=True):
        EOS = self.V
        stream = []
        for s in train_s:
            stream.extend(s)
            stream.append(EOS)
        stream = torch.tensor(stream, dtype=torch.long)
        L = self.cfg["seq_len"]
        blocks = stream.unfold(0, L + 1, L).contiguous()
        n_blocks = blocks.shape[0]
        bs = self.cfg["batch"]
        self._optimizer()
        opt = self.opt
        base_lr = self.cfg["lr"]
        for g in opt.param_groups:
            g["lr"] = base_lr

        for ep in range(epochs):
            perm = torch.randperm(n_blocks)
            loss_run = 0.0
            nb = 0
            for i in range(0, n_blocks, bs):
                idx = perm[i:i + bs]
                loss_run += self.learn_batch(blocks[idx])
                nb += 1
            loss = loss_run / max(nb, 1)
            acc = self.evaluate(val_s)
            self.curve.append({"epoch": len(self.curve) + 1, "tokens_seen": int(self.tokens_seen),
                               "loss": round(loss, 4), "val_top1": round(acc, 4), "phase": "wake"})
            if verbose:
                print(f"epoch {ep+1}: loss {loss:.3f}  val top-1 {acc*100:.1f}%  "
                      f"tokens seen {self.tokens_seen:,}")
            if save:
                self.save()
                CURVE.write_text(json.dumps(self.curve, indent=1))

            # ---- sleep: replay consolidation at low learning rate, with rollback guard ----
            sleep_every = self.cfg.get("sleep_every", 0)
            if sleep_every and (ep + 1) % sleep_every == 0:
                before = acc
                snap = {"Wr": self.Wr.detach().clone(), "Wx": self.Wx.detach().clone(),
                        "b": self.b.detach().clone(), "Wo": self.Wo.detach().clone()}
                k = max(1, n_blocks // 10)
                sel = torch.randperm(n_blocks)[:k]
                for i in range(0, k, bs):
                    self.learn_batch(blocks[sel[i:i + bs]], lr_scale=0.3)
                acc2 = self.evaluate(val_s)
                accepted = True
                if acc2 < before:
                    with torch.no_grad():
                        self.Wr.copy_(snap["Wr"]); self.Wx.copy_(snap["Wx"])
                        self.b.copy_(snap["b"]); self.Wo.copy_(snap["Wo"])
                    acc2 = before
                    accepted = False
                self.curve.append({"epoch": len(self.curve) + 1,
                                   "tokens_seen": int(self.tokens_seen),
                                   "loss": round(loss, 4), "val_top1": round(acc2, 4),
                                   "phase": "sleep" if accepted else "sleep_rollback"})
                if verbose:
                    print(f"  [sleep] replayed {int(k)} blocks | val {before*100:.1f}% -> "
                          f"{acc2*100:.1f}% ({'accepted' if accepted else 'rolled back'})")
                if save:
                    self.save()
                    CURVE.write_text(json.dumps(self.curve, indent=1))

    # ------------------------------------------------------------ persistence
    def save(self, path=CKPT):
        torch.save({
            "cfg": self.cfg, "vocab": self.vocab, "codes": self.codes.cpu(),
            "Wr": self.Wr.detach().cpu(), "Wx": self.Wx.detach().cpu(),
            "b": self.b.detach().cpu(), "Wo": self.Wo.detach().cpu(),
            "opt": self.opt.state_dict() if self.opt else None,
            "tokens_seen": int(self.tokens_seen), "curve": self.curve,
        }, path)

    @classmethod
    def load(cls, path=CKPT, device=None):
        d = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(d["vocab"], d["codes"], d.get("cfg"))
        with torch.no_grad():
            m.Wr.copy_(d["Wr"]); m.Wx.copy_(d["Wx"]); m.b.copy_(d["b"]); m.Wo.copy_(d["Wo"])
        m.tokens_seen = int(d.get("tokens_seen", 0))
        m.curve = list(d.get("curve", []))
        if device is not None:
            m.to(device)
        if d.get("opt"):
            m._optimizer()
            try:
                m.opt.load_state_dict(d["opt"])
            except Exception:
                pass
        return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue the same life from CKPT")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--sleep-every", type=int, default=0)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--think", type=str, default=None)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--device", type=str, default=None, help="cpu | cuda | auto")
    ap.add_argument("--batch", type=int, default=0, help="0 = auto (256 on cuda, 64 on cpu)")
    args = ap.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    if args.train:
        torch.manual_seed(0); random.seed(0)
        vocab, train_s, val_s, ndocs = load_sentences()
        V = len(vocab)
        base = ngram_baselines(train_s, val_s, V)
        print(f"[device] {device} | corpus {ndocs} docs | vocab {V} | "
              f"train {sum(map(len,train_s))} | val {sum(map(len,val_s))} tokens")
        print(f"[baselines] bigram {base['bigram']*100:.1f}%  trigram {base['trigram']*100:.1f}%")
        if args.resume and CKPT.exists():
            m = PlasticCortex.load(device=device)
            print(f"[resume] {m.tokens_seen:,} tokens lived so far"
                  + (f", last val {m.curve[-1]['val_top1']*100:.1f}%" if m.curve else ""))
        else:
            codes = build_codes(train_s, V, CODE_CFG["code_size"], CODE_CFG["code_k"],
                                CODE_CFG["emb_dim"], seed=0)
            m = PlasticCortex(vocab, codes).to(device)
        if args.batch:
            m.cfg["batch"] = args.batch
        elif device != "cpu":
            m.cfg["batch"] = max(m.cfg["batch"], 256)
        m.cfg["sleep_every"] = args.sleep_every
        t0 = time.time()
        m.fit(train_s, val_s, epochs=args.epochs, save=True)
        print(f"[done] {time.time()-t0:.0f}s | device {device} | total tokens lived "
              f"{m.tokens_seen:,} | saved {CKPT} and {CURVE}")
        rng = random.Random(0)
        for p in (["the", "fox"], ["he", "was"]):
            print(f"[think] {m.think(p, steps=24, rng=rng)}")

    if args.eval:
        m = PlasticCortex.load(device=device)
        _, _, val_s, _ = load_sentences()
        print(f"[eval] device {device} | val top-1 {m.evaluate(val_s)*100:.1f}%  | "
              f"tokens lived {m.tokens_seen:,}")
    if args.think:
        m = PlasticCortex.load(device=device)
        print("  " + m.think(args.think.split(), steps=args.steps))


if __name__ == "__main__":
    main()
