"""bpe_eval.py — bounded word-V500 vs BPE-1025 comparison (roadmap item E).

Builds a byte-level BPE (bpe_vocab.py) over the pretrain books and answers:
  1. how much of stream text the V=500 word vocabulary drops (OOV rate),
  2. what the BPE costs in tokens (tokens/word, chars/token) at 0% OOV,
  3. at an equal GPU budget / equal raw text, does a tiny BPE transformer
     predict held-out text better than the same-size word-level model?
     Reported in bits per character over the SAME characters: the characters
     of vocabulary-500 words in the held-out sentences (word model: NLL of the
     word token; BPE model: sum of NLL of that word's subword pieces). The BPE
     model additionally gets a full-text bpc over every word (incl. OOV).

Usage
    python3.13 bpe_eval.py --pretrain_docs 20 --val_books 101 102 --budget_s 40
    python3.13 bpe_eval.py --stats_only --val_books 101 102
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from bpe_vocab import BPE, BPE_VOCAB, parse_raw_books, sentences
from predict_transformer import TransformerLM, make_blocks
from live import load_live_vocab

TINY = dict(d_model=128, n_layers=2, n_heads=4, d_ff=512, dropout=0.1, ctx=128,
            batch=64, lr=3e-4, weight_decay=0.01, warmup_frac=0.05, grad_clip=1.0, amp=True)
LN2 = math.log(2.0)


def word_train_vocab(sents):
    from collections import Counter
    cnt = Counter(w for s in sents for w in s)
    return [w for w, _ in cnt.most_common(500)]


def word_encode(sents, w2i):
    out = []
    for s in sents:
        ids = [w2i[w] for w in s if w in w2i]
        if len(ids) >= 2:
            out.append(ids)
    return out


def train_model(model, blocks, V, cfg, device, budget_s, lr, tag):
    n_blocks = blocks.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                            betas=(0.9, 0.95))
    steps_per_epoch = math.ceil(n_blocks / cfg["batch"])
    use_amp = cfg["amp"] and device.type == "cuda"
    t0 = time.time()
    ep = 0
    step = 0
    losses = []
    while time.time() - t0 < budget_s:
        perm = torch.randperm(n_blocks, device=device)
        lsum, nb = 0.0, 0
        for i in range(0, n_blocks, cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            xb, yb = blocks[idx, :-1], blocks[idx, 1:]
            f = 1.0 - min(1.0, (time.time() - t0) / budget_s)
            for g in opt.param_groups:
                g["lr"] = lr * (0.1 + 0.9 * f)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(xb)
                    loss = F.cross_entropy(logits.reshape(-1, V + 1), yb.reshape(-1))
            else:
                logits = model(xb)
                loss = F.cross_entropy(logits.reshape(-1, V + 1), yb.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            lsum += loss.item(); nb += 1; step += 1
            if time.time() - t0 >= budget_s:
                break
        ep += 1
        losses.append(round(lsum / max(nb, 1), 4))
        print(f"[{tag}] ep{ep} loss {losses[-1]:.3f} steps {step} t={time.time()-t0:.0f}s", flush=True)
    return {"epochs": ep, "steps": step, "losses": losses, "train_seconds": round(time.time() - t0, 1)}


@torch.no_grad()
def eval_word(model, val_s, V, ctx, device, vocab):
    """top-1/top-5 + bits per char over vocab-word characters."""
    model.eval()
    ok1 = ok5 = tot = 0
    bits = 0.0
    chars = 0
    for i in range(0, len(val_s), 128):
        chunk = val_s[i:i + 128]
        Tm = min(max(len(s) for s in chunk) - 1, ctx)
        ids = torch.zeros(len(chunk), Tm + 1, dtype=torch.long, device=device)
        lens = torch.tensor([len(s) for s in chunk])
        for j, s in enumerate(chunk):
            n = min(len(s), Tm + 1)
            ids[j, :n] = torch.tensor(s[:n], device=device)
        logits = model(ids[:, :-1])[:, :, :V]
        logp = F.log_softmax(logits.float(), -1)
        pred1 = logits.argmax(-1)
        top5 = logits.topk(5, dim=-1).indices
        for j in range(len(chunk)):
            n = min(int(lens[j]) - 1, Tm)
            tgt = ids[j, 1:n + 1]
            ok1 += int((pred1[j, :n] == tgt).sum())
            ok5 += int((top5[j, :n] == tgt[:, None]).any(-1).sum())
            tot += n
            bits += float(-logp[j, :n].gather(1, tgt[:, None]).sum())
            chars += sum(len(vocab[int(t)]) for t in tgt)
    model.train()
    return {"top1": ok1 / max(tot, 1), "top5": ok5 / max(tot, 1), "words": tot,
            "bits": bits / LN2, "chars": chars, "bpc": (bits / LN2) / max(chars, 1)}


@torch.no_grad()
def eval_bpe(model, val_words, bpe, w2i, V, ctx, device):
    """Token top-1 + bits/char on vocab-500 word characters and on all characters."""
    model.eval()
    tok_ok = tok_tot = 0
    bits_v = 0.0
    chars_v = 0
    bits_a = 0.0
    chars_a = 0
    first_ok = first_tot = 0
    for i in range(0, len(val_words), 64):
        chunk = val_words[i:i + 64]
        seqs = []
        for ws in chunk:
            toks, owner = [], []
            for wi, w in enumerate(ws):
                t = bpe.encode_word(w, leading_space=(wi > 0))
                toks.extend(t)
                owner.extend([wi] * len(t))
            seqs.append((toks, owner, ws))
        Tm = min(max(len(t) for t, _, _ in seqs) - 1, ctx)
        if Tm <= 0:
            continue
        ids = torch.zeros(len(seqs), Tm + 1, dtype=torch.long, device=device)
        for j, (toks, _, _) in enumerate(seqs):
            n = min(len(toks), Tm + 1)
            ids[j, :n] = torch.tensor(toks[:n], device=device)
        logits = model(ids[:, :-1])[:, :, :V]
        logp = F.log_softmax(logits.float(), -1)
        pred = logits.argmax(-1)
        for j, (toks, owner, ws) in enumerate(seqs):
            n = min(len(toks) - 1, Tm)
            prev_own = -1
            for k in range(n):
                tgt = toks[k + 1]
                own = owner[k + 1]
                w = ws[own]
                nb = float(-logp[j, k, tgt]) / LN2
                tok_ok += int(pred[j, k] == tgt)
                tok_tot += 1
                if own != prev_own:                  # first piece of this word
                    first_tot += 1
                    first_ok += int(pred[j, k] == tgt)
                    chars_a += len(w)
                    if w in w2i:
                        chars_v += len(w)
                    prev_own = own
                bits_a += nb
                if w in w2i:
                    bits_v += nb
    model.train()
    return {"token_top1": tok_ok / max(tok_tot, 1), "tokens_scored": tok_tot,
            "wordfirst_top1": first_ok / max(first_tot, 1),
            "bits_vocabwords": bits_v, "chars_vocabwords": chars_v,
            "bpc_vocabwords": bits_v / max(chars_v, 1),
            "bpc_all": bits_a / max(chars_a, 1), "chars_all": chars_a}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain_docs", type=int, default=20)
    ap.add_argument("--val_books", type=int, nargs="*", default=[101, 102])
    ap.add_argument("--budget_s", type=float, default=40.0, help="wall-clock train budget per model")
    ap.add_argument("--stats_only", action="store_true")
    ap.add_argument("--eval_only", action="store_true", help="reuse bpe_word_tiny.pt / bpe_tiny.pt")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out", type=str, default="bpe_results.json")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    docs = parse_raw_books()
    print(f"[data] {len(docs)} raw books parsed ({time.time()-t0:.0f}s)", flush=True)

    bpe = BPE.load(BPE_VOCAB)
    print(f"[bpe] vocab_size {bpe.vocab_size} merges {len(bpe.merges)}", flush=True)

    # ---- 1. coverage / compression stats on the stream books
    wvocab, w2i = load_live_vocab()           # the frozen V=500 live vocabulary
    n_words = oov = bpe_toks = chars = 0
    wtok = 0
    stream_sents = {b: sentences(docs[b]) for b in args.val_books}
    for b, ss in stream_sents.items():
        for s in ss:
            for i, w in enumerate(s):
                n_words += 1
                if w not in w2i:
                    oov += 1
                bpe_toks += len(bpe.encode_word(w, leading_space=(i > 0)))
                chars += len(w)
    stats = {"stream_books": list(args.val_books), "stream_words": n_words,
             "word_vocab_oov_rate": oov / max(n_words, 1),
             "bpe_tokens_per_word": bpe_toks / max(n_words, 1),
             "bpe_chars_per_token": chars / max(bpe_toks, 1),
             "word_vocab_chars_per_token_covered": None,
             "bpe_vocab_size": bpe.vocab_size, "word_vocab_size": len(wvocab)}
    cov_chars = sum(len(w) for b, ss in stream_sents.items() for s in ss for w in s if w in w2i)
    cov_tok = sum(1 for b, ss in stream_sents.items() for s in ss for w in s if w in w2i)
    stats["word_vocab_chars_per_token_covered"] = cov_chars / max(cov_tok, 1)
    stats["word_vocab_token_coverage"] = cov_tok / max(n_words, 1)
    stats["word_vocab_char_coverage"] = cov_chars / max(chars, 1)
    print(f"[stats] stream words {n_words} | V500 OOV {stats['word_vocab_oov_rate']*100:.1f}% | "
          f"BPE {stats['bpe_tokens_per_word']:.2f} tok/word {stats['bpe_chars_per_token']:.2f} ch/tok",
          flush=True)
    # sanity: round-trip
    probe = "the quick brown fox jumps over the lazy dog's back"
    rt = bpe.decode(bpe.encode(probe))
    stats["bpe_roundtrip_ok"] = (rt == probe)

    result = {"stats": stats, "config": {"pretrain_docs": args.pretrain_docs,
                                          "val_books": args.val_books,
                                          "budget_s": args.budget_s, "tiny": TINY,
                                          "device": str(device)}}
    if args.stats_only:
        Path(args.out).write_text(json.dumps(result, indent=1))
        print(f"[saved] {args.out}")
        return

    # ---- 2. data for the tiny models (same sentences, same pretrain books)
    train_words = [s for d in docs[:args.pretrain_docs] for s in sentences(d)]
    val_words = [s for b in args.val_books for s in stream_sents[b][int(len(stream_sents[b]) * 0.9):]]
    wv2, w2i2 = word_train_vocab(train_words), None
    w2i2 = {w: i for i, w in enumerate(wv2)}
    w_train = word_encode(train_words, w2i2)
    w_val = word_encode(val_words, w2i2)
    b_train = [bpe.encode_sentence(words, eos=False) for words in train_words]
    print(f"[data] train sents {len(train_words)} | word tokens {sum(map(len, w_train))} | "
          f"bpe tokens {sum(map(len, b_train))} | val sents {len(w_val)}", flush=True)

    torch.manual_seed(0); random.seed(0)
    device_run = device
    ctx = TINY["ctx"]
    out = {"stats": stats}

    bpe_tag = f"bpe{bpe.vocab_size}_tiny"
    train_by_tag = {"word500_tiny": w_train, bpe_tag: b_train}
    out = {"stats": stats}
    prev = {}
    if args.eval_only and Path(args.out).exists():
        prev = json.loads(Path(args.out).read_text())
        for k, v in (("word500_tiny", "word500_tiny"), (bpe_tag, bpe_tag)):
            if k in prev:
                out[v] = {"params": prev[k].get("params"), "train": prev[k].get("train", {})}
    for tag, V, val_or_ids in (
        ("word500_tiny", len(wv2), w_val),
        (bpe_tag, bpe.vocab_size, val_words),
    ):
        ckpt = Path("bpe_word_tiny.pt" if tag == "word500_tiny" else "bpe_tiny.pt")
        blocks = None
        if args.eval_only and ckpt.exists():
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            model = TransformerLM(V, TINY).to(device_run)
            model.load_state_dict(ck["state"])
            wv2_ck = ck.get("vocab") or wv2
            nparams = sum(p.numel() for p in model.parameters())
            tr = dict(ck.get("train") or {})
            tr["reused_checkpoint"] = str(ckpt)
        else:
            torch.manual_seed(0)
            model = TransformerLM(V, TINY).to(device_run)
            blocks = make_blocks(train_by_tag[tag], V, ctx).to(device_run)
            nparams = sum(p.numel() for p in model.parameters())
            tr = train_model(model, blocks, V, TINY, device_run, args.budget_s, TINY["lr"], tag)
        if tag == "word500_tiny":
            if args.eval_only:
                w2i2 = {w: i for i, w in enumerate(wv2_ck)}
                wv2 = wv2_ck
            ev = eval_word(model, val_or_ids, V, ctx, device_run, wv2)
        else:
            ev = eval_bpe(model, val_or_ids, bpe, w2i2, V, ctx, device_run)
        rec = {"params": nparams, "train": tr, "eval": ev}
        out[tag] = rec
        print(f"[{tag}] params {nparams/1e6:.2f}M | {ev}", flush=True)
        if not args.eval_only:
            torch.save({"cfg": TINY, "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "vocab": (wv2 if tag == "word500_tiny" else None), "bpe": tag.startswith("bpe"),
                        "eval": ev, "train": tr}, ckpt)
        del model
        if blocks is not None:
            del blocks
        if device_run.type == "cuda":
            torch.cuda.empty_cache()

    w = out["word500_tiny"]["eval"]
    b = out[bpe_tag]["eval"]
    out["config"] = {"pretrain_docs": args.pretrain_docs, "val_books": args.val_books,
                     "budget_s": args.budget_s, "tiny": TINY, "device": str(device),
                     "bpe_vocab": str(BPE_VOCAB), "bpe_vocab_size": bpe.vocab_size}
    out["compare"] = {
        "bpc_vocabwords_word": round(w["bpc"], 4), "bpc_vocabwords_bpe": round(b["bpc_vocabwords"], 4),
        "bpc_delta_pt_bpe_minus_word": round((b["bpc_vocabwords"] - w["bpc"]) * 100, 2),
        "bpc_all_bpe": round(b["bpc_all"], 4),
        "word_top1": round(w["top1"], 4), "word_top5": round(w["top5"], 4),
        "bpe_token_top1": round(b["token_top1"], 4),
        "bpe_wordfirst_top1": round(b["wordfirst_top1"], 4),
        "bpe_chars_covered_vs_word": round(b["chars_vocabwords"] / max(w["chars"], 1), 4),
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"[compare] {out['compare']}", flush=True)
    print(f"[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
