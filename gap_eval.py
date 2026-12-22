"""gap_eval.py — measure the real gap between our word-level transformer and a
pretrained GPT-2 properly.

Why not top-1 over V=500 only: that protocol filters out 38.5% of tokens
(56% of characters), so the two models are being scored on an unnatural,
narrow task. The fair axis is likelihood on identical text:

  1. FILTERED STREAM (both models score the exact same lowercased, V=500-filtered
     sentences, teacher-forced, target words j>=1 — the text `live_base.pt` can see):
       - bits per character (BPC) = total NLL nats / ln 2 / target characters
       - nats per word, word perplexity
       - paired bootstrap CI over sentences for the BPC difference
  2. RAW STREAM (all words, no filtering): GPT-2 BPC on the unfiltered text and the
     coverage our V=500 word model has (chars/tokens it can actually score).
     Our model cannot score OOV words; the tiny BPE model's bpc_all from
     bpe_results.json is reported for reference.
  3. Word-level top-1/top-5 on closed V=500 come from compare_models.py.

Protocol notes: held-out = last 10% of stream books 100-101 (200 sents each,
the benchmark v1 stream books); context resets per sentence for both models
(same convention as our training); target = words 1..n-1 (word 0 unscored for
both). Lowercased words only (no punctuation, as in parse_books).
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from live import parse_books, build_vocab, PRETRAIN_DOCS
import benchmark as B

RESULTS = Path("gap_eval.json")


def filtered_sentences(books_raw, w2i, n_sents=200):
    out = []
    for bi in (100, 101):
        b = books_raw[bi]
        k = int(len(b) * 0.9)
        test = b[k:k + n_sents]
        filt = []
        for s in test:
            ws = [w for w in s if w in w2i]
            if len(ws) >= 2:
                filt.append(ws)
        out.append((bi, test, filt))
    return out


# ----------------------------------------------------------------- our model
@torch.inference_mode()
def score_ours(model, vocab, w2i, filt_by_book, device):
    per = []
    for bi, test, filt in filt_by_book:
        for i in range(0, len(filt), 64):
            chunk = filt[i:i + 64]
            ids = [[w2i[w] for w in ws] for ws in chunk]
            Tmax = max(len(x) for x in ids) - 1
            t = torch.zeros(len(ids), Tmax + 1, dtype=torch.long, device=device)
            for r, x in enumerate(ids):
                t[r, :len(x)] = torch.tensor(x, device=device)
            logits = model(t[:, :-1])                     # (B, Tmax, 501) full dist incl EOS
            logp = F.log_softmax(logits.float(), dim=-1)
            for r, x in enumerate(ids):
                n = len(x) - 1
                tgt = torch.tensor(x[1:], device=device)
                nll = -logp[r, torch.arange(n, device=device), tgt].sum().item()
                chars = sum(len(vocab[j]) + 1 for j in x[1:])
                per.append({"book": bi, "nats": nll, "chars": chars, "words": n,
                            "nats_per_word": nll / max(n, 1)})
    return per


# ---------------------------------------------------------------------- GPT-2
@torch.inference_mode()
def score_gpt_filtered(g, tok, filt_by_book, device):
    per = []
    for bi, test, filt in filt_by_book:
        for ws in filt:
            toks = [tok.encode(" " + w, add_special_tokens=False) for w in ws]
            ids = [x for t in toks for x in t]
            start = []
            a = 0
            for t in toks:
                start.append(a); a += len(t)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            logits = g(input_ids=inp, use_cache=False).logits.float()
            lp = F.log_softmax(logits[0], dim=-1)
            nats = 0.0
            for j in range(1, len(ws)):
                a0 = start[j]; lj = len(toks[j])
                # predicting tokens ids[a0..a0+lj-1] from positions a0-1..a0+lj-2
                pos = torch.arange(a0 - 1, a0 - 1 + lj, device=device)
                tgt = torch.tensor(ids[a0:a0 + lj], device=device)
                nats += -float(lp[pos, tgt].sum())
            chars = sum(len(w) + 1 for w in ws[1:])
            per.append({"book": bi, "nats": nats, "chars": chars,
                        "words": len(ws) - 1, "nats_per_word": nats / max(len(ws) - 1, 1)})
    return per


@torch.inference_mode()
def score_gpt_raw(g, tok, filt_by_book, device):
    """GPT-2 BPC on the RAW (unfiltered) held-out sentences, same convention."""
    per = []
    for bi, test, filt in filt_by_book:
        for ws in test:
            if len(ws) < 2:
                continue
            toks = [tok.encode(" " + w, add_special_tokens=False) for w in ws]
            ids = [x for t in toks for x in t]
            if len(ids) > 1021:
                continue
            start = []
            a = 0
            for t in toks:
                start.append(a); a += len(t)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            logits = g(input_ids=inp, use_cache=False).logits.float()
            lp = F.log_softmax(logits[0], dim=-1)
            nats = 0.0
            for j in range(1, len(ws)):
                a0 = start[j]; lj = len(toks[j])
                pos = torch.arange(a0 - 1, a0 - 1 + lj, device=device)
                tgt = torch.tensor(ids[a0:a0 + lj], device=device)
                nats += -float(lp[pos, tgt].sum())
            chars = sum(len(w) + 1 for w in ws[1:])
            per.append({"book": bi, "nats": nats, "chars": chars,
                        "words": len(ws) - 1, "nats_per_word": nats / max(len(ws) - 1, 1)})
    return per


@torch.inference_mode()
def gpt2_doc_bpb(g, tok, filt_by_book, device, window=1024):
    """GPT-2 bits-per-byte on the raw concatenated held-out text with its normal
    1024-token context (no per-sentence reset), disjoint windows."""
    text = " ".join(" ".join(s) for _, test, _ in filt_by_book for s in test)
    ids = tok.encode(text, add_special_tokens=False)
    blen = {}
    nll_total = 0.0
    bytes_total = 0
    n_windows = 0
    for st in range(0, len(ids), window):
        chunk = ids[st:st + window]
        if len(chunk) < 2:
            continue
        inp = torch.tensor([chunk], dtype=torch.long, device=device)
        logits = g(input_ids=inp, use_cache=False).logits.float()
        lp = F.log_softmax(logits[0], dim=-1)
        pos = torch.arange(0, len(chunk) - 1, device=device)
        tgts = torch.tensor(chunk[1:], device=device)
        nll_total += -float(lp[pos, tgts].sum())
        for i in chunk[1:]:
            if i not in blen:
                blen[i] = len(tok.decode([i]).encode("utf-8"))
            bytes_total += blen[i]
        n_windows += 1
    return {"bpb": round(nll_total / math.log(2) / max(bytes_total, 1), 3),
            "windows": n_windows, "tokens": len(ids), "bytes": bytes_total}


def bpc(per, key_nats="nats", key_chars="chars"):
    nats = sum(p[key_nats] for p in per)
    chars = sum(p[key_chars] for p in per)
    return nats / math.log(2) / max(chars, 1), nats, chars


def paired_bootstrap(per_a, per_b, n_boot=2000, seed=0):
    """Paired bootstrap over sentences (same order required)."""
    rng = random.Random(seed)
    n = min(len(per_a), len(per_b))
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        na = sum(per_a[i]["nats"] for i in idx); ca = sum(per_a[i]["chars"] for i in idx)
        nb = sum(per_b[i]["nats"] for i in idx); cb = sum(per_b[i]["chars"] for i in idx)
        diffs.append((na / math.log(2) / max(ca, 1)) - (nb / math.log(2) / max(cb, 1)))
    diffs.sort()
    lo = diffs[int(0.025 * n_boot)]; hi = diffs[int(0.975 * n_boot)]
    mean = sum(diffs) / n_boot
    return {"mean": round(mean, 3), "ci95": [round(lo, 3), round(hi, 3)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="gpt2")
    ap.add_argument("--sents", type=int, default=200)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out", type=str, default=str(RESULTS))
    args = ap.parse_args()
    t0 = time.time()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    books = parse_books()
    pretrain = books[:PRETRAIN_DOCS]
    vocab, w2i = build_vocab(pretrain)
    filt_by_book = filtered_sentences(books, w2i, n_sents=args.sents)

    # coverage of the V=500 word model on the raw held-out stream
    raw_words = sum(len(s) for _, test, _ in filt_by_book for s in test)
    raw_chars = sum(len(w) + 1 for _, test, _ in filt_by_book for s in test for w in s)
    cov_words = sum(sum(1 for w in s if w in w2i) for _, test, _ in filt_by_book for s in test)
    cov_chars = sum(len(w) + 1 for _, test, _ in filt_by_book for s in test for w in s if w in w2i)
    cov = {"words": cov_words / max(raw_words, 1), "chars": cov_chars / max(raw_chars, 1),
           "raw_words": raw_words, "raw_chars": raw_chars}
    print(f"[coverage V=500] tokens {cov_words}/{raw_words} = {cov['words']*100:.1f}% | "
          f"chars {cov_chars}/{raw_chars} = {cov['chars']*100:.1f}%")

    model = B.load_model(device)
    ours = score_ours(model, vocab, w2i, filt_by_book, device)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained(args.model)
    g = GPT2LMHeadModel.from_pretrained(args.model).to(device)
    if device.type == "cuda":
        g = g.half()
    g.eval()
    gpt_filt = score_gpt_filtered(g, tok, filt_by_book, device)
    gpt_raw = score_gpt_raw(g, tok, filt_by_book, device)
    doc_bpb = gpt2_doc_bpb(g, tok, filt_by_book, device)

    n = min(len(ours), len(gpt_filt))
    ours, gpt_filt = ours[:n], gpt_filt[:n]
    b_ours, nat_ours, ch_ours = bpc(ours)
    b_gpt, nat_gpt, ch_gpt = bpc(gpt_filt)
    b_raw, nat_raw, ch_raw = bpc(gpt_raw)
    boot = paired_bootstrap(ours, gpt_filt)
    out = {
        "protocol": "held-out last-10% of stream books 100-101 (200 sents each), "
                    "lowercase words, per-sentence teacher forcing, targets words 1..n-1",
        "coverage_v500": cov,
        "filtered_stream": {
            "n_sentences": n,
            "chars_scored": ch_ours,
            "our_transformer_3.3M": {
                "bpc": round(b_ours, 3),
                "nats_per_word": round(sum(p["nats"] for p in ours) / max(sum(p["words"] for p in ours), 1), 3),
                "ppl_word": round(math.exp(sum(p["nats"] for p in ours) / max(sum(p["words"] for p in ours), 1)), 1),
            },
            args.model: {
                "bpc": round(b_gpt, 3),
                "nats_per_word": round(sum(p["nats"] for p in gpt_filt) / max(sum(p["words"] for p in gpt_filt), 1), 3),
                "ppl_word": round(math.exp(sum(p["nats"] for p in gpt_filt) / max(sum(p["words"] for p in gpt_filt), 1)), 1),
            },
            "bpc_diff_ours_minus_gpt2": paired_bootstrap(ours, gpt_filt),
        },
        "raw_stream_gpt2": {
            "bpc": round(b_raw, 3),
            "chars_scored": ch_raw,
            "nats_per_word": round(sum(p["nats"] for p in gpt_raw) / max(sum(p["words"] for p in gpt_raw), 1), 3),
            "sentences": len(gpt_raw),
        },
        "raw_stream_gpt2_doc_context_1024": doc_bpb,
        "note": "our V=500 word model cannot score the raw stream (OOV chars uncovered); "
                "see bpe_results.json bpc_all for the tiny BPE model on the same val books",
        "seconds": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("\n=== GAP EVAL (identical text, tokenization-independent) ===")
    print(f"FILTERED stream ({n} sents, {ch_ours:,} target chars):")
    print(f"  our transformer 3.3M : BPC {b_ours:.3f} | {out['filtered_stream']['our_transformer_3.3M']['nats_per_word']:.2f} nats/word "
          f"(ppl {out['filtered_stream']['our_transformer_3.3M']['ppl_word']})")
    print(f"  {args.model} zero-shot      : BPC {b_gpt:.3f} | {out['filtered_stream'][args.model]['nats_per_word']:.2f} nats/word "
          f"(ppl {out['filtered_stream'][args.model]['ppl_word']})")
    print(f"  BPC diff (ours - gpt2): {boot['mean']:+.3f} bits/char, 95% CI {boot['ci95']}")
    print(f"RAW stream ({len(gpt_raw)} sents, {ch_raw:,} chars): {args.model} BPC {b_raw:.3f} "
          f"({out['raw_stream_gpt2']['nats_per_word']:.2f} nats/word)")
    print(f"  {args.model} doc-context 1024 (raw text, bits/byte): {doc_bpb['bpb']:.3f} "
          f"({doc_bpb['tokens']} tokens, {doc_bpb['windows']} windows)")
    print(f"  our V=500 model covers only {cov['chars']*100:.1f}% of raw characters "
          f"({cov['words']*100:.1f}% of tokens) — cannot score the rest")
    print(f"[done] wrote {args.out}  ({out['seconds']}s)")


if __name__ == "__main__":
    main()
