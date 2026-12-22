"""compare_models.py — fair head-to-head: our 3.3M word-level transformer vs
GPT-2 (124M, zero-shot) and untrained GPT-2, on identical held-out positions.

Protocol (same as benchmark v1 test sentences, books 1-2 of the stream set):
  - position = (prefix words up to t) -> target word at t+1, candidate set = the
    frozen V=500 vocab of the 100-book pretrain split (same for every model)
  - our model: argmax of logits over the 500 words
  - GPT-2: exact word probability P(w | prefix) = product of BPE sub-token
    probabilities (" w" tokenised), ranked over all 500 candidates; prefix is
    the same lowercased filtered words joined by spaces
  - baselines: unigram / bigram / trigram word counts from the pretrain split
  - untrained GPT-2: same architecture, random init (what an LM gets at "base")
"""
import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

import benchmark as B

RESULTS = Path("model_comparison.json")


# --------------------------------------------------------------- positions
def sample_positions(n_positions, seed=0, n_books=2):
    vocab, pre_train, pre_val, stream_enc = B.build_data()
    pool = []
    for bi in range(min(n_books, len(stream_enc))):
        read, test, tot = B.split_book(stream_enc[bi])
        for si, s in enumerate(test):
            for t in range(len(s) - 1):
                pool.append((bi, si, t, s))
    rng = random.Random(seed)
    sel = rng.sample(pool, min(n_positions, len(pool)))
    return vocab, pre_train, sel


# ----------------------------------------------------------- our transformer
@torch.inference_mode()
def eval_ours(vocab, sel):
    from live import LiveLearner
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = B.load_model(device)
    live = LiveLearner(model, vocab, device)
    books = sorted({p[0] for p in sel})
    preds = {}
    all_books = B.build_data()[3]
    for bi in books:
        _, test, _ = B.split_book(all_books[bi])
        with torch.inference_mode():
            for j, (h, tgt, lg) in enumerate(live.sentence_hidden(test)):
                p1 = lg.argmax(-1)
                t5 = lg.topk(5, dim=-1).indices
                for t in range(len(tgt)):
                    preds[(bi, j, t)] = (int(p1[t]), t5[t].tolist())
    ok1 = ok5 = 0
    for (bi, si, t, s) in sel:
        p = preds.get((bi, si, t))
        if not p:
            continue
        tgt = s[t + 1]
        ok1 += int(p[0] == tgt)
        ok5 += int(tgt in p[1])
    del live, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ok1 / max(len(sel), 1), ok5 / max(len(sel), 1)


# ----------------------------------------------------------------- n-grams
def eval_ngrams(pre_train, sel):
    uni = Counter(); bi = defaultdict(Counter); tri = defaultdict(Counter)
    for s in pre_train:
        for i, w in enumerate(s):
            uni[w] += 1
            if i >= 1:
                bi[s[i - 1]][w] += 1
            if i >= 2:
                tri[(s[i - 2], s[i - 1])][w] += 1
    top_uni = uni.most_common(1)[0][0]
    a0 = sum(1 for (_, _, t, s) in sel if top_uni == s[t + 1]) / max(len(sel), 1)
    def pred_bigram(s, t):
        if t >= 1 and bi.get(s[t]):
            return bi[s[t]].most_common(1)[0][0]
        return top_uni
    def pred_trigram(s, t):
        if t >= 2 and tri.get((s[t - 1], s[t])):
            return tri[(s[t - 1], s[t])].most_common(1)[0][0]
        return pred_bigram(s, t)
    a1 = sum(1 for (_, _, t, s) in sel if pred_bigram(s, t) == s[t + 1]) / max(len(sel), 1)
    a2 = sum(1 for (_, _, t, s) in sel if pred_trigram(s, t) == s[t + 1]) / max(len(sel), 1)
    return a0, a1, a2


# ------------------------------------------------------------------ GPT-2
def gpt2_score_positions(model, tok, vocab, cand_ids, sel, batch=64):
    """Exact P(word|prefix) over V candidates via sub-token products."""
    device = next(model.parameters()).device
    max_clen = max(len(c) for c in cand_ids)
    hits1 = hits5 = tot = 0
    target_scores = []
    for (bi, si, t, s) in sel:
        prefix_ids = tok.encode(" ".join(vocab[i] for i in s[:t + 1]), add_special_tokens=False)
        if not prefix_ids:
            continue
        if len(prefix_ids) + max_clen > 1024:
            prefix_ids = prefix_ids[-(1024 - max_clen):]
        plen = len(prefix_ids)
        scores = []
        with torch.inference_mode():
            for i0 in range(0, len(cand_ids), batch):
                chunk = cand_ids[i0:i0 + batch]
                seqs = [prefix_ids + c for c in chunk]
                Lmax = max(len(x) for x in seqs)
                ids = torch.full((len(seqs), Lmax), tok.eos_token_id, dtype=torch.long, device=device)
                amask = torch.zeros((len(seqs), Lmax), dtype=torch.long, device=device)
                for r, seq in enumerate(seqs):
                    ids[r, :len(seq)] = torch.tensor(seq, device=device)
                    amask[r, :len(seq)] = 1
                logits = model(input_ids=ids, attention_mask=amask, use_cache=False).logits
                seg = logits[:, plen - 1:plen - 1 + max_clen, :].float()   # [b, max_clen, Vtok]
                lse = torch.logsumexp(seg, dim=-1)                         # [b, max_clen]
                for r, c in enumerate(chunk):
                    sc = 0.0
                    for k, tid in enumerate(c):
                        sc += float(seg[r, k, tid] - lse[r, k])
                    scores.append(sc)
        scores_t = torch.tensor(scores)
        target = s[t + 1]
        tot += 1
        if int(scores_t.argmax()) == target:
            hits1 += 1
        top5 = torch.topk(scores_t, min(5, len(scores_t))).indices.tolist()
        if target in top5:
            hits5 += 1
        target_scores.append(float(scores_t[target]))
    return {"n": tot, "top1": hits1 / max(tot, 1), "top5": hits5 / max(tot, 1),
            "mean_target_logp": sum(target_scores) / max(len(target_scores), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="gpt2")
    ap.add_argument("--positions", type=int, default=200)
    ap.add_argument("--rand-positions", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", type=str, default=str(RESULTS))
    args = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(0)
    random.seed(0)

    vocab, pre_train, sel = sample_positions(args.positions)
    print(f"[data] vocab {len(vocab)} | sampled positions {len(sel)} from benchmark v1 books 1-2")

    ours1, ours5 = eval_ours(vocab, sel)
    ug, bg, tg = eval_ngrams(pre_train, sel)
    print(f"[baselines] unigram {ug*100:.1f}%  bigram {bg*100:.1f}%  trigram {tg*100:.1f}%")
    print(f"[ours] transformer 3.32M (live_base.pt) top-1 {ours1*100:.1f}% top-5 {ours5*100:.1f}% "
          f"on the same {len(sel)} positions")

    from transformers import GPT2LMHeadModel, GPT2TokenizerFast, GPT2Config
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = GPT2TokenizerFast.from_pretrained(args.model)
    cand_ids = [tok.encode(" " + w, add_special_tokens=False) for w in vocab]
    print(f"[{args.model}] loaded tokenizer | mean BPE tokens/word "
          f"{sum(map(len, cand_ids))/len(cand_ids):.2f} | device {device}")

    g = GPT2LMHeadModel.from_pretrained(args.model).to(device)
    if device.type == "cuda":
        g = g.half()
    g.eval()
    res_g = gpt2_score_positions(g, tok, vocab, cand_ids, sel, batch=args.batch)
    print(f"[{args.model}] zero-shot top-1 {res_g['top1']*100:.1f}%  top-5 {res_g['top5']*100:.1f}%  "
          f"mean log p(target) {res_g['mean_target_logp']:.2f}  ({time.time()-t0:.0f}s)")

    # untrained GPT-2 (architecture at base / random init)
    res_rand = None
    if args.rand_positions > 0:
        from transformers import GPT2Config
        cfg = GPT2Config(vocab_size=50257, n_positions=1024, n_embd=768, n_layer=12, n_head=12)
        gr = GPT2LMHeadModel(cfg).to(device)
        if device.type == "cuda":
            gr = gr.half()
        gr.eval()
        sel_r = sel[:args.rand_positions]
        res_rand = gpt2_score_positions(gr, tok, vocab, cand_ids, sel_r, batch=args.batch)
        print(f"[gpt2-untrained] top-1 {res_rand['top1']*100:.1f}%  top-5 {res_rand['top5']*100:.1f}%  "
              f"(n={res_rand['n']}, random init)")

    out = {
        "protocol": "benchmark v1 test sentences books 1-2, identical sampled positions, "
                    "closed V=500 candidate set, teacher-forced word-level top-1",
        "n_positions": len(sel),
        "ours_transformer_3.3M": {"top1": round(ours1, 4), "top5": round(ours5, 4)},
        "unigram": round(ug, 4),
        "bigram": round(bg, 4),
        "trigram": round(tg, 4),
        args.model: res_g,
        "gpt2_untrained_random_init": res_rand,
        "seconds": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"[done] wrote {args.out}")


if __name__ == "__main__":
    main()
