"""Train a small neural span readout over a sentential span memory.

Memory store:
  * spans = QuoteIndex snippets (header + sentence) from the 4 stored books (~46k)
  * each span has frozen pooled cortex token embeddings (mean of tok_emb from
    the 16k GELU checkpoint) + its text value
Readout:
  * trainable two-tower projection (query tower + span tower) -> cosine score
  * trained with cross-entropy over all spans on generated QA training seeds
    plus masked-sentence augmentation; dev split used only for threshold /
    early stopping; test sets are evaluated once at the end.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from retrieval_qa import QuoteIndex, DEFAULT_STORE, DEFAULT_STREAM_DIR, query_terms
from build_qa_set import build as build_qa, AUTHORS
from eval_qa_set import evaluate as lexical_eval

CKPT = ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"
TOK_PATH = ROOT / "corpus_v2/bpe_16k.json"
SCRATCH = Path(r"C:\Users\User\AppData\Local\hermes\cache\scratch")
TRAIN_SEEDS = [10101, 10102, 10103, 10104]
DEV_SEED = 10105


class SpanReadout(nn.Module):
    def __init__(self, d_in=512, d=192, dropout=0.1):
        super().__init__()
        self.q = nn.Sequential(
            nn.Linear(d_in, d_in // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_in // 2, d),
        )
        self.s = nn.Sequential(
            nn.Linear(d_in, d_in // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_in // 2, d),
        )
        self.log_temp = nn.Parameter(torch.tensor(math.log(12.0)))
        self.null = nn.Parameter(torch.randn(d) * 0.05)

    def embed_q(self, x):
        return F.normalize(self.q(x), dim=-1)

    def embed_s(self, x):
        return F.normalize(self.s(x), dim=-1)

    def embed_null(self):
        return F.normalize(self.null, dim=0)


def load_embedding_and_tokenizer():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOK_PATH))
    ck = torch.load(str(CKPT), map_location="cpu", weights_only=False)
    E = ck["model"]["tok_emb.weight"].float()
    assert E.shape[0] == tok.get_vocab_size(), (E.shape, tok.get_vocab_size())
    # center token embeddings to reduce anisotropy of pooled representations
    E = E - E.mean(0, keepdim=True)
    return E, tok


@torch.no_grad()
def pool_texts(texts, tok, E, device, max_len=64, bs=1024):
    V, d = E.shape
    out = torch.zeros(len(texts), d, dtype=torch.float32)
    E_dev = E.to(device)
    for start in range(0, len(texts), bs):
        chunk = texts[start:start + bs]
        seqs = [tok.encode(t or "", add_special_tokens=False).ids[:max_len] for t in chunk]
        seqs = [s if s else [0] for s in seqs]
        ml = max(len(s) for s in seqs)
        ids = torch.zeros(len(seqs), ml, dtype=torch.long)
        mask = torch.zeros(len(seqs), ml, dtype=torch.float32)
        for j, s in enumerate(seqs):
            ids[j, :len(s)] = torch.tensor(s, dtype=torch.long)
            mask[j, :len(s)] = 1.0
        emb = E_dev[ids.to(device)] * mask.unsqueeze(-1).to(device)
        mean = emb.sum(1) / mask.sum(1, keepdim=True).clamp_min(1.0).to(device)
        out[start:start + len(chunk)] = mean.cpu()
    return out


def spans_for_qa(qa):
    """Build the QuoteIndex span memory matching a QA set's index."""
    if qa.get("meta", {}).get("index_mode") == "unseen_stream":
        docs = {}
        for i, bid in enumerate(qa["meta"]["book_ids"]):
            a = AUTHORS[bid]
            docs[str(i)] = {"source": "corpus_v2", "id": bid, "title": a["title"],
                            "url": f"https://www.gutenberg.org/ebooks/{bid}",
                            "license": "public domain", "text": ""}
        idx = QuoteIndex(docs, stream_dir=DEFAULT_STREAM_DIR)
    else:
        idx = QuoteIndex.from_store(DEFAULT_STORE)
    return idx


def load_train_items(idx: QuoteIndex, rng: random.Random):
    spans = idx.snippets
    header_by_doc = {}
    span_by_doc_text = {}
    for i, s in enumerate(spans):
        span_by_doc_text[(s["doc_id"], s["quote"])] = i
        if s["kind"] == "header":
            header_by_doc[s["doc_id"]] = i

    def gold_index(item):
        if item.get("negative"):
            return None
        if item.get("type") in ("author_metadata", "author_topic"):
            did = str(item.get("doc_id"))
            term = item.get("term")
            if item.get("type") == "author_topic" and term:
                cands = [i for i, s in enumerate(spans)
                         if s["doc_id"] == did and s["kind"] == "sentence" and term in s["tokens"]]
                if cands:
                    cands.sort(key=lambda i: spans[i]["length"])
                    return cands[0]
            return header_by_doc.get(did)
        ans = item.get("answer_span")
        if not ans:
            return None
        did = str(item.get("doc_id"))
        key = (did, ans)
        if key in span_by_doc_text:
            return span_by_doc_text[key]
        # tolerate whitespace/filter differences: same-doc substring/overlap
        for i, s in enumerate(spans):
            if s["doc_id"] == did and s["kind"] == "sentence":
                if ans[:40].lower() in s["quote"].lower() or s["quote"][:40].lower() in ans.lower():
                    return i
        return None

    train_pos, dev_pos, train_neg, dev_neg = [], [], [], []
    for seed in TRAIN_SEEDS + [DEV_SEED]:
        path = SCRATCH / f"span_train_qa_{seed}.json"
        if not path.exists():
            with contextlib.redirect_stdout(io.StringIO()):
                build_qa(seed, str(path), f"span_train_seed_{seed}")
        qa = json.loads(path.read_text(encoding="utf-8"))
        is_dev = (seed == DEV_SEED)
        for it in qa["items"]:
            if it.get("negative"):
                (dev_neg if is_dev else train_neg).append(it)
                continue
            gi = gold_index(it)
            if gi is None:
                continue
            rec = {"query": it["query"], "gold": gi, "type": it["type"], "source": "qa_seed",
                   "doc_title": it.get("doc_title", ""),
                   "answer_keywords": it.get("answer_keywords", [])}
            (dev_pos if is_dev else train_pos).append(rec)

    # Masked-sentence augmentation (trains lexical/context span reading)
    sent_ids = [i for i, s in enumerate(spans) if s["kind"] == "sentence" and 60 <= len(s["quote"]) <= 220]
    rng.shuffle(sent_ids)
    made = 0
    for gi in sent_ids:
        if made >= 1500:
            break
        sent = spans[gi]["quote"]
        words = re.findall(r"[A-Za-z][A-Za-z'\-]{3,}", sent)
        cand = [w for w in words if len(w) >= 4 and sent.lower().count(w.lower()) == 1]
        if not cand:
            continue
        w = rng.choice(cand)
        q = re.sub(r"\b" + re.escape(w) + r"\b", "____", sent, count=1)
        if len(q.split()) < 8:
            continue
        train_pos.append({"query": q, "gold": gi, "type": "masked_span", "source": "augmentation",
                          "doc_title": "", "answer_keywords": []})
        made += 1
    return train_pos, dev_pos, train_neg, dev_neg


@torch.no_grad()
def top_matches(model, q_feats, span_feats, device, bs=256):
    model.eval()
    S = model.embed_s(span_feats.to(device))
    nul = model.embed_null()
    top_scores, top_idx, null_scores = [], [], []
    for i in range(0, len(q_feats), bs):
        q = model.embed_q(q_feats[i:i + bs].to(device))
        sc = q @ S.T  # cosine
        vals, ix = sc.max(dim=1)
        top_scores.extend(vals.cpu().tolist())
        top_idx.extend(ix.cpu().tolist())
        null_scores.extend((q @ nul).cpu().tolist())
    return top_scores, top_idx, null_scores


@torch.no_grad()
def predict_scores(model, q_feats, spans, span_feats, device, author_flags, bs=128):
    """Predict per-query top span score/index; author/translator queries aggregate to doc header."""
    model.eval()
    S = model.embed_s(span_feats.to(device))
    nul = model.embed_null()
    header_by_doc = {}
    doc_indices = {}
    for i, s in enumerate(spans):
        doc_indices.setdefault(s["doc_id"], []).append(i)
        if s["kind"] == "header":
            header_by_doc[s["doc_id"]] = i
    doc_tensors = {d: torch.tensor(ix, dtype=torch.long, device=device)
                   for d, ix in doc_indices.items()}
    scores, idxs, nulls = [], [], []
    for start in range(0, len(q_feats), bs):
        q = model.embed_q(q_feats[start:start + bs].to(device))
        sc = q @ S.T
        nl = q @ nul
        for j in range(sc.shape[0]):
            if author_flags[start + j]:
                best_score, best_doc = -1e9, None
                for d, dix in doc_tensors.items():
                    v = float(sc[j, dix].max().item())
                    if v > best_score:
                        best_score, best_doc = v, d
                gi = header_by_doc.get(best_doc, int(sc[j].argmax().item()))
                scores.append(best_score)
                idxs.append(gi)
            else:
                v, gi = sc[j].max(dim=0)
                scores.append(float(v.item()))
                idxs.append(int(gi.item()))
        nulls.extend(nl.cpu().tolist())
    return scores, idxs, nulls


def summarize(rows):
    pos = [r for r in rows if not r["negative"]]
    neg = [r for r in rows if r["negative"]]
    p_pass = sum(r["pass"] for r in pos)
    n_abs = sum(r["pass"] for r in neg)
    total = len(rows)
    return {
        "n": total,
        "positives": len(pos),
        "pos_answered": sum(r["answered"] for r in pos),
        "pos_doc_top1": sum(r["doc_ok"] for r in pos),
        "pos_kw_in_quote": sum(r["kw_ok"] for r in pos),
        "pos_pass": p_pass,
        "negatives": len(neg),
        "neg_abstained": n_abs,
        "overall_pass": p_pass + n_abs,
        "overall_acc": round((p_pass + n_abs) / total, 4) if total else 0.0,
    }


def eval_span_set(model, qa, spans, span_feats, tok, E, device, threshold=0.0):
    items = qa["items"]
    # cache pooled query features for duplicate queries
    cache, rows = {}, []
    q_feats = torch.zeros(len(items), E.shape[1], dtype=torch.float32)
    todo, todo_idx = [], []
    for i, it in enumerate(items):
        q = it["query"]
        if q in cache:
            q_feats[i] = cache[q]
        else:
            todo.append(q); todo_idx.append(i)
    if todo:
        pooled = pool_texts(todo, tok, E, device)
        for j, i in enumerate(todo_idx):
            q_feats[i] = pooled[j]
            cache[items[i]["query"]] = pooled[j]
    author_flags = [query_terms(it["query"])[1] for it in items]
    scores, idxs, null_scores = predict_scores(model, q_feats, spans, span_feats, device, author_flags)
    for it, score, gi, null_sc in zip(items, scores, idxs, null_scores):
        sp = spans[gi]
        margin = score - null_sc
        if it.get("negative"):
            answered = margin >= threshold
            rows.append({"id": it["id"], "type": it["type"], "split": it.get("split"),
                         "negative": True, "answered": answered, "pass": not answered,
                         "score": round(score, 4), "null_score": round(null_sc, 4),
                         "margin": round(margin, 4), "best_title": sp["title"],
                         "best_quote": sp["quote"][:120]})
        else:
            title = sp["title"]
            quote = sp["quote"]
            doc_ok = bool(it.get("doc_title") and it["doc_title"].lower() in title.lower())
            kw_ok = bool(any(k.lower() in quote.lower() for k in it.get("answer_keywords", [])))
            answered = margin >= threshold
            rows.append({"id": it["id"], "type": it["type"], "split": it.get("split"),
                         "negative": False, "answered": answered, "doc_ok": doc_ok,
                         "kw_ok": kw_ok, "pass": bool(answered and doc_ok and kw_ok),
                         "score": round(score, 4), "null_score": round(null_sc, 4),
                         "margin": round(margin, 4), "best_title": title,
                         "best_quote": quote[:120]})
    by_type = {t: summarize([r for r in rows if r["type"] == t])
               for t in sorted(set(r["type"] for r in rows))}
    splits = {s: summarize([r for r in rows if r["split"] == s])
              for s in sorted(set(r["split"] for r in rows))}
    return {"overall": summarize(rows), "by_type": by_type, "splits": splits,
            "threshold": threshold, "rows": rows}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--out", default=str(ROOT / "span_readout_results.json"))
    args = ap.parse_args(argv)
    torch.manual_seed(args.seed); random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    print(f"device={device}")

    E, tok = load_embedding_and_tokenizer()
    print(f"tok_emb {tuple(E.shape)} loaded; tokenizer vocab {tok.get_vocab_size()}")

    idx = QuoteIndex.from_store(DEFAULT_STORE)
    spans = idx.snippets
    print(f"span memory: {len(spans)} spans")

    rng = random.Random(args.seed)
    train_pos, dev_pos, train_neg, dev_neg = load_train_items(idx, rng)
    print(f"training: {len(train_pos)} positives (incl. augmentation), {len(train_neg)} negatives; "
          f"dev {len(dev_pos)} pos / {len(dev_neg)} neg")
    null_label = len(spans)
    train_items = list(train_pos)
    # oversample negatives modestly so the null class is well represented
    for it in train_neg:
        for _ in range(2):
            train_items.append({"query": it["query"], "gold": null_label,
                                "type": it["type"], "source": "qa_seed_negative",
                                "doc_title": "", "answer_keywords": []})

    span_texts = [s["quote"] for s in spans]
    t1 = time.time()
    span_feats = pool_texts(span_texts, tok, E, device)
    print(f"pooled {len(spans)} spans in {time.time()-t1:.1f}s")

    # unique query pooling for train/dev
    all_train_q = [r["query"] for r in train_items]
    q_cache = {}

    def qfeat_queries(qs):
        need, need_q, out = [], [], {}
        for q in qs:
            if q in q_cache:
                out[q] = q_cache[q]
            else:
                need.append(q)
        if need:
            pooled = pool_texts(need, tok, E, device)
            for q, vec in zip(need, pooled):
                q_cache[q] = vec
                out[q] = vec
        return out

    train_q = qfeat_queries(all_train_q)
    train_qf = torch.stack([train_q[r["query"]] for r in train_items])
    train_gold = torch.tensor([r["gold"] for r in train_items], dtype=torch.long)
    dev_pos_qf = torch.stack([qfeat_queries([r["query"]])[r["query"]] for r in dev_pos])
    dev_neg_qf = torch.stack([qfeat_queries([r["query"]])[r["query"]] for r in dev_neg]) if dev_neg else torch.zeros(0, E.shape[1])

    model = SpanReadout(d_in=E.shape[1], d=args.d).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    span_feats_dev = span_feats.to(device)
    n_train = len(train_items)
    steps_per_epoch = max(1, math.ceil(n_train / args.batch))
    print(f"training: {n_train} items, {steps_per_epoch} steps/epoch x {args.epochs} epochs")
    t2 = time.time()
    best_state = None
    best_dev = (-1, 0.0, 0.0, None)
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        tot_loss = 0.0
        for st in range(steps_per_epoch):
            ix = perm[st * args.batch:(st + 1) * args.batch]
            q = train_qf[ix].to(device)
            y = train_gold[ix].to(device)
            s = model.embed_s(span_feats_dev)
            qe = model.embed_q(q)
            nul = model.embed_null()
            temp = model.log_temp.exp().clamp(1.0, 50.0)
            null_col = (qe @ nul).unsqueeze(1)
            logits = torch.cat([qe @ s.T, null_col], dim=1) * temp
            loss = F.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            ds_pos, di_pos, dn_pos = predict_scores(
                model, dev_pos_qf, spans, span_feats, device,
                [query_terms(r["query"])[1] for r in dev_pos])
            m_pos = [a - b for a, b in zip(ds_pos, dn_pos)]
            if len(dev_neg_qf):
                ds_neg, _, dn_neg = predict_scores(
                    model, dev_neg_qf, spans, span_feats, device,
                    [query_terms(it["query"])[1] for it in dev_neg])
                m_neg = [a - b for a, b in zip(ds_neg, dn_neg)]
            else:
                m_neg = []
            # dev sweep for threshold on margin (pos answered if margin>=t, neg abstain if margin<t)
            cands = sorted(set([round(x, 4) for x in m_pos + m_neg]))
            best_t, best_acc = 0.0, -1
            for t in cands:
                ok = sum(1 for x in m_pos if x >= t) + sum(1 for x in m_neg if x < t)
                if ok > best_acc:
                    best_acc, best_t = ok, t
            # doc/keyword-aware dev score at best_t
            pp = 0
            for r, gi, mg in zip(dev_pos, di_pos, m_pos):
                sp = spans[gi]
                doc_ok = bool(r.get("doc_title") and r["doc_title"].lower() in sp["title"].lower())
                kw_ok = bool(any(k.lower() in sp["quote"].lower() for k in r.get("answer_keywords", [])))
                if mg >= best_t and doc_ok and kw_ok:
                    pp += 1
            dev_score = pp + sum(1 for x in m_neg if x < best_t)
            if dev_score > best_dev[0]:
                best_dev = (dev_score, pp, best_t, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            print(f" epoch {ep:3d} loss {tot_loss/steps_per_epoch:.4f} | dev {dev_score}/{len(dev_pos)+len(m_neg)} "
                  f"(pos pass {pp}/{len(dev_pos)}, t={best_t:.3f}) ({time.time()-t2:.1f}s)")

    print(f"training done in {time.time()-t2:.1f}s; best dev {best_dev[0]}/{len(dev_pos)+len(dev_neg)} "
          f"pos pass {best_dev[1]}/{len(dev_pos)} threshold {best_dev[2]}")
    if best_dev[3] is not None:
        model.load_state_dict(best_dev[3])
    threshold = float(best_dev[2] if best_dev[2] is not None else 0.0)

    # Save checkpoint
    out_dir = ROOT / "runs" / "span_readout"
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_path = out_dir / "span_readout.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "model_cfg": {"d_in": int(E.shape[1]), "d": int(args.d), "dropout": 0.1},
        "threshold": threshold,
        "args": vars(args),
        "spans_count": len(spans),
    }, ck_path)
    print("saved", ck_path)

    # Evaluate on saved QA sets
    results = {
        "meta": {
            "model": "SpanReadout two-tower over frozen cortex token embeddings (mean-pooled spans)",
            "span_memory": len(spans),
            "train_positives": n_train,
            "dev_positives": len(dev_pos),
            "dev_negatives": len(dev_neg),
            "threshold": threshold,
            "epochs": args.epochs,
            "batch": args.batch,
            "d": args.d,
            "train_seconds": round(time.time() - t0, 1),
            "checkpoint": str(ck_path.relative_to(ROOT)),
        },
        "sets": {},
    }
    sets = [
        ("main", ROOT / "qa_set.json", idx, spans, span_feats),
        ("holdout", ROOT / "qa_set_holdout.json", idx, spans, span_feats),
    ]
    # unseen books need their own span memory/index
    unseen_path = ROOT / "qa_set_unseen.json"
    if unseen_path.exists():
        qa_u = json.loads(unseen_path.read_text(encoding="utf-8"))
        idx_u = spans_for_qa(qa_u)
        spans_u = idx_u.snippets
        feats_u = pool_texts([s["quote"] for s in spans_u], tok, E, device)
        sets.append(("unseen", unseen_path, idx_u, spans_u, feats_u))
    sets.append(("paraphrase", ROOT / "paraphrase_qa.json", idx, spans, span_feats))

    for name, path, qidx, sp_list, feats in sets:
        if not path.exists():
            continue
        qa = json.loads(path.read_text(encoding="utf-8"))
        res = eval_span_set(model, qa, sp_list, feats, tok, E, device, threshold)
        # optional lexical reference
        try:
            lex = lexical_eval(qidx, qa, use_memory=False)
            res["lexical_reference"] = lex["overall"]
        except Exception:
            pass
        results["sets"][name] = res
        o = res["overall"]
        print(f"[{name}] span readout overall {o['overall_pass']}/{o['n']} ({o['overall_acc']:.1%}) | "
              f"pos pass {o['pos_pass']}/{o['positives']} (doc {o['pos_doc_top1']}, kw {o['pos_kw_in_quote']}, "
              f"ans {o['pos_answered']}) | neg abstain {o['neg_abstained']}/{o['negatives']}")
        if "lexical_reference" in res:
            lr = res["lexical_reference"]
            print(f"   lexical ref: {lr['overall_pass']}/{lr['n']} ({lr['overall_acc']:.1%})")

    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", args.out, f"total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
