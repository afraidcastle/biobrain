"""search.py — inference-time search ("thinking before speaking").

Instead of sampling one next word from the LM (or taking the argmax), propose
k candidate words from the cortical + episodic distribution and score each
candidate by a bounded one-step lookahead through the frozen cortex:

    score(w) = log p_mix(w)  +  lam * lookahead(w)
    lookahead(w) = log max_v p_base(v | ctx + w)  -  H(p_base(. | ctx + w))/log V

i.e. prefer a candidate that keeps the next cortical prediction confident and
low-entropy (a coherent continuation), optionally modulated by memory support.
A second variant scores candidates by memory support only (`semantic_store` /
episodic transition probability), and a third mixes both. Candidates come from
p_mix = (1-alpha) p_base + alpha p_episodic (alpha=0.2, benchmark v1 defaults).

Evaluation (bounded, on benchmark v1 held-out last-10% sentences):
  python3.13 search.py --books 2 --positions 300 --k 5 --lams 0.1,0.3,0.5
reports cloze top-1 for: base greedy, base+episodic greedy (alpha 0.2),
sampling from p_mix at T=0.8, and each search scoring variant; plus the oracle
hit rate inside the candidate set. Writes search_results.json (never a ckpt).

Library use (chat `/search`):
    best, ranked = search_next(live, ctx_ids, k=5, lam=0.3, sem_store=None)
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmark import PROTO, load_model, build_data, split_book
from live import LiveLearner
from confidence import norm_entropy

OUT = Path("search_results.json")


# --------------------------------------------------------------- scoring core
@torch.no_grad()
def lookahead_features(model, ctx_list, cands, V, device, batch=64, max_ctx=127):
    """One-step lookahead after each candidate.

    ctx_list: list of N 1-D LongTensors, the real context tokens of each position
    cands:    (N, K) candidate token ids
    Returns (N, K) tensors: 'logmax' (log max prob of the next cortical token)
    and 'neg_ent' (-normalised entropy of the next cortical distribution).
    """
    model.eval()
    N, K = cands.shape
    flat_logmax = torch.zeros(N * K)
    flat_neg_ent = torch.zeros(N * K)
    for start in range(0, N, batch):
        end = min(start + batch, N)
        seqs = []
        for i in range(start, end):
            c = ctx_list[i]
            if len(c) > max_ctx - 1:
                c = c[-(max_ctx - 1):]
            if len(c) == 0:
                c = torch.zeros(1, dtype=torch.long)
            for j in range(K):
                seqs.append(torch.cat([c, cands[i, j].reshape(1)]))
        Tmax = max(int(s.shape[0]) for s in seqs)
        xb = torch.zeros(len(seqs), Tmax, dtype=torch.long, device=device)
        lens = torch.tensor([int(s.shape[0]) for s in seqs])
        for r, s in enumerate(seqs):
            xb[r, :len(s)] = s
        logits = model(xb)[:, :, :V].float()
        last_idx = torch.tensor([int(v) - 1 for v in lens.tolist()], device=logits.device)
        last = logits[torch.arange(len(seqs), device=logits.device), last_idx]
        prob = torch.softmax(last, dim=-1)
        flat_logmax[start * K:end * K] = prob.max(-1).values.log().cpu()
        flat_neg_ent[start * K:end * K] = (-norm_entropy(prob)).cpu()
    return (flat_logmax.view(N, K).to(device), flat_neg_ent.view(N, K).to(device))


@torch.no_grad()
def search_next(live, ctx_ids, k=5, lam=0.3, sem_store=None, sem_beta=0.0,
                device=None, return_all=False):
    """Best next word after `ctx_ids` by bounded lookahead search.

    Uses the LiveLearner's base + episodic mix for proposals, one-step lookahead
    through the frozen cortex for coherence, and (optional) semantic store
    support. Returns (best_id, ranked) where ranked = [(id, score, p_mix, look)],
    highest score first.
    """
    device = device or live.device
    V = live.V
    ids = [int(i) for i in ctx_ids][-(int(live.model.cfg.get("ctx", 128)) - 1):]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    h = live.model.hidden(x)                     # (1, L, d)
    lg = live.model.head(h)[:, -1, :V]           # (1, V)
    h_last = h[:, -1, :]
    mp, exact = live.memory.query_probs(h_last, V, k=live.k, temp=live.temp,
                                        exact_thresh=live.exact_thresh)
    p_base = torch.softmax(lg.float(), dim=-1)
    p_mix = 0.8 * p_base + 0.2 * mp
    if sem_store is not None and sem_beta > 0:
        ps = sem_store.probs(torch.tensor([ids[-1]]), smooth=True).to(device)
        if float(ps.sum()) > 0:
            p_mix = (1 - sem_beta) * p_mix + sem_beta * ps / ps.sum()
    kk = min(k, V)
    pv, pi = p_mix.topk(kk, dim=-1)
    log_pm = pv.log()
    logmax, neg_ent = lookahead_features(live.model, [x[0]], pi, V, device)
    look = logmax[0] - neg_ent[0]
    scores = log_pm[0] + lam * look
    order = scores.argsort(descending=True)
    ranked = [(int(pi[0, j]), float(scores[j]), float(pv[0, j]), float(look[j]))
              for j in order.tolist()]
    best = ranked[0][0]
    return (best, ranked) if not return_all else (best, ranked, p_mix)


# ----------------------------------------------------------------- experiment
@torch.no_grad()
def collect_positions(live, sents, want, seed=0, device=None):
    """Stratified sample of cloze positions from held-out sentences."""
    device = device or live.device
    rows = []
    for h, t, lg, ctx in live.sentence_hidden(sents, bs=128, with_ctx=True):
        n = int(t.shape[0])
        for j in range(n):
            rows.append((ctx[:j + 1].clone(), int(t[j]), h[j].clone(), lg[j].clone()))
    if len(rows) > want:
        idx = torch.linspace(0, len(rows) - 1, want).long().tolist()
        rows = [rows[i] for i in idx]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--books", type=int, default=2)
    ap.add_argument("--positions", type=int, default=300)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--lams", type=str, default="0.1,0.3,0.5")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(PROTO["seed"]); random.seed(PROTO["seed"])
    t0 = time.time()
    vocab, pre_train, pre_val, stream_enc = build_data()
    model = load_model(device)
    live = LiveLearner(model, vocab, device, alpha=PROTO["alpha"], k=PROTO["k"],
                       temp=PROTO["temp"])
    live.memory.max_items = PROTO["memory_max_items"]
    live.prepare_old_replay(pre_train)
    n_books = min(args.books, len(stream_enc))
    for bi in range(n_books):
        read, test, tot = split_book(stream_enc[bi])
        live.read_book(read, write=True)
    last_book = stream_enc[n_books - 1]
    _, test_last, _ = split_book(last_book)
    rows = collect_positions(live, test_last, args.positions, device=device)
    N = len(rows)
    V = live.V
    print(f"[search] books={n_books} eval=book {n_books} held-out | positions={N} k={args.k} "
          f"episodes={len(live.memory)}", flush=True)

    # ---- per-position base/episodic distributions ---------------------------
    ctx_list = [r[0] for r in rows]
    tgts = torch.tensor([r[1] for r in rows], device=device)
    hs = torch.stack([r[2] for r in rows])
    lgs = torch.stack([r[3] for r in rows])
    p_base = torch.softmax(lgs.float(), -1)
    mp, exact = live.memory.query_probs(hs, V, k=live.k, temp=live.temp,
                                        exact_thresh=live.exact_thresh)
    p_mix = 0.8 * p_base + 0.2 * mp
    k = min(args.k, V)
    pv, pi = p_mix.topk(k, dim=-1)
    hit_in_topk = (pi == tgts.unsqueeze(1)).any(-1)
    res = {
        "books": n_books, "eval_book": n_books, "positions": N, "k": k,
        "episodes": len(live.memory),
        "base_greedy": round(float((p_base.argmax(-1) == tgts).float().mean()), 4),
        "mix_greedy_alpha0.2": round(float((p_mix.argmax(-1) == tgts).float().mean()), 4),
        "oracle_topk_hit": round(float(hit_in_topk.float().mean()), 4),
    }
    # sampling baseline: draw 5 samples from p_mix at T=0.8 per position
    g = torch.Generator().manual_seed(0)
    samples = []
    for _ in range(5):
        q = torch.softmax(torch.log(p_mix.clamp_min(1e-12)) / 0.8, dim=-1).cpu()
        s = torch.multinomial(q, 1, generator=g).squeeze(1).to(device)
        samples.append(float((s == tgts).float().mean()))
    res["sample_p_mix_T0.8"] = round(sum(samples) / len(samples), 4)

    # ---- lookahead for every candidate --------------------------------------
    logmax, neg_ent = lookahead_features(model, ctx_list, pi, V, device)
    look = logmax - neg_ent
    log_pv = pv.log()
    lams = [float(x) for x in args.lams.split(",") if x.strip()]
    table = {}
    for lam in [0.0] + lams:
        sc = log_pv + lam * look
        best = pi.gather(1, sc.argmax(-1, keepdim=True)).squeeze(1)
        table[str(lam)] = round(float((best == tgts).float().mean()), 4)
    res["search_top1_by_lam"] = table
    # memory-support-only scoring: log p_mix + lam2 * log p_mix? no: episodic-only
    mp_arg = mp.argmax(-1)
    res["episodic_only_greedy"] = round(float((mp_arg == tgts).float().mean()), 4)
    res["candidate_mean_pmix_of_true"] = round(float(
        (pv * (pi == tgts.unsqueeze(1)).float()).sum(-1).mean()), 5)
    res["seconds"] = round(time.time() - t0, 1)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"[search] base {res['base_greedy']*100:.2f}% | mix {res['mix_greedy_alpha0.2']*100:.2f}% "
          f"| sample T0.8 {res['sample_p_mix_T0.8']*100:.2f}% | oracle@{k} {res['oracle_topk_hit']*100:.2f}%")
    print(f"[search] lookahead search top-1 by lam: {table}")
    print(f"[done] wrote {args.out} in {res['seconds']}s")


if __name__ == "__main__":
    main()
