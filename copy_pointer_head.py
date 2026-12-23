"""copy_pointer_head.py — small learned copy/pointer readout head.

A feature-based neural reranker over (query, evidence note, candidate answer).
It is deliberately tiny (a few hundred parameters) and trained with a listwise
cross-entropy loss over 4-way candidate choices.  Features are parameter-free,
inspectable, and mostly evidence-alignment/copy signals:

- is the candidate phrase present in the note?
- does a suffix of the query match an evidence sentence (exact and stemmed)?
- does the candidate immediately follow that matched suffix?
- does the candidate's sentence cover query content words / the query subject?

This replaces the hand-written exact-copy rule with a learned scorer that can
use stem-overlap and multi-word phrase cues.  It does not read model weights or
run the cortex; it is a readout head over the retrieved working-memory note.
"""
from __future__ import annotations

import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURE_NAMES = [
    "cand_in_note",                   # candidate phrase occurs anywhere in note
    "cand_phrase_words_frac",         # len(candidate words) / len(query words)
    "best_exact_suffix_frac",         # best exact query-suffix match / len(query)
    "best_stem_suffix_frac",          # best stemmed query-suffix match / len(query)
    "cand_sent_exact_suffix_frac",    # best exact suffix in a candidate sentence
    "cand_sent_stem_suffix_frac",     # best stemmed suffix in a candidate sentence
    "cand_after_exact_match",         # candidate immediately after exact match
    "cand_after_stem_match",          # candidate immediately after stem match
    "cand_sent_query_content_overlap",# fraction of query content stems in cand sentence
    "cand_sent_subject_match",        # cand sentence contains first query content stem
    "cand_pos_rel",                   # candidate position in sentence (lower=better)
    "cand_gap_after_qstem",           # 1/(1+distance after stem match)
    "cand_in_best_aligned_sentence",  # candidate is in globally best aligned sentence
    "cand_occurrence_frac",           # occurrences in note / number of sentences
    "cand_sent_len_rel",              # candidate sentence length / 20, capped at 1
]
FEATURE_DIM = len(FEATURE_NAMES)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
_STOP = frozenset("""
a an the and or but if then than that this these those of to in on at by for
with from as is are was were be been being it its he she they them his her
their we you i not no so do does did have has had will would can could may
might into over under about after before between while when where what which
who whom whose there here also very just more most some any each all both
""".split())


def _norm_token(w):
    w = str(w).lower()
    if w.endswith("'s"):
        w = w[:-2]
    return w


def _stem(w):
    w = _norm_token(w)
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            base = w[:-len(suf)]
            if suf == "ing" and len(base) >= 3 and base[-1] == base[-1]:
                return base
            return base
    return w


def _words(text):
    return [_norm_token(m.group(0)) for m in _TOKEN_RE.finditer(str(text or ""))]


def _stems(words):
    return [_stem(w) for w in words]


def _content_words(text):
    return [w for w in _words(text) if w not in _STOP]


def _content_stems(text):
    return list(dict.fromkeys(_stem(w) for w in _content_words(text)))


def _split_sentences(text):
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if not s:
        return []
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+", s) if p.strip()]


def _longest_suffix_match(q_tokens, s_tokens, stems=False):
    """Return (length, start, end) of longest trailing query sequence in sentence."""
    if not q_tokens or not s_tokens:
        return 0, None, None
    q = _stems(q_tokens) if stems else q_tokens
    t = _stems(s_tokens) if stems else s_tokens
    max_l = min(len(q), len(t))
    for L in range(max_l, 0, -1):
        suf = q[-L:]
        for start in range(0, len(t) - L + 1):
            if t[start:start + L] == suf:
                return L, start, start + L
    return 0, None, None


def _suffix_match_ending_at(q_tokens, s_tokens, end_idx, stems=False):
    """Longest trailing query token sequence ending exactly at ``end_idx``."""
    if not q_tokens or not s_tokens or end_idx is None:
        return 0
    q = _stems(q_tokens) if stems else q_tokens
    t = _stems(s_tokens) if stems else s_tokens
    end_idx = int(end_idx)
    max_l = min(len(q), end_idx, len(t))
    for L in range(max_l, 0, -1):
        if t[end_idx - L:end_idx] == q[-L:]:
            return L
    return 0


def _find_phrase_spans(tokens, cand_tokens, stems=False):
    if not cand_tokens or not tokens:
        return []
    t = _stems(tokens) if stems else tokens
    c = _stems(cand_tokens) if stems else cand_tokens
    L = len(c)
    return [i for i in range(0, len(t) - L + 1) if t[i:i + L] == c]


def extract_pointer_features(query, note, candidate):
    """Return a fixed-length feature vector (list[float]) for one candidate."""
    q_words = _words(query)
    q_content_stems = _content_stems(query)
    q_first_content = (_stem(_content_words(query)[0])
                       if _content_words(query) else None)
    cand_words = _words(candidate)
    cand_stems = _stems(cand_words)
    q_stems = _stems(q_words)
    sents = _split_sentences(note)
    s_structs = []
    for idx, s in enumerate(sents):
        sw = _words(s)
        s_structs.append({"text": s, "words": sw, "stems": _stems(sw), "idx": idx})

    # Global best aligned sentence.
    best_align = (-1, -1, -1.0, -1, None, None)
    # tuple: (exact_L, stem_L, overlap, -idx, exact_end, stem_end)
    for st in s_structs:
        ex_L, ex_s, ex_e = _longest_suffix_match(q_words, st["words"], stems=False)
        st_L, st_s, st_e = _longest_suffix_match(q_words, st["words"], stems=True)
        overlap = (sum(1 for x in q_content_stems if x in st["stems"])
                   / max(1, len(q_content_stems)))
        score = (ex_L, st_L, overlap, -st["idx"])
        if score > best_align[:4]:
            best_align = (ex_L, st_L, overlap, -st["idx"], ex_e, st_e)

    best_exact_L = max(0, best_align[0])
    best_stem_L = max(0, best_align[1])
    best_idx = -best_align[3] if best_align[3] is not None else None
    best_sent = s_structs[best_idx] if best_idx is not None and 0 <= best_idx < len(s_structs) else None

    # Candidate occurrence features.
    cand_in_note = False
    occ_total = 0
    sent_exact_L = sent_stem_L = 0
    after_exact = after_stem = 0.0
    sent_overlap = 0.0
    subject_match = 0.0
    pos_rel = 1.0
    gap_after = 0.0
    sent_len_rel = 0.0
    in_best_aligned = 0.0
    for st in s_structs:
        spans = _find_phrase_spans(st["stems"], cand_stems, stems=False)
        if not spans:
            continue
        cand_in_note = True
        occ_total += len(spans)
        overlap = (sum(1 for x in q_content_stems if x in st["stems"])
                   / max(1, len(q_content_stems)))
        subj = 1.0 if (q_first_content is not None and q_first_content in st["stems"]) else 0.0
        sent_overlap = max(sent_overlap, overlap)
        subject_match = max(subject_match, subj)
        sent_len_rel = max(sent_len_rel, min(len(st["words"]) / 20.0, 1.0))
        for sp in spans:
            pos_rel = min(pos_rel, sp / max(1, len(st["words"])))
            ex_at = _suffix_match_ending_at(q_words, st["words"], sp, stems=False)
            st_at = _suffix_match_ending_at(q_words, st["words"], sp, stems=True)
            sent_exact_L = max(sent_exact_L, ex_at)
            sent_stem_L = max(sent_stem_L, st_at)
            if ex_at > 0:
                after_exact = 1.0
            if st_at > 0:
                after_stem = 1.0
            # Gap is zero when aligned immediately before the candidate; keep a
            # smooth fallback using the nearest earlier stem-match end.
            if st_at > 0:
                gap_after = 1.0
            else:
                _, _, st_e = _longest_suffix_match(q_words, st["words"], stems=True)
                if st_e is not None and sp >= st_e:
                    gap_after = max(gap_after, 1.0 / (1.0 + (sp - st_e)))
        if best_idx is not None and st["idx"] == best_idx:
            in_best_aligned = 1.0

    q_len = max(1, len(q_words))
    feats = [
        float(cand_in_note),
        float(len(cand_words) / q_len),
        float(best_exact_L / q_len),
        float(best_stem_L / q_len),
        float(sent_exact_L / q_len),
        float(sent_stem_L / q_len),
        float(after_exact),
        float(after_stem),
        float(sent_overlap),
        float(subject_match),
        float(pos_rel),
        float(gap_after),
        float(in_best_aligned),
        float(occ_total / max(1, len(sents))),
        float(sent_len_rel),
    ]
    return [float(x) for x in feats]


def extract_task_features(task):
    return [extract_pointer_features(task["query"], task["note"], c)
            for c in task["candidates"]]


def exact_copy_candidate_index(query, note, candidates, min_match_tokens=2):
    """Hand-written contact copy rule (baseline): pick candidate following the
    longest exact >=min_match query suffix in the note.

    Returns ``(index_or_None, info)``.
    """
    q_words = _words(query)
    best = None
    for ci, cand in enumerate(candidates or []):
        c_words = _words(cand)
        for s in _split_sentences(note):
            sw = _words(s)
            L, start, end = _longest_suffix_match(q_words, sw, stems=False)
            if L < int(min_match_tokens) or end is None:
                continue
            if end + len(c_words) <= len(sw) and sw[end:end + len(c_words)] == c_words:
                score = (L, -ci)
                if best is None or score > best[0]:
                    best = (score, ci, {"matched_tokens": L, "sentence": s})
    if best is None:
        return None, {"matched_tokens": 0, "sentence": None}
    return int(best[1]), best[2]


class PointerHead(nn.Module):
    def __init__(self, in_dim=FEATURE_DIM, hidden=24):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden = int(hidden)
        self.fc1 = nn.Linear(self.in_dim, self.hidden)
        self.fc2 = nn.Linear(self.hidden, 1)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x))).squeeze(-1)


def _normalize_feats(feats, mean, std):
    x = torch.as_tensor(feats, dtype=torch.float32)
    return (x - mean) / std.clamp_min(1e-6)


def prepare_train_groups(tasks, name="task"):
    mean = torch.zeros(FEATURE_DIM)
    std = torch.ones(FEATURE_DIM)
    feats_all = []
    for t in tasks:
        f = t.get("features")
        if f is None:
            f = extract_task_features(t)
        feats_all.extend(f)
    X = torch.tensor(feats_all, dtype=torch.float32)
    if X.numel() == 0:
        raise ValueError(f"no feature rows in {name}")
    mean = X.mean(dim=0)
    std = X.std(dim=0, unbiased=False)
    std[std < 1e-6] = 1.0
    groups, answers = [], []
    for t in tasks:
        f = t.get("features")
        if f is None:
            f = extract_task_features(t)
        groups.append(_normalize_feats(f, mean, std))
        answers.append(int(t["answer"]))
    return groups, answers, mean, std


@torch.no_grad()
def _eval_groups(head, groups, answers):
    head.eval()
    correct = 0
    loss = 0.0
    for g, a in zip(groups, answers):
        logits = head(g)
        pred = int(logits.argmax())
        correct += int(pred == int(a))
        loss += float(F.cross_entropy(logits.unsqueeze(0),
                                      torch.tensor([int(a)], dtype=torch.long)))
    n = max(len(groups), 1)
    return {"n": len(groups), "top1": round(correct / n, 4),
            "nll": round(loss / n, 4)}


def train_pointer_head(train_tasks, val_tasks=None, hidden=24, epochs=300,
                       lr=0.02, weight_decay=0.01, seed=7, verbose=False,
                       sample_weights=None):
    torch.manual_seed(int(seed))
    tr_g, tr_a, mean, std = prepare_train_groups(train_tasks, "train")
    if sample_weights is None:
        weights = [1.0] * len(tr_g)
    else:
        weights = [max(1e-4, float(w)) for w in sample_weights]
        if len(weights) != len(tr_g):
            raise ValueError("sample_weights length must match train_tasks")
    wsum = max(sum(weights), 1e-6)
    if val_tasks:
        va_g, va_a, _, _ = prepare_train_groups(val_tasks, "val")
        # Re-normalize val with train stats.
        va_g = [_normalize_feats(t.get("features") or extract_task_features(t), mean, std)
                for t in val_tasks]
    else:
        va_g, va_a = tr_g, tr_a
    head = PointerHead(FEATURE_DIM, hidden=hidden)
    opt = torch.optim.AdamW(head.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    best = None  # (val_top1, -val_nll, epoch, state)
    history = []
    # Vectorized full-batch path when candidate counts match (common case: 4).
    same_k = len({tuple(g.shape) for g in tr_g}) == 1
    if same_k:
        G = torch.stack(tr_g, dim=0)
        A = torch.tensor([int(a) for a in tr_a], dtype=torch.long)
        W = torch.tensor(weights, dtype=torch.float32)
        W = W / W.sum()
    for epoch in range(1, int(epochs) + 1):
        head.train()
        opt.zero_grad(set_to_none=True)
        if same_k:
            logits = head(G)  # [N, K]
            ce = F.cross_entropy(logits, A, reduction="none")
            loss = (ce * W).sum()
        else:
            loss = 0.0
            for g, a, w in zip(tr_g, tr_a, weights):
                lg = head(g)
                ce = F.cross_entropy(lg.unsqueeze(0),
                                     torch.tensor([int(a)], dtype=torch.long))
                loss = loss + (float(w) / wsum) * ce
        loss.backward()
        opt.step()
        if epoch % 10 == 0 or epoch == 1 or epoch == int(epochs):
            tr_ev = _eval_groups(head, tr_g, tr_a)
            va_ev = _eval_groups(head, va_g, va_a)
            rec = {"epoch": epoch, "train_loss": round(float(loss.detach()), 4),
                   "train_top1": tr_ev["top1"], "val_top1": va_ev["top1"],
                   "val_nll": va_ev["nll"]}
            history.append(rec)
            key = (va_ev["top1"], -va_ev["nll"])
            if best is None or key > (best[0], -best[1]):
                best = (va_ev["top1"], va_ev["nll"], epoch,
                        {k: v.detach().clone() for k, v in head.state_dict().items()})
            if verbose and epoch % 50 == 0:
                print("[pointer]", rec, flush=True)
    if best is not None:
        head.load_state_dict(best[3])
    head.eval()
    train_eval = _eval_groups(head, tr_g, tr_a)
    val_eval = _eval_groups(head, va_g, va_a)
    return head, mean, std, {
        "hidden": int(hidden), "params": int(sum(p.numel() for p in head.parameters())),
        "epochs": int(epochs), "best_epoch": None if best is None else best[2],
        "train": train_eval, "val": val_eval,
        "train_n": len(tr_g), "val_n": len(va_g),
        "history": history,
    }


@torch.no_grad()
def pointer_scores(head, mean, std, features):
    head.eval()
    x = _normalize_feats(features, mean, std)
    return [float(v) for v in head(x).tolist()]


def predict_with_head(head, mean, std, query, note, candidates):
    feats = [extract_pointer_features(query, note, c) for c in candidates]
    scores = pointer_scores(head, mean, std, feats)
    idx = int(max(range(len(scores)), key=lambda i: scores[i]))
    return idx, scores, feats


def _zscore(vals):
    n = len(vals)
    if n <= 1:
        return [0.0] * n
    m = sum(vals) / n
    var = sum((v - m) ** 2 for v in vals) / n
    std = max(var ** 0.5, 1e-6)
    return [(v - m) / std for v in vals]


def combine_candidate_scores(pointer_scores, lm_scores=None, alpha=0.5):
    """Combine learned pointer scores with optional LM scores (standardized).

    ``alpha=1`` is pointer-only; ``alpha=0`` is LM-only.  Returns hybrid scores.
    """
    if lm_scores is None:
        return [float(x) for x in pointer_scores]
    p = _zscore([float(x) for x in pointer_scores])
    l = _zscore([float(x) for x in lm_scores])
    a = float(alpha)
    return [a * pi + (1.0 - a) * li for pi, li in zip(p, l)]


def readout_choice(head, mean, std, query, note, candidates, lm_scores=None,
                   alpha=0.5):
    """Score candidates with the learned head (+ optional LM scores)."""
    idx, pscores, feats = predict_with_head(head, mean, std, query, note, candidates)
    scores = combine_candidate_scores(pscores, lm_scores=lm_scores, alpha=alpha)
    chosen = int(max(range(len(scores)), key=lambda i: scores[i]))
    return chosen, {"pointer_scores": [float(x) for x in pscores],
                    "lm_scores": None if lm_scores is None else [float(x) for x in lm_scores],
                    "scores": [float(x) for x in scores],
                    "alpha": float(alpha), "features": feats}


def save_pointer_head(path, head, mean, std, meta=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "working_memory_pointer_head_v1",
        "feature_names": list(FEATURE_NAMES),
        "in_dim": int(head.in_dim), "hidden": int(head.hidden),
        "state_dict": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
        "mean": [float(x) for x in mean.tolist()],
        "std": [float(x) for x in std.tolist()],
        "meta": dict(meta or {}),
    }
    torch.save(payload, str(path))
    return str(path)


def load_pointer_head(path, device="cpu"):
    payload = torch.load(str(path), map_location=device, weights_only=False)
    if payload.get("kind") != "working_memory_pointer_head_v1":
        raise ValueError(f"unexpected pointer head artifact kind: {payload.get('kind')}")
    names = list(payload.get("feature_names") or FEATURE_NAMES)
    if names != list(FEATURE_NAMES):
        raise ValueError("pointer head feature names do not match this code version")
    head = PointerHead(len(names), hidden=int(payload.get("hidden", 24)))
    head.load_state_dict(payload["state_dict"])
    head.to(device)
    head.eval()
    mean = torch.tensor(payload["mean"], dtype=torch.float32, device=device)
    std = torch.tensor(payload["std"], dtype=torch.float32, device=device)
    return head, mean, std, dict(payload.get("meta") or {})
