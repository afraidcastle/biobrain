"""span_pointer.py — tiny token-level start/end pointer over evidence tokens.

No candidate list: tokenizes the note, extracts per-token alignment features
(query suffix ending immediately before the token, stem matches, negation,
capitalization/number cues, sentence position, punctuation boundary), and a
small MLP predicts start and end token distributions.  Decoding picks the
highest-scoring valid span (start <= end, <= max_span tokens).

Feature-based and trained listwise/CE on synthetic open-ended tasks; no cortex
weights involved.
"""
from __future__ import annotations

import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from copy_pointer_head import (
    _STOP,
    _content_stems,
    _longest_suffix_match,
    _split_sentences,
    _stem,
    _suffix_match_ending_at,
    _words,
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
_NEG_WORDS = frozenset({"not", "never", "no", "isn't", "wasn't", "cannot", "can't", "doesn't", "didn't"})
_PUNCT = set(".,;:!?\"'()[]{}—–-")

SPAN_FEATURE_NAMES = [
    "in_best_sentence",
    "exact_before_frac",
    "stem_before_frac",
    "after_exact_match",
    "after_stem_match",
    "q_stem_match",
    "q_first_stem_match",
    "is_number",
    "is_capitalized",
    "is_stopword",
    "pos_rel",
    "sentence_overlap",
    "sentence_subject_match",
    "in_negated_sentence",
    "near_sentence_end",
    "sentence_len_rel",
    "gap_after_stem_match",
    "followed_by_boundary",
]
SPAN_FEATURE_DIM = len(SPAN_FEATURE_NAMES)


def tokenize_note(note):
    """Return sentence/token structures preserving raw token text and spans."""
    sents = _split_sentences(note)
    out = []
    for s_idx, sent in enumerate(sents):
        toks = []
        for m in _TOKEN_RE.finditer(sent):
            raw = m.group(0)
            word = raw.lower()
            if word.endswith("'s"):
                word = word[:-2]
            toks.append({
                "raw": raw, "word": word, "stem": _stem(word),
                "sentence": s_idx, "start": m.start(), "end": m.end(),
                "is_number": bool(re.fullmatch(r"\d+", raw)),
                "is_capitalized": bool(raw[:1].isupper()),
                "is_stop": word in _STOP,
            })
        if not toks:
            continue
        for j, tok in enumerate(toks):
            # punctuation / boundary after token until next token or sentence end
            if j + 1 < len(toks):
                gap = sent[tok["end"]:toks[j + 1]["start"]]
                tok["followed_by_boundary"] = any(ch in _PUNCT for ch in gap)
            else:
                tok["followed_by_boundary"] = True
        out.append({"text": sent, "tokens": toks,
                    "words": [t["word"] for t in toks],
                    "stems": [t["stem"] for t in toks],
                    "negated": any(t["word"] in _NEG_WORDS for t in toks)})
    return out


def extract_span_features(query, note):
    """Return (tokens, features) where features is [n_tokens][SPAN_FEATURE_DIM]."""
    q_words = _words(query)
    q_content_stems = _content_stems(query)
    q_first = (_stem(_words(query)[0]) if q_words else None)
    q_len = max(1, len(q_words))
    structs = tokenize_note(note)
    if not structs:
        return [], []
    # Global best aligned sentence.
    best = (-1, -1, -1.0, -1)
    for si, st in enumerate(structs):
        ex_L, _, _ = _longest_suffix_match(q_words, st["words"], stems=False)
        st_L, _, _ = _longest_suffix_match(q_words, st["words"], stems=True)
        overlap = (sum(1 for x in q_content_stems if x in st["stems"])
                   / max(1, len(q_content_stems)))
        score = (ex_L, st_L, overlap, -si)
        if score > best:
            best = score
    best_si = -best[3] if best[3] is not None else None

    tokens_out, feats_out = [], []
    for si, st in enumerate(structs):
        sw, sst = st["words"], st["stems"]
        n = max(1, len(sw))
        overlap = (sum(1 for x in q_content_stems if x in sst)
                   / max(1, len(q_content_stems)))
        subj = 1.0 if (q_first is not None and q_first in sst) else 0.0
        # Precompute nearest previous query-stem match end for every token pos.
        prev_match_end = [None] * (n + 1)
        last_end = None
        for pos in range(0, n + 1):
            if pos > 0 and _suffix_match_ending_at(q_words, sw, pos, stems=True) > 0:
                last_end = pos
            prev_match_end[pos] = last_end
        for j, tok in enumerate(st["tokens"]):
            ex_b = _suffix_match_ending_at(q_words, sw, j, stems=False)
            st_b = _suffix_match_ending_at(q_words, sw, j, stems=True)
            gap_feat = 0.0
            pe = prev_match_end[j]
            if pe is not None:
                gap_feat = 1.0 / (1.0 + max(0, j - pe))
            feats = [
                float(si == best_si),
                float(ex_b / q_len),
                float(st_b / q_len),
                float(ex_b > 0),
                float(st_b > 0),
                float(tok["stem"] in q_content_stems),
                float(q_first is not None and tok["stem"] == q_first),
                float(tok["is_number"]),
                float(tok["is_capitalized"]),
                float(tok["is_stop"]),
                float(j / n),
                float(overlap),
                float(subj),
                float(st["negated"]),
                float(j >= len(sw) - 2),
                float(min(len(sw) / 20.0, 1.0)),
                float(gap_feat),
                float(tok.get("followed_by_boundary", False)),
            ]
            tokens_out.append({"raw": tok["raw"], "word": tok["word"],
                               "stem": tok["stem"], "sentence": si,
                               "sentence_pos": j, "sentence_tokens": len(sw)})
            feats_out.append([float(x) for x in feats])
    return tokens_out, feats_out


def find_answer_span(tokens, answer, sentence_hint=None):
    """Return (start, end) inclusive token indices for answer phrase, or None."""
    ans = [_stem(w) for w in _words(answer)]
    if not ans or not tokens:
        return None
    # Group contiguous spans by sentence; require token adjacency in same sentence.
    hits = []
    for i in range(0, len(tokens) - len(ans) + 1):
        seg = tokens[i:i + len(ans)]
        if len({t["sentence"] for t in seg}) != 1:
            continue
        positions = [t["sentence_pos"] for t in seg]
        if positions != list(range(positions[0], positions[0] + len(ans))):
            continue
        if [t["stem"] for t in seg] != ans:
            continue
        if sentence_hint is not None and seg[0]["sentence"] != sentence_hint:
            continue
        hits.append((i, i + len(ans) - 1))
    return hits[0] if hits else None


class SpanPointer(nn.Module):
    def __init__(self, in_dim=SPAN_FEATURE_DIM, hidden=32):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden = int(hidden)
        self.fc1 = nn.Linear(self.in_dim, self.hidden)
        self.fc_start = nn.Linear(self.hidden, 1)
        self.fc_end = nn.Linear(self.hidden, 1)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        return self.fc_start(h).squeeze(-1), self.fc_end(h).squeeze(-1)


def prepare_span_groups(tasks):
    feats_all = []
    for t in tasks:
        if "tokens" not in t:
            t["tokens"], t["span_features"] = extract_span_features(t["query"], t["note"])
        else:
            t.setdefault("span_features", None)
            if t["span_features"] is None:
                t["tokens"], t["span_features"] = extract_span_features(t["query"], t["note"])
        if t.get("gold_span") is None:
            gs = find_answer_span(t["tokens"], t["answer"])
            t["gold_span"] = gs
        if t["gold_span"] is None:
            raise ValueError(f"gold span not found for task {t.get('id')}: {t.get('answer')}")
        feats_all.extend(t["span_features"])
    X = torch.tensor(feats_all, dtype=torch.float32)
    mean = X.mean(dim=0)
    std = X.std(dim=0, unbiased=False)
    std[std < 1e-6] = 1.0
    groups = []
    for t in tasks:
        Xt = (torch.tensor(t["span_features"], dtype=torch.float32) - mean) / std
        groups.append((Xt, int(t["gold_span"][0]), int(t["gold_span"][1])))
    return groups, mean, std


@torch.no_grad()
def _eval_spans(head, groups):
    head.eval()
    exact = 0
    loss_s = loss_e = 0.0
    for X, s, e in groups:
        ls, le = head(X)
        ps, pe = int(ls.argmax()), int(le.argmax())
        exact += int(ps == s and pe == e)
        loss_s += float(F.cross_entropy(ls.unsqueeze(0), torch.tensor([s])))
        loss_e += float(F.cross_entropy(le.unsqueeze(0), torch.tensor([e])))
    n = max(len(groups), 1)
    return {"n": len(groups), "exact_span": round(exact / n, 4),
            "loss_start": round(loss_s / n, 4), "loss_end": round(loss_e / n, 4)}


def train_span_pointer(train_tasks, val_tasks=None, hidden=32, epochs=250,
                       lr=0.02, weight_decay=0.01, seed=7, verbose=False):
    torch.manual_seed(int(seed))
    tr_g, mean, std = prepare_span_groups(train_tasks)
    if val_tasks:
        # Ensure val spans resolved; normalize with train stats.
        for t in val_tasks:
            if "tokens" not in t or t.get("span_features") is None:
                t["tokens"], t["span_features"] = extract_span_features(t["query"], t["note"])
            if t.get("gold_span") is None:
                t["gold_span"] = find_answer_span(t["tokens"], t["answer"])
        va_g = [((torch.tensor(t["span_features"], dtype=torch.float32) - mean) / std,
                 int(t["gold_span"][0]), int(t["gold_span"][1])) for t in val_tasks]
    else:
        va_g = tr_g
    head = SpanPointer(SPAN_FEATURE_DIM, hidden=hidden)
    opt = torch.optim.AdamW(head.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    best = None
    hist = []
    for epoch in range(1, int(epochs) + 1):
        head.train()
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for X, s, e in tr_g:
            ls, le = head(X)
            loss = loss + 0.5 * F.cross_entropy(ls.unsqueeze(0), torch.tensor([s]))
            loss = loss + 0.5 * F.cross_entropy(le.unsqueeze(0), torch.tensor([e]))
        loss = loss / max(len(tr_g), 1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        if epoch % 10 == 0 or epoch == 1 or epoch == int(epochs):
            tr_ev = _eval_spans(head, tr_g)
            va_ev = _eval_spans(head, va_g)
            rec = {"epoch": epoch, "train_loss": round(float(loss.detach()), 4),
                   "train_exact": tr_ev["exact_span"], "val_exact": va_ev["exact_span"]}
            hist.append(rec)
            key = (va_ev["exact_span"], -va_ev["loss_start"] - va_ev["loss_end"])
            if best is None or key > (best[0], best[1]):
                best = (va_ev["exact_span"],
                        -va_ev["loss_start"] - va_ev["loss_end"], epoch,
                        {k: v.detach().clone() for k, v in head.state_dict().items()})
            if verbose and epoch % 50 == 0:
                print("[span]", rec, flush=True)
    if best is not None:
        head.load_state_dict(best[3])
    head.eval()
    return head, mean, std, {
        "hidden": int(hidden), "params": int(sum(p.numel() for p in head.parameters())),
        "epochs": int(epochs), "best_epoch": None if best is None else best[2],
        "train": _eval_spans(head, tr_g), "val": _eval_spans(head, va_g),
        "train_n": len(tr_g), "val_n": len(va_g), "history": hist,
    }


@torch.no_grad()
def predict_span(head, mean, std, query, note, max_span=4):
    tokens, feats = extract_span_features(query, note)
    if not tokens:
        return None
    X = (torch.tensor(feats, dtype=torch.float32) - mean) / std
    ls, le = head(X)
    ls = ls.tolist()
    le = le.tolist()
    best = None
    n = len(tokens)
    for s in range(n):
        for e in range(s, min(n, s + int(max_span))):
            if tokens[s]["sentence"] != tokens[e]["sentence"]:
                break
            score = ls[s] + le[e]
            if best is None or score > best[0]:
                best = (score, s, e)
    if best is None:
        return None
    _, s, e = best
    return {"start": int(s), "end": int(e),
            "text": " ".join(t["raw"] for t in tokens[s:e + 1]),
            "tokens": [t["raw"] for t in tokens[s:e + 1]],
            "score": float(best[0]),
            "start_scores": [float(x) for x in ls],
            "end_scores": [float(x) for x in le]}


def rule_aligned_span(query, note, max_span=2):
    """Hand rule baseline: take up to max_span tokens after longest exact suffix."""
    q_words = _words(query)
    structs = tokenize_note(note)
    best = None
    for si, st in enumerate(structs):
        for sp in range(0, len(st["words"]) + 1):
            L = _suffix_match_ending_at(q_words, st["words"], sp, stems=False)
            if L >= 2 and sp < len(st["tokens"]):
                # Prefer longest match, then earliest sentence/pos.
                score = (L, -si, -sp)
                if best is None or score > best[0]:
                    end_pos = min(len(st["tokens"]) - 1, sp + max_span - 1)
                    best = (score, si, sp, end_pos)
    if best is None:
        return None
    _, si, s, e = best
    # Map local sentence token indices back to flattened token list.
    offset = sum(len(st["tokens"]) for st in structs[:si])
    text = " ".join(t["raw"] for t in structs[si]["tokens"][s:e + 1])
    return {"start": offset + s, "end": offset + e, "text": text}


def save_span_pointer(path, head, mean, std, meta=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "kind": "working_memory_span_pointer_v1",
        "feature_names": list(SPAN_FEATURE_NAMES),
        "in_dim": int(head.in_dim), "hidden": int(head.hidden),
        "state_dict": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
        "mean": [float(x) for x in mean.tolist()],
        "std": [float(x) for x in std.tolist()],
        "meta": dict(meta or {}),
    }, str(path))
    return str(path)


def load_span_pointer(path, device="cpu"):
    payload = torch.load(str(path), map_location=device, weights_only=False)
    if payload.get("kind") != "working_memory_span_pointer_v1":
        raise ValueError(f"unexpected span pointer kind: {payload.get('kind')}")
    names = list(payload.get("feature_names") or SPAN_FEATURE_NAMES)
    if names != list(SPAN_FEATURE_NAMES):
        raise ValueError("span pointer feature names do not match code")
    head = SpanPointer(len(names), hidden=int(payload.get("hidden", 32)))
    head.load_state_dict(payload["state_dict"])
    head.to(device)
    head.eval()
    mean = torch.tensor(payload["mean"], dtype=torch.float32, device=device)
    std = torch.tensor(payload["std"], dtype=torch.float32, device=device)
    return head, mean, std, dict(payload.get("meta") or {})
