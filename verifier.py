"""verifier.py — scoring, verification and propose->verify->select loop for thinking.

  * continuation_logprob(cortex, prompt, continuation, brain=None, alpha=...)
      length-normalised (or total) log-prob of a continuation given a prompt,
      optionally mixing the SDR episodic-memory prediction at each target token.
  * candidate_scores(cortex, prompt, candidates, ...) -> list of dicts + best index
  * Verifier.check(task, answer)        exact / numeric / ordering checks
  * consistency_vote(answers)           majority answer (self-consistency)
  * propose_verify(brain, prompt, ...)  sample K continuations, score them, verify,
      majority-vote; returns greedy / sampled / oracle pass@K / best-by-score / majority
"""
import math
import re
from collections import Counter

import torch

STOP = set("the a an and or but if of to in on at for with from by as is are was were be been being "
           "this that these those it its he she they them his her their him her we you i not no "
           "had has have do does did will would could should can may might must than then so".split())


def normalize_answer(s):
    s = str(s).strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"^[^a-z0-9+-]+|[^a-z0-9]+$", "", s)
    return s


def extract_first_word(s):
    m = re.search(r"[A-Za-z][A-Za-z'-]*", str(s))
    return m.group(0) if m else ""


def extract_last_number(s):
    nums = re.findall(r"-?\d+(?:\.\d+)?", str(s).replace(",", ""))
    return nums[-1] if nums else ""


def numeric_match(pred, gold, tol=1e-6):
    p = extract_last_number(pred)
    g = extract_last_number(gold)
    if p == "" or g == "":
        return False
    try:
        return abs(float(p) - float(g)) <= tol
    except Exception:
        return False


class Verifier:
    @staticmethod
    def check(task, answer):
        """Check an answer against a task's verifier (gold index or text)."""
        kind = task.get("kind", "")
        if kind in ("cloze_mc", "sort_numbers", "arith_mcq", "order_perm"):
            if isinstance(answer, int):
                return answer == int(task["answer"])
            if isinstance(answer, str) and answer.isdigit() and "candidates" in task:
                # an index string is only treated as an index if it matches a candidate index
                try:
                    return int(answer) == int(task["answer"])
                except Exception:
                    pass
            if "candidates" in task:
                return normalize_answer(answer) == normalize_answer(task["candidates"][int(task["answer"])])
            return False
        if kind == "arith_open":
            return numeric_match(answer, task.get("answer_text", ""))
        if kind == "cloze_open":
            return normalize_answer(extract_first_word(answer)) == \
                normalize_answer(extract_first_word(task.get("answer_text", "")))
        if "answer_text" in task:
            return normalize_answer(answer) == normalize_answer(task["answer_text"])
        return False


@torch.inference_mode()
def continuation_logprob(cortex, prompt, continuation, brain=None, alpha=0.2,
                         normalize=True, max_ctx=None):
    """Log-prob of `continuation` tokens after `prompt` (base or memory-mixed)."""
    pid = cortex.encode(prompt)
    cid = cortex.encode(continuation)
    if not cid:
        return {"score": -1e9, "total_logprob": -1e9, "n_tokens": 0,
                "avg_logprob": -1e9, "gate": 0.0, "alpha_eff": 0.0}
    max_ctx = int(max_ctx or cortex.max_ctx)
    if len(cid) >= max_ctx:
        cid = cid[:max_ctx - 1]
    if len(pid) + len(cid) > max_ctx:
        pid = pid[-(max_ctx - len(cid)):]
    if not pid:
        pid = [0]
    seq = pid + cid
    m = len(cid)
    ctx_ids = seq[:-1]
    h, logits = cortex.hidden_logits(ctx_ids)            # h [T,d], logits [T,V]
    last_logits = logits[-m:].float()
    last_h = h[-m:]
    tgt = torch.tensor(cid, dtype=torch.long, device=last_logits.device)
    p_base = torch.softmax(last_logits, dim=-1)
    gate_val = 0.0
    alpha_eff = 0.0
    if brain is not None and alpha and alpha > 0 and len(brain.memory) > 0:
        # gate over all prompt hidden states (matches OwnBrain.memory_gate_value calibration)
        h_ctx = h[:min(len(pid), h.shape[0])] if h.shape[0] > 0 else h[:1]
        gate_val = brain.memory_gate_value(h_ctx) if hasattr(brain, "memory_gate_value") else 1.0
        thr = getattr(brain, "gate_threshold", None)
        if thr is None or gate_val >= thr:
            alpha_eff = float(alpha)
    if alpha_eff > 0:
        mp, _ = brain.memory.query_probs(last_h, cortex.V, k=brain.k, temp=brain.temp,
                                         exact_thresh=2.0)
        p = (1.0 - alpha_eff) * p_base + alpha_eff * mp
    else:
        p = p_base
    lp = torch.log(p.clamp_min(1e-12)).gather(1, tgt[:, None]).squeeze(1)
    total = float(lp.sum())
    avg = total / m
    return {"score": avg if normalize else total, "total_logprob": total,
            "avg_logprob": avg, "n_tokens": m, "gate": round(float(gate_val), 4),
            "alpha_eff": float(alpha_eff)}


@torch.inference_mode()
def candidate_scores(cortex, prompt, candidates, brain=None, alpha=0.2, normalize=True):
    rows = []
    for i, cand in enumerate(candidates):
        st = continuation_logprob(cortex, prompt, cand, brain=brain, alpha=alpha,
                                  normalize=normalize)
        rows.append({"index": i, "candidate": cand, **st})
    best = max(range(len(rows)), key=lambda j: rows[j]["score"]) if rows else None
    return rows, best


def consistency_vote(answers):
    norm = [normalize_answer(a) for a in answers]
    norm = [a for a in norm if a != ""]
    if not norm:
        return ""
    counts = Counter(norm)
    return counts.most_common(1)[0][0]


@torch.inference_mode()
def propose_verify(brain, prompt, n_samples=8, max_new_tokens=4, temperature=0.8,
                   top_k=40, parse_fn=None, verify_fn=None, margin=0.0):
    """Propose K continuations, score them, verify and select an answer.

    Returns a dict with:
      greedy, samples, scores, best_by_score, majority, selected,
      greedy_ok, pass_at_k (oracle over sampled), majority_ok, best_score_ok,
      (verify_fn optional; *_ok fields only when provided)
    """
    parse_fn = parse_fn or (lambda s: s)
    greedy = brain.generate_text(prompt, tokens=max_new_tokens, temperature=0, top_k=1,
                                 use_memory=(brain.episodes > 0), alpha=brain.alpha,
                                 repetition_penalty=1.0)
    samples, scores = [], []
    for _ in range(int(n_samples)):
        s = brain.generate_text(prompt, tokens=max_new_tokens, temperature=temperature,
                                top_k=top_k, use_memory=(brain.episodes > 0), alpha=brain.alpha,
                                repetition_penalty=1.0)
        samples.append(s)
        st = continuation_logprob(brain.cortex, prompt, s, brain=brain, alpha=brain.alpha,
                                  normalize=True)
        scores.append(st["score"])
    if samples:
        bi = max(range(len(samples)), key=lambda i: scores[i] + margin)
        best_by_score = samples[bi]
        best_score = scores[bi]
    else:
        best_by_score, best_score = "", -1e9
    parsed = [parse_fn(s) for s in samples]
    maj = consistency_vote(parsed)
    out = {
        "greedy": greedy, "greedy_parsed": parse_fn(greedy),
        "samples": samples, "scores": [round(x, 4) for x in scores],
        "best_by_score": best_by_score, "best_by_score_parsed": parse_fn(best_by_score),
        "best_score": round(best_score, 4),
        "majority": maj,
        "selected": maj if maj else parse_fn(best_by_score),
    }
    if verify_fn is not None:
        g_ok = bool(verify_fn(greedy))
        sampled_ok = [bool(verify_fn(s)) for s in samples]
        out.update({
            "greedy_ok": g_ok,
            "pass_at_k": bool(any(sampled_ok)),
            "sample_acc": float(sum(sampled_ok) / max(len(sampled_ok), 1)),
            "majority_ok": bool(verify_fn(maj)) if maj else False,
            "best_score_ok": bool(verify_fn(best_by_score)),
        })
    return out
