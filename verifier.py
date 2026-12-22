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
def prompt_gate(cortex, prompt, brain=None, max_ctx=None):
    """Candidate-independent memory-gate value for a prompt.

    The gate is computed from the prompt's own hidden states (last <=64
    positions, matching OwnBrain.memory_gate_value calibration) so every
    candidate for the same prompt sees the same gate window.
    """
    if brain is None or not hasattr(brain, "memory_gate_value"):
        return 1.0
    max_ctx = int(max_ctx or cortex.max_ctx)
    pid = cortex.encode(prompt) if isinstance(prompt, str) else list(prompt or [])
    pids = (pid or [0])[-max_ctx:]
    h, _ = cortex.hidden_logits(pids)
    return float(brain.memory_gate_value(h))


@torch.inference_mode()
def continuation_logprob(cortex, prompt, continuation, brain=None, alpha=0.2,
                         normalize=True, max_ctx=None, gate_val=None,
                         prompt_ids=None, exact_thresh=None):
    """Log-prob of `continuation` tokens after `prompt` (base or memory-mixed).

    The gate is candidate-independent (prompt alone).  `prompt_ids` lets a
    caller pass one shared truncated prompt prefix for all candidates so
    unequal candidate lengths cannot change the scoring context.
    """
    pid = list(prompt_ids) if prompt_ids is not None else cortex.encode(prompt)
    cid = cortex.encode(continuation)
    if not cid:
        return {"score": -1e9, "total_logprob": -1e9, "n_tokens": 0,
                "avg_logprob": -1e9, "gate": 0.0, "alpha_eff": 0.0,
                "prompt_len": len(pid)}
    max_ctx = int(max_ctx or cortex.max_ctx)
    if len(cid) >= max_ctx:
        cid = cid[:max_ctx - 1]
    if prompt_ids is None and len(pid) + len(cid) > max_ctx:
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
    gate_val_computed = 0.0
    alpha_eff = 0.0
    if brain is not None and alpha and alpha > 0 and len(brain.memory) > 0:
        if gate_val is None:
            gate_val_computed = prompt_gate(cortex, prompt, brain=brain, max_ctx=max_ctx)
        else:
            gate_val_computed = float(gate_val)
        gate_ok = True
        if hasattr(brain, "gate_use"):
            gate_ok, _ = brain.gate_use(score=gate_val_computed, prompt_len=len(pid))
        else:
            thr = getattr(brain, "gate_threshold", None)
            gate_ok = thr is None or gate_val_computed >= thr
        if gate_ok:
            alpha_eff = float(alpha)
    elif gate_val is not None:
        gate_val_computed = float(gate_val)
    exact_used = False
    if alpha_eff > 0:
        mp, exact = brain.memory.query_probs(last_h, cortex.V, k=brain.k, temp=brain.temp,
                                             exact_thresh=exact_thresh)
        exact_used = bool(exact.any()) if exact is not None and exact.numel() else False
        if exact_used:
            mixed = (1.0 - alpha_eff) * p_base + alpha_eff * mp
            if exact is not None and exact.numel() >= p_base.shape[0]:
                p = torch.where(exact[:, None].bool(), mp, mixed)
            else:
                p = mp
        else:
            p = (1.0 - alpha_eff) * p_base + alpha_eff * mp
    else:
        p = p_base
    lp = torch.log(p.clamp_min(1e-12)).gather(1, tgt[:, None]).squeeze(1)
    total = float(lp.sum())
    avg = total / m
    return {"score": avg if normalize else total, "total_logprob": total,
            "avg_logprob": avg, "n_tokens": m, "gate": round(float(gate_val_computed), 4),
            "alpha_eff": float(alpha_eff), "prompt_len": len(pid),
            "exact_used": bool(exact_used)}


@torch.inference_mode()
def candidate_scores(cortex, prompt, candidates, brain=None, alpha=0.2, normalize=True,
                     exact_thresh=None):
    max_ctx = int(cortex.max_ctx)
    pid_full = cortex.encode(prompt)
    cids = [cortex.encode(c) for c in candidates]
    max_cid = max((len(c) for c in cids), default=0)
    if max_cid == 0:
        shared_pid = pid_full[-max_ctx:] if len(pid_full) >= max_ctx else list(pid_full)
    else:
        max_cid_eff = min(max_cid, max_ctx - 1)
        room = max_ctx - max_cid_eff
        shared_pid = pid_full[-room:] if len(pid_full) > room else list(pid_full)
    if not shared_pid:
        shared_pid = [0]
    shared_gate = None
    if brain is not None and alpha and alpha > 0 and len(brain.memory) > 0:
        shared_gate = prompt_gate(cortex, prompt, brain=brain)
    rows = []
    for i, cand in enumerate(candidates):
        st = continuation_logprob(cortex, prompt, cand, brain=brain, alpha=alpha,
                                  normalize=normalize, gate_val=shared_gate,
                                  prompt_ids=shared_pid, exact_thresh=exact_thresh)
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
    samples = [brain.generate_text(prompt, tokens=max_new_tokens, temperature=temperature,
                                   top_k=top_k, use_memory=(brain.episodes > 0), alpha=brain.alpha,
                                   repetition_penalty=1.0)
               for _ in range(int(n_samples))]
    # Shared prompt prefix across sampled candidates (same rule as candidate_scores).
    max_ctx = int(brain.cortex.max_ctx)
    pid_full = brain.cortex.encode(prompt)
    cids = [brain.cortex.encode(s) for s in samples]
    max_cid = max((len(c) for c in cids), default=0)
    max_cid_eff = min(max_cid, max_ctx - 1) if max_cid else 0
    room = max_ctx - max_cid_eff if max_cid else max_ctx
    shared_pid = pid_full[-room:] if len(pid_full) > room else list(pid_full)
    if not shared_pid:
        shared_pid = [0]
    shared_gate = None
    if brain is not None and len(brain.memory) > 0:
        from verifier import prompt_gate as _prompt_gate
        shared_gate = _prompt_gate(brain.cortex, prompt, brain=brain)
    scores = []
    for s in samples:
        st = continuation_logprob(brain.cortex, prompt, s, brain=brain, alpha=brain.alpha,
                                  normalize=True, prompt_ids=shared_pid, gate_val=shared_gate)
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
