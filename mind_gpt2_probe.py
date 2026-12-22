"""mind_gpt2_probe.py — test #5: bridge Mind into GPT-2 space.

Builds a GPT-2 semantic space over the 500-word live vocabulary: word vectors =
mean GPT-2 input embeddings of " word", semantic matrix M = softmax over top-12
cosine neighbours per word. Mind(sem=space, cortex=gpt2) then thinks directly in
a GPT-2 embedding space with the GPT-2 next-word prior (and 500 words instead of
the 178-word fable lexicon).

Compares chains from the old fable-lexicon Mind vs the GPT-2-space Mind on words
present in both lexica, scored by teacher-forced GPT-2 NLL of the chain text
(lower = more fluent to a real LM). Writes mind_gpt2_results.json.
"""
import json
import time
from pathlib import Path

import torch

from pretrained_brain import PretrainedCortex, WordPrior
from mind import Mind
from live import load_live_vocab

OUT = Path("mind_gpt2_results.json")


class Gpt2SemanticSpace:
    """Minimal SemanticCortex-compatible lexicon built from GPT-2 embeddings."""

    def __init__(self, cortex, words, top_n=12, temp=0.1):
        self.cortex = cortex
        self.words = list(words)
        self.w2i = {w: i for i, w in enumerate(self.words)}
        wte = cortex.model.transformer.wte.weight.detach().float()
        embs = []
        kept = []
        for w in self.words:
            ids = cortex.tok.encode(" " + w, add_special_tokens=False)
            if not ids:
                continue
            v = wte[ids].mean(0)
            v = v / (v.norm() + 1e-6)
            embs.append(v)
            kept.append(w)
        self.words = kept
        self.w2i = {w: i for i, w in enumerate(self.words)}
        E = torch.stack(embs).to(cortex.device)
        V = E.shape[0]
        sims = E @ E.T
        sims.fill_diagonal_(-2.0)
        k = min(int(top_n), V - 1)
        tv, ti = torch.topk(sims, k, dim=1)
        w = torch.softmax(tv / float(temp), dim=1)
        M = torch.zeros(V, V, device=cortex.device)
        M.scatter_(1, ti, w)
        self.M = M
        self.emb = E
        self.vocab_size = V


def chain_nll(cortex, chain):
    """Teacher-forced GPT-2 NLL per token for the chain text."""
    text = " ".join(chain)
    ids = cortex.tok.encode(text, add_special_tokens=False)
    if len(ids) < 2:
        return {"tokens": len(ids), "nll": None}
    with torch.inference_mode():
        x = torch.tensor(ids[:-1], dtype=torch.long, device=cortex.device).unsqueeze(0)
        tgt = torch.tensor(ids[1:], dtype=torch.long, device=cortex.device)
        logits = cortex.model(input_ids=x, use_cache=False).logits[0].float()
        lse = torch.logsumexp(logits, dim=-1)
        lp = logits.gather(1, tgt[:, None]).squeeze(1) - lse
        return {"tokens": int(len(ids)), "nll": float(-lp.mean())}


def main():
    t0 = time.time()
    c = PretrainedCortex("gpt2")
    vocab, _ = load_live_vocab()
    space = Gpt2SemanticSpace(c, vocab)
    print(f"[space] GPT-2 semantic space: {len(space.words)}/{len(vocab)} words kept, "
          f"M {tuple(space.M.shape)}, coverage single-token prior:")

    old_mind = Mind(seed=0, personality="balanced", memory_bridge=False, cortex=False)
    new_mind = Mind(seed=0, personality="balanced", memory_bridge=False, cortex=c, sem=space)
    prior_new = WordPrior(c, space.words)
    print(f"  old lexicon {len(old_mind.sem.words)} (prior 166/178); new lexicon {len(space.words)} "
          f"(single-token prior {len(prior_new.words)}/{len(space.words)})")

    shared = [w for w in ("cat", "love", "light", "water", "fire", "mother", "night", "bird", "house", "tree")
              if w in old_mind.sem.w2i and w in new_mind.sem.w2i]
    seeds = shared or [w for w in old_mind.sem.words if w in new_mind.sem.w2i][:6]
    print("[seeds]", seeds)

    out = {"old_lexicon": len(old_mind.sem.words), "new_lexicon": len(space.words),
           "new_prior_single_token": len(prior_new.words), "seeds": seeds, "chains": {}}
    nlls_old, nlls_new = [], []
    for s in seeds:
        # fresh minds per seed to avoid drift/state carryover
        mo = Mind(seed=0, personality="balanced", memory_bridge=False, cortex=False)
        mn = Mind(seed=0, personality="balanced", memory_bridge=False, cortex=c, sem=space)
        co = mo.run(s, steps=10)
        cn = mn.run(s, steps=10)
        so = chain_nll(c, co)
        sn = chain_nll(c, cn)
        if so["nll"] is not None:
            nlls_old.append(so["nll"])
        if sn["nll"] is not None:
            nlls_new.append(sn["nll"])
        out["chains"][s] = {"old": co, "gap2": cn, "old_nll": so["nll"], "gap2_nll": sn["nll"],
                             "old_unique": len(set(co)), "gap2_unique": len(set(cn))}
        print(f"[{s}] old : {' -> '.join(co)}  (nll {so['nll']})")
        print(f"[{s}] gpt2: {' -> '.join(cn)}  (nll {sn['nll']})")

    out["mean_nll_old"] = sum(nlls_old) / max(len(nlls_old), 1)
    out["mean_nll_gpt2space"] = sum(nlls_new) / max(len(nlls_new), 1)
    out["nll_improvement"] = out["mean_nll_old"] - out["mean_nll_gpt2space"]
    out["seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"[summary] mean GPT-2 NLL of chains: fable-lexicon {out['mean_nll_old']:.3f} -> "
          f"GPT-2-space {out['mean_nll_gpt2space']:.3f} (improvement {out['nll_improvement']:+.3f})")
    print(f"[done] {OUT} ({out['seconds']}s)")


if __name__ == "__main__":
    main()
