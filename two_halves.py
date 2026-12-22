"""two_halves.py — one brain, two hemispheres joined by a narrow corpus callosum.

Left hemisphere  (language / prediction): GPT-2 forward passes, base next-token
    distribution, generation, decoding.
Right hemisphere (memory / affect): episodic store (SDR keys) with provenance,
    retrieval, surprise, Affect state.
Corpus callosum  (narrow channel): Left sends the current hidden state; Right
    answers with at most `bandwidth` memory candidate tokens + weights (and
    sources / affect temperature scale for questions).  `intact=False` models a
    callosotomy: the hemispheres no longer share information.

Experiments (writes two_hemispheres_results.json):
  1. cross-transfer: Right reads book 100 (12k tokens), Left predicts the next
     1.5k held-out tokens. Bandwidths 0 (cut), 2, 4, 8, 16 memory tokens.
  2. verbatim recall: Left decodes read targets via Right vs alone (cut).
  3. grounded QA on the 6-paper store: cut (Left alone) vs intact (Right sends
     top source passage + citations + affect temperature scale).
  4. a short self-talk transcript Left <-> Right.
"""
import json
import re
import time
from pathlib import Path

import torch

from pretrained_brain import PretrainedCortex, raw_documents, chunk_ids
from live import EpisodicMemory
from affect import Affect

OUT = Path("two_hemispheres_results.json")


class Callosum:
    def __init__(self, intact=True, bandwidth=16):
        self.intact = bool(intact)
        self.bandwidth = int(bandwidth)
        self.sent_l2r = 0
        self.sent_r2l = 0

    def l_to_r(self, payload):
        if not self.intact:
            return None
        self.sent_l2r += 1
        return payload

    def r_to_l(self, payload):
        if not self.intact:
            return None
        self.sent_r2l += 1
        return payload


class LeftHemisphere:
    def __init__(self, cortex):
        self.cortex = cortex
        self.tok = cortex.tok

    def forward(self, ids):
        return self.cortex.hidden_logits(ids)


class RightHemisphere:
    """Memory + affect + provenance; does not generate language."""

    def __init__(self, cortex, memory, docs=None, affect=None):
        self.cortex = cortex
        self.memory = memory
        self.docs = dict(docs or memory.meta.get("docs") or {})
        self.affect = affect or Affect()
        self.k = 16
        self.temp = 0.08

    @torch.inference_mode()
    def read_ids(self, ids, doc_id=0, block=256):
        n = nll = 0.0
        n = 0
        for blk in chunk_ids(ids, block):
            x = blk[:-1]
            tgt = torch.tensor(blk[1:], dtype=torch.long, device=self.cortex.device)
            h, logits = self.cortex.hidden_logits(blk[:-1])
            lse = torch.logsumexp(logits, dim=-1)
            lp = logits.gather(1, tgt[:, None]).squeeze(1) - lse
            p = torch.exp(lp).clamp(0, 1)
            nll += float(-lp.sum())
            n += int(tgt.numel())
            self.memory.write(h, tgt, 1.0 - p,
                              doc_ids=torch.full((tgt.numel(),), int(doc_id), dtype=torch.long))
        return {"n": n, "base_nll": nll / max(n, 1)}

    @torch.inference_mode()
    def retrieve_message(self, h, bandwidth=None):
        """Sparse memory message: top-`bandwidth` target tokens + normalised weights."""
        bw = int(bandwidth if bandwidth is not None else self.bandwidth)
        if bw <= 0 or len(self.memory) == 0:
            return None
        mp, exact = self.memory.query_probs(h, self.cortex.V, k=self.k, temp=self.temp,
                                            exact_thresh=2.0)
        vals, idx = mp.topk(min(bw, mp.shape[1]), dim=-1)
        vals = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        _, sims = self.memory.nearest(h)
        return {"tokens": idx, "weights": vals, "max_sim": sims}

    @torch.inference_mode()
    def retrieve_sources(self, query_text, k=5, max_rows=8):
        if len(self.memory) == 0:
            return []
        c = self.cortex
        ids = c.encode(query_text)
        if not ids:
            return []
        h, _ = c.hidden_logits(ids[-c.max_ctx:])
        h = h[-min(len(ids), int(max_rows)):]
        idx, sims = self.memory.topk_neighbors(h, k=min(int(k), 16))
        if idx.numel() == 0:
            return []
        dids = self.memory.doc_ids[idx]
        agg = {}
        for r in range(idx.shape[0]):
            for j in range(idx.shape[1]):
                d = int(dids[r, j])
                if d < 0:
                    continue
                s = float(sims[r, j])
                rec = agg.setdefault(d, {"hits": 0, "best_sim": -2.0})
                rec["hits"] += 1
                rec["best_sim"] = max(rec["best_sim"], s)
        out = []
        for d, rec in sorted(agg.items(), key=lambda kv: kv[1]["best_sim"], reverse=True)[:int(k)]:
            info = dict(self.docs.get(str(d), {}))
            out.append({"doc_id": d, "source": info.get("source"), "title": info.get("title"),
                        "url": info.get("url"), "license": info.get("license"),
                        "year": info.get("year"), "best_sim": round(rec["best_sim"], 4),
                        "hits": rec["hits"]})
        return out


class HemisphereBrain:
    def __init__(self, cortex=None, memory=None, docs=None, intact=True, bandwidth=16,
                 alpha=0.2, affect=None):
        self.cortex = cortex or PretrainedCortex("gpt2")
        self.left = LeftHemisphere(self.cortex)
        self.memory = memory if memory is not None else EpisodicMemory(
            self.cortex.d, self.cortex.device, key_mode="sdr", sdr_k=64)
        self.right = RightHemisphere(self.cortex, self.memory, docs=docs, affect=affect)
        self.callosum = Callosum(intact=intact, bandwidth=bandwidth)
        self.alpha = float(alpha)
        self.V = self.cortex.V

    @torch.inference_mode()
    def generate(self, prompt, tokens=40, temperature=0.7, top_k=40, use_callosum=True,
                 bandwidth=None, repetition_penalty=1.0):
        c = self.cortex
        tok = c.tok
        ids = tok.encode(prompt)
        if not ids:
            ids = [tok.eos_token_id]
        cur = list(ids)[-c.max_ctx:]
        out = []
        old = self.callosum.intact
        self.callosum.intact = bool(use_callosum)
        bw = int(bandwidth if bandwidth is not None else self.callosum.bandwidth)
        try:
            for _ in range(int(tokens)):
                h, logits = c.hidden_logits(cur[-c.max_ctx:])
                step_logits = logits[-1]
                if self.callosum.intact:
                    msg = self.callosum.r_to_l(self.right.retrieve_message(h[-1:], bandwidth=bw))
                    if msg is not None:
                        p_b = torch.softmax(step_logits, dim=-1)
                        p_mem = torch.zeros_like(p_b)
                        p_mem.scatter_add_(0, msg["tokens"][0], msg["weights"][0])
                        p_mix = (1.0 - self.alpha) * p_b + self.alpha * p_mem
                        step_logits = torch.log(p_mix.clamp_min(1e-12))
                step_logits = step_logits.clone()
                step_logits[tok.eos_token_id] = -1e9
                if repetition_penalty and repetition_penalty > 1.0 and out:
                    for tid in set(out):
                        step_logits[tid] = step_logits[tid] / float(repetition_penalty)
                lg = step_logits / float(temperature)
                topv, topi = torch.topk(lg, min(int(top_k), lg.numel()))
                p = torch.softmax(topv, dim=-1)
                j = int(torch.multinomial(p, 1))
                t = int(topi[j])
                out.append(t)
                cur.append(t)
        finally:
            self.callosum.intact = old
        return tok.decode(out)

    @torch.inference_mode()
    def ask(self, question, tokens=40, temperature=0.7, graph=True):
        """graph=True: intact callosum (Right sends sources + passage + affect scale);
        graph=False: callosotomy (Left answers from question alone)."""
        self.callosum.intact = bool(graph)
        sources = self.right.retrieve_sources(question) if self.callosum.intact else []
        passage = ""
        if sources:
            passage = str(self.right.docs.get(str(sources[0]["doc_id"]), {}).get("text") or "")
        if passage:
            prompt = passage[:1100].strip() + f"\n\nQuestion: {question}\nAnswer:"
        else:
            prompt = question
        # affect crosses the callosum as a temperature scale when intact
        tscale = self.right.affect.temperature_scale() if self.callosum.intact else 1.0
        ans = self.generate(prompt, tokens=tokens, temperature=temperature * tscale,
                            use_callosum=self.callosum.intact)
        return {"answer": ans.strip(), "sources": sources,
                "grounded_on": sources[0]["doc_id"] if sources else None,
                "passage": passage, "temperature_scale": tscale}


class SelfTalkLoop:
    """Left (language) <-> Right (memory/affect) self-talk over the shared callosum.

    Right opens with a memory/affect note; Left replies with language generated
    through the shared cortex + callosum memory mix; Right appraises the reply
    (retrieval similarity -> coherence/surprise) updates Affect, and answers
    with the next memory hit.  With `remember=True`, each Left utterance is
    written into Right's episodic store as a `source="selftalk"` document so the
    self-talk becomes experience that can be recalled/slept on later.
    """

    def __init__(self, brain):
        self.brain = brain
        self.right = brain.right
        self.cortex = brain.cortex

    @staticmethod
    def _snip(text, n_words=18):
        return " ".join(str(text).split()[:n_words])

    def _right_note(self, sources, topic=None):
        if sources:
            top = sources[0]
            doc = self.right.docs.get(str(top["doc_id"]), {})
            title = str(top.get("title") or "something I read").strip().rstrip(".")
            body = str(doc.get("text") or "").strip()
            if body.lower().startswith(title.lower()):
                body = body[len(title):].lstrip(" .:;-")
            snip = self._snip(body, 22)
            return f"{title}. {snip}".strip()
        af = self.right.affect
        return f"I don't have a memory of {self._snip(topic or 'that', 6)}; I feel {af.mood()}."

    def _left_turn(self, transcript, tokens=28, temperature=0.75):
        lines = []
        for m in transcript[-4:]:
            who = "Left" if m["speaker"] == "L" else "Right"
            lines.append(f"{who}: {m['text'][:220]}")
        prompt = "\n".join(lines) + "\nLeft:"
        out = self.brain.generate(prompt, tokens=tokens, temperature=temperature,
                                  top_k=40, use_callosum=True,
                                  bandwidth=self.brain.callosum.bandwidth,
                                  repetition_penalty=1.25)
        clean = " ".join(ln.strip() for ln in out.splitlines() if ln.strip())[:240]
        return clean or "(silence)"

    def _remember(self, text, tag=""):
        c = self.cortex
        ids = c.encode(text)[:512]
        if len(ids) < 2:
            return None
        existing = [int(k) for k in self.right.docs if str(k).isdigit()]
        doc_id = (max(existing) + 1) if existing else 0
        with torch.inference_mode():
            h, logits = c.hidden_logits(ids[:-1])
            tgt = torch.tensor(ids[1:], dtype=torch.long, device=c.device)
            lse = torch.logsumexp(logits, dim=-1)
            lp = logits.gather(1, tgt[:, None]).squeeze(1) - lse
            p = torch.exp(lp).clamp(0, 1)
            self.right.memory.write(h, tgt, 1.0 - p,
                                    doc_ids=torch.full((tgt.numel(),), doc_id, dtype=torch.long))
        self.right.docs[str(doc_id)] = {
            "doc_id": doc_id, "source": "selftalk",
            "title": f"self-talk {time.strftime('%H:%M:%S')} {tag}".strip(),
            "url": "", "license": "self-generated", "text": text[:8000],
            "n_tokens": int(len(ids) - 1), "year": time.strftime("%Y"),
        }
        return doc_id

    def run(self, topic="", turns=3, tokens=28, temperature=0.8, remember=True):
        q = (topic or "").strip() or "what do i know"
        used = set()

        def fresh_sources(query, k=5, topn=3):
            out = []
            for s in self.right.retrieve_sources(query, k=k):
                if s.get("source") == "selftalk" or int(s["doc_id"]) in used:
                    continue
                out.append(s)
                if len(out) >= topn:
                    break
            return out

        srcs = fresh_sources(q, k=5, topn=1)
        for s in srcs:
            used.add(int(s["doc_id"]))
        transcript = [{"speaker": "R", "text": self._right_note(srcs, q), "sources": srcs[:2]}]
        affect0 = self.right.affect.state()
        remembered = []
        for t in range(int(turns)):
            ltxt = self._left_turn(transcript, tokens=tokens, temperature=temperature)
            transcript.append({"speaker": "L", "text": ltxt})
            lsrc = (fresh_sources(ltxt, k=4, topn=1)
                    if ltxt and ltxt != "(silence)" else [])
            for s in lsrc:
                used.add(int(s["doc_id"]))
            best = lsrc[0]["best_sim"] if lsrc else 0.0
            coherence = max(0.0, min(1.0, (best - 0.30) / 0.40))
            surprise = 1.0 - coherence
            prev_text = " ".join(m["text"].lower() for m in transcript[:-1])
            repetition = 1.0 if ltxt and ltxt.lower() in prev_text else 0.0
            novelty = 0.0 if repetition else 1.0
            st = self.right.affect.appraise(surprise=surprise, novelty=novelty,
                                            accuracy=coherence, repetition=repetition)
            if lsrc:
                rtxt = self._right_note(lsrc, ltxt)
            else:
                rtxt = (f"That is new to me; I feel {self.right.affect.mood()} "
                        f"(v{self.right.affect.valence:+.2f} a{self.right.affect.arousal:.2f}).")
            transcript.append({"speaker": "R", "text": rtxt, "sources": lsrc[:2],
                               "appraisal": {"surprise": round(surprise, 2),
                                             "coherence": round(coherence, 2),
                                             "mood": st.get("mood") if isinstance(st, dict)
                                             else self.right.affect.mood()}})
            if remember and ltxt and ltxt != "(silence)" and len(ltxt.split()) >= 3:
                did = self._remember(ltxt, tag=f"t{t}")
                if did is not None:
                    remembered.append(did)
        return {"topic": q, "turns": int(turns), "transcript": transcript,
                "affect_start": affect0, "affect_end": self.right.affect.state(),
                "remembered_doc_ids": remembered}


# ------------------------------------------------------------------ helpers -
def collect_blocks(c, ids, block=256):
    h_list = []
    for blk in chunk_ids(ids, block):
        h, logits = c.hidden_logits(blk[:-1])
        tgt = torch.tensor(blk[1:], dtype=torch.long, device=c.device)
        h_list.append({"h": h, "logits": logits, "tgt": tgt})
    return h_list


def content_words(s):
    return set(w for w in re.findall(r"[a-z]{4,}", s.lower()))


def main():
    t0 = time.time()
    torch.manual_seed(0)
    brain = HemisphereBrain(intact=True, bandwidth=16)
    c = brain.cortex
    print(f"[setup] cortex {c.model_name} d={c.d} V={c.V} | SDR memory k={brain.memory.sdr_k}")

    # ---------- experiment 1+2: book 100 into Right; Left predicts held-out ----
    docs = raw_documents()
    ids = c.encode(docs[100])[: 12000 + 1500]
    read_ids, test_ids = ids[:12000], ids[12000:13500]
    print("[read] Right hemisphere reads book 100 (12k tokens) ...")
    rr = brain.right.read_ids(read_ids, doc_id=0)
    brain.right.docs["0"] = {"doc_id": 0, "source": "gutenberg", "title": "book 100"}
    print(f"[read] {rr['n']} episodes written to Right memory")
    with torch.inference_mode():
        test_blocks = collect_blocks(c, test_ids)
    V = c.V
    base_n = base_ok = 0
    base_nll = 0.0
    for blk in test_blocks:
        p_b = torch.softmax(blk["logits"], dim=-1)
        tgt = blk["tgt"]
        base_nll += float(-p_b.gather(1, tgt[:, None]).squeeze(1).clamp_min(1e-12).log().sum())
        base_ok += int((p_b.argmax(-1) == tgt).sum())
        base_n += int(tgt.numel())
    base = {"n": base_n, "top1": base_ok / max(base_n, 1), "nll": base_nll / max(base_n, 1)}
    print(f"[base Left alone] top1 {base['top1']*100:.2f}% nll {base['nll']:.4f}")

    cross = {"base_left_alone": base, "by_bandwidth": {}}
    for bw in (0, 2, 4, 8, 16):
        ok = n = 0
        nll = 0.0
        for blk in test_blocks:
            p_b = torch.softmax(blk["logits"], dim=-1)
            tgt = blk["tgt"]
            if bw == 0:
                p_m = p_b
            else:
                msg = brain.right.retrieve_message(blk["h"], bandwidth=bw)
                p_mem = torch.zeros_like(p_b)
                p_mem.scatter_add_(1, msg["tokens"], msg["weights"])
                p_m = (1.0 - brain.alpha) * p_b + brain.alpha * p_mem
            nll += float(-p_m.gather(1, tgt[:, None]).squeeze(1).clamp_min(1e-12).log().sum())
            ok += int((p_m.argmax(-1) == tgt).sum())
            n += int(tgt.numel())
        rec = {"gain_pt": (ok - base_ok) / max(n, 1) * 100,
               "nll_delta": (nll - base_nll) / max(n, 1),
               "top1": ok / max(n, 1), "nll": nll / max(n, 1)}
        cross["by_bandwidth"][str(bw)] = rec
        label = "CUT (callosotomy)" if bw == 0 else f"intact bw={bw}"
        print(f"[cross-transfer {label}] top1 {rec['top1']*100:.2f}% nll {rec['nll']:.4f} "
              f"| gain {rec['gain_pt']:+.2f} pt, dNLL {rec['nll_delta']:+.4f}")

    # recall on first 4 read blocks: Left decodes via Right vs cut
    recall = {}
    with torch.inference_mode():
        rb = []
        for blk in chunk_ids(read_ids[:1024], 256)[:4]:
            h, logits = c.hidden_logits(blk[:-1])
            tgt = torch.tensor(blk[1:], dtype=torch.long, device=c.device)
            rb.append({"h": h, "logits": logits, "tgt": tgt})
        base_hit = 0
        intact_hit = 0
        sharp_hit = 0
        n_tot = 0
        for blk in rb:
            p_b = torch.softmax(blk["logits"], dim=-1)
            tgt = blk["tgt"]
            base_hit += int((p_b.argmax(-1) == tgt).sum())
            msg = brain.right.retrieve_message(blk["h"], bandwidth=1)
            p_mem = torch.zeros_like(p_b)
            p_mem.scatter_add_(1, msg["tokens"], msg["weights"])
            p_m = (1.0 - brain.alpha) * p_b + brain.alpha * p_mem
            intact_hit += int((p_m.argmax(-1) == tgt).sum())
            p_sharp = 0.2 * p_b + 0.8 * p_mem
            sharp_hit += int((p_sharp.argmax(-1) == tgt).sum())
            n_tot += int(tgt.numel())
    recall = {"n": n_tot, "cut_left_alone": base_hit / max(n_tot, 1),
              "intact_right_recall_alpha0.2": intact_hit / max(n_tot, 1),
              "intact_sharp_alpha0.8": sharp_hit / max(n_tot, 1)}
    print(f"[recall] left alone {recall['cut_left_alone']*100:.1f}% | via Right (waking a=.2) "
          f"{recall['intact_right_recall_alpha0.2']*100:.1f}% | sharp (a=.8) "
          f"{recall['intact_sharp_alpha0.8']*100:.1f}% (n={n_tot})")

    # ---------- experiment 3: grounded QA on the paper store -------------------
    mem_path = Path("episodic_memory_gpt2.pt")
    qa = {}
    if mem_path.exists():
        paper_mem = EpisodicMemory.load(mem_path, c.device, key_mode="sdr", sdr_k=64)
        qa_brain = HemisphereBrain(cortex=c, memory=paper_mem, intact=True, bandwidth=16)
        questions = [
            ("what is sparse distributed memory?", ("sparse distributed memory", "sparse distributed memory")),
            ("what are active dendrites in local processors?", ("active dendrites", "local processors")),
        ]
        for q, exp in questions:
            cut = qa_brain.ask(q, tokens=36, graph=False)
            intact = qa_brain.ask(q, tokens=36, graph=True)
            pw = content_words(intact["passage"])
            cut_ov = len(content_words(cut["answer"]) & pw) / max(len(content_words(cut["answer"])), 1)
            int_ov = len(content_words(intact["answer"]) & pw) / max(len(content_words(intact["answer"])), 1)
            src_titles = " | ".join(str(s.get("title", "")) for s in intact["sources"][:2])
            hit = any(e.lower() in src_titles.lower() for e in exp)
            qa[q] = {"cut": {"answer": cut["answer"][:220], "sources": 0,
                             "grounding_overlap": round(cut_ov, 3)},
                     "intact": {"answer": intact["answer"][:220],
                                "sources": [(s.get("source"), s.get("title"), s.get("best_sim"))
                                            for s in intact["sources"][:3]],
                                "grounding_overlap": round(int_ov, 3),
                                "source_hit": bool(hit),
                                "temperature_scale": intact["temperature_scale"]}}
            print(f"[QA] {q}")
            print(f"   CUT   : {cut['answer'][:150]!r} (grounding {cut_ov:.2f})")
            print(f"   INTACT: {intact['answer'][:150]!r} (grounding {int_ov:.2f}, source_hit={hit})")
    else:
        qa = {"error": "episodic_memory_gpt2.pt not found"}

    # ---------- experiment 4: short self-talk transcript -----------------------
    transcript = []
    src = brain.right.docs.get("0")
    note = f"[R] I have read book 100; {len(brain.memory)} episodes in memory."
    transcript.append(note)
    reply = brain.generate("R: I have read book 100 and remember its text.\nL:", tokens=28,
                           temperature=0.7, use_callosum=True, bandwidth=16)
    transcript.append("[L] " + reply.strip())
    # Right answers from memory about Left's utterance
    srcs = brain.right.retrieve_sources(reply.strip() or "the book", k=1)
    if srcs:
        r2 = f"[R] that reminds me of {srcs[0].get('title')} (sim {srcs[0].get('best_sim')})"
    else:
        r2 = "[R] no memory matched that."
    transcript.append(r2)

    out = {"cross_transfer": cross, "recall": recall, "qa": qa,
           "self_talk": transcript,
           "callosum": {"intact": brain.callosum.intact,
                        "sent_l2r": brain.callosum.sent_l2r, "sent_r2l": brain.callosum.sent_r2l},
           "seconds": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(out, indent=1))
    print("[self-talk] " + " || ".join(transcript))
    print(f"[done] {OUT} ({out['seconds']}s)")


if __name__ == "__main__":
    main()
