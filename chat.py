"""chat.py — one chatbot over the whole BioBrain pipeline.

    text -> hippocampus (BioBrain + ContinualBrain)      what do I associate with this?
         -> drive system (curiosity/social/boredom/knowledge) -> emotion tone
         -> Broca's cortex (GRU)                         turn (tone, concept) into a sentence

Run:  python3.13 chat.py

Commands: /help  /teach <input> => <target>  /dream [seed]  /sleep  /stats
          /emotion <social|curious|bored|calm>  /save  /reload  /exit
Free-form `teach x => y` also works without the slash.
"""
import argparse
import json
import random
import re
import time
from pathlib import Path

import torch

from bio_brain import (
    word_to_stimulus, decode_activity, k_wta, CHECKPOINT_PATH, STEPS, K_HIDDEN,
)
from continual import ContinualBrain
from cortex import SpeechCortex, build_vocab, train_broca, BOS, EMOTIONS, BOOTSTRAP
from brain_dataset import (
    get_all_association_pairs, get_drive_to_emotion, get_emotion_modifiers,
    get_concept_to_sentences,
)
from neocortex import SemanticCortex, load_codes
from predict import PredictiveCortex, CKPT as PREDICT_CKPT
from affect import Affect

try:
    from confidence import ConfidenceMonitor, distribution_confidence
except Exception:                                   # pragma: no cover
    ConfidenceMonitor = None
    distribution_confidence = None

SPEECH_CKPT = Path("speech_cortex.pt")
EPISODIC_CKPT = Path("episodic_memory.pt")
PRETRAINED_CKPT = Path("episodic_memory_gpt2.pt")
CONFIDENCE_MODEL = Path("confidence_model.json")
OWN_CKPT = Path("runs/abl_16k_fullkv_gelu_full/best.pt")
OWN_MEM_RAW = Path("cortex_v2/episodic_memory_16k.pt")
OWN_MEM_COMPRESSED = Path("cortex_v2/episodic_memory_16k_compressed.pt")
OWN_MEM = OWN_MEM_COMPRESSED if OWN_MEM_COMPRESSED.exists() else OWN_MEM_RAW
OWN_MEM_X10 = Path("cortex_v2/episodic_memory_16k_x10_compressed.pt")
OWN_SEM = Path("cortex_v2/semantic_store_16k.pt")
OWN_CONF = Path("cortex_v2/confidence_model_16k.json")
OWN_GATE_RAW = Path("cortex_v2/memory_gate_16k.json")
OWN_GATE_COMPRESSED = Path("cortex_v2/memory_gate_16k_compressed.json")
OWN_GATE = OWN_GATE_COMPRESSED if OWN_GATE_COMPRESSED.exists() else OWN_GATE_RAW
OWN_GATE_X10 = Path("cortex_v2/memory_gate_16k_x10_compressed_v2.json")
OWN_TASK_LORA = Path("runs/ret_lora64_replay_16k_gelu/star_lora.pt")
# Explicit cap for freshly-created session stores (never applied to benchmark loads).
OWN_MAX_ITEMS = 500_000
# Writable session store: benchmark stores are read-only; /own read, /save and
# dirty exit persist here with their own exact/manifest sidecars.
OWN_SESSION_DIR = Path("cortex_v2/user_memory")
OWN_SESSION_MEM = OWN_SESSION_DIR / "user_memory_16k.pt"
# optional verbatim/span exact-recall channel alongside the gist store
OWN_EXACT = Path("cortex_v2/episodic_memory_16k_sleepraw.pt")
OWN_EXACT_X10 = Path("cortex_v2/episodic_memory_16k_x10_raw.pt")
OWN_SPAN_1X = Path("cortex_v2/span_memory_16k.pt")
OWN_SPAN_X10 = Path("cortex_v2/span_memory_16k_x10.pt")
OWN_POINTER_HEAD = Path("runs/metal_16k/copy_pointer_head.pt")
OWN_SPAN = None
OWN_MODEL_TAG = "1x"
# Merge completed works: prefer the 10x root + validated v2 gate + exact raw + span
# when those artifacts exist. 1x remains the fallback.
if OWN_MEM_X10.exists() and OWN_GATE_X10.exists():
    OWN_MEM = OWN_MEM_X10
    OWN_MEM_COMPRESSED = OWN_MEM_X10
    OWN_GATE = OWN_GATE_X10
    OWN_EXACT = OWN_EXACT_X10 if OWN_EXACT_X10.exists() else OWN_EXACT
    OWN_SPAN = OWN_SPAN_X10 if OWN_SPAN_X10.exists() else None
    OWN_MODEL_TAG = "10x_merged"
else:
    OWN_SPAN = OWN_SPAN_1X if OWN_SPAN_1X.exists() else None
# fallback to the 8k arm if the 16k GELU artifacts are unavailable
if not OWN_CKPT.exists():
    OWN_CKPT = Path("runs/rental_8k/best.pt")
    OWN_MEM_RAW = Path("cortex_v2/episodic_memory_8k.pt")
    OWN_MEM_COMPRESSED = Path("cortex_v2/episodic_memory_8k_compressed.pt")
    OWN_MEM = OWN_MEM_COMPRESSED if OWN_MEM_COMPRESSED.exists() else OWN_MEM_RAW
    OWN_SEM = Path("cortex_v2/semantic_store_8k.pt")
    OWN_CONF = Path("cortex_v2/confidence_model_8k.json")
    OWN_GATE_RAW = Path("cortex_v2/memory_gate_8k.json")
    OWN_GATE_COMPRESSED = Path("cortex_v2/memory_gate_8k_compressed.json")
    OWN_GATE = OWN_GATE_COMPRESSED if OWN_GATE_COMPRESSED.exists() else OWN_GATE_RAW
    OWN_TASK_LORA = Path("runs/ret_lora64_replay_8k/star_lora.pt")
    OWN_EXACT = Path("cortex_v2/episodic_memory_8k_sleepraw.pt")
    OWN_SESSION_MEM = OWN_SESSION_DIR / "user_memory_8k.pt"
    OWN_SPAN = None
    OWN_MODEL_TAG = "8k_fallback"
OWN_STREAM_DIR = Path("corpus_v2/stream")
OWN_TASK_RX = re.compile(r"(sort these numbers|from smallest to largest|answer:\s*$|"
                         r"^\s*-?\d+\s*[\+\-\*/]\s*-?\d+\s*=?\s*$)", re.I)


def detect_task_prompt(text):
    """Cheap router for the retention task adapter (arithmetic / sorting templates)."""
    s = (text or "").strip()
    if not s:
        return None
    low = s.lower()
    if "sort these numbers" in low or ("sort" in low and "smallest to largest" in low):
        return "sort"
    if ("answer:" in low and re.search(r"\d", low)) or OWN_TASK_RX.search(s):
        return "arith"
    return None


def task_solve(prompt, kind):
    """Compute the expected answer for the known template families (chat verifier)."""
    s = (prompt or "").strip()
    if kind == "sort":
        m = re.search(r"smallest to largest:\s*([0-9,\s\-]+?)\s*->", s, re.I)
        if not m:
            return None
        nums = [int(x) for x in re.findall(r"-?\d+", m.group(1))]
        return ", ".join(str(x) for x in sorted(nums)) if nums else None
    if kind == "arith":
        m = re.search(r"A box has (\d+) red balls and (\d+) blue balls", s, re.I)
        if m:
            return str(int(m.group(1)) + int(m.group(2)))
        m = re.search(r"\b\w+ has (\d+) apples\b.*?\beats (\d+) of them", s, re.I)
        if m:
            return str(int(m.group(1)) - int(m.group(2)))
        m = re.search(r"\b\w+ has (\d+) coins and finds (\d+) more", s, re.I)
        if m:
            return str(int(m.group(1)) + int(m.group(2)))
        m = re.search(r"\b\w+ has (\d+) stickers, gets (\d+) more, then gives 3 away", s, re.I)
        if m:
            return str(int(m.group(1)) + int(m.group(2)) - 3)
        m = re.match(r"\s*(?:what is\s+)?(-?\d+)\s*([+\-*/])\s*(-?\d+)", s, re.I)
        if m:
            a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
            if op == "+": return str(a + b)
            if op == "-": return str(a - b)
            if op == "*": return str(a * b)
            if op == "/" and b != 0: return str(a // b) if a % b == 0 else str(round(a / b, 2))
    return None


def _run_task_adapter_impl(tb, prompt, kind):
    """Propose -> verify -> select with the task adapter; returns (answer_text, verified, how)."""
    from verifier import propose_verify, extract_last_number, normalize_answer
    gold = task_solve(prompt, kind)
    if kind == "arith" and gold is not None:
        res = propose_verify(tb, prompt, n_samples=8, max_new_tokens=4, temperature=0.8, top_k=40,
                             parse_fn=extract_last_number,
                             verify_fn=lambda a: normalize_answer(str(extract_last_number(a))) ==
                             normalize_answer(gold))
        cands = [res.get("selected"), res.get("greedy_parsed")]
        cands += [extract_last_number(x) for x in res.get("samples", [])]
        for val in cands:
            if val is not None and normalize_answer(str(val)) == normalize_answer(gold):
                return str(val).strip(), True, "verified"
        val = res.get("greedy_parsed") or extract_last_number(res.get("greedy", "")) or res.get("greedy", "")
        return str(val).strip(), False, "fallback"
    if kind == "sort" and gold is not None:
        gold_nums = [int(x) for x in re.findall(r"-?\d+", gold)]
        def ok(a):
            nums = [int(x) for x in re.findall(r"-?\d+", str(a))]
            return nums[:len(gold_nums)] == gold_nums
        res = propose_verify(tb, prompt, n_samples=4, max_new_tokens=16, temperature=0.8, top_k=40,
                             parse_fn=lambda x: str(x).split("\n")[0].strip(), verify_fn=ok)
        for cand in [res.get("selected"), res.get("greedy")] + list(res.get("samples", [])):
            if cand and ok(cand):
                return str(cand).split("\n")[0].strip(), True, "verified"
        return str(res.get("greedy", "")).split("\n")[0].strip(), False, "fallback"
    out = tb.generate_text(prompt, tokens=12, temperature=0.0, use_memory=False, alpha=0.0)
    return out.split("\n")[0].strip(), False, "greedy"

def run_task_adapter(tb, prompt, kind):
    """Wrap task calls: use the shared LoRA bank's task expert, then restore."""
    c = getattr(tb, "cortex", None)
    shared = hasattr(c, "set_expert") and hasattr(c, "adapters")
    prev = getattr(c, "active_expert", None) if shared else None
    if shared and "task" in c.adapters:
        c.set_expert("task")
    try:
        return _run_task_adapter_impl(tb, prompt, kind)
    finally:
        if shared and prev in c.adapters:
            c.set_expert(prev)


def generate_own_bridged(b, prompt, tokens=48, temperature=0.75, top_k=40,
                         use_memory=True, use_span=True, **kw):
    """Prose generation: sleep expert + learned biology->metal bridge gate."""
    cortex = b.cortex
    adapters = getattr(cortex, "adapters", None)
    if adapters and "sleep" in adapters:
        cortex.set_expert("sleep")
    gate_decision = None
    alpha = b.alpha
    info = None
    bg = getattr(b, "bridge_gate", None)
    if use_memory and getattr(b, "episodes", 0) > 0 and bg is not None:
        try:
            from bridge_readout import extract_bridge_features
            ids = (cortex.encode(prompt) if isinstance(prompt, str)
                   else [int(x) for x in prompt])
            f, payload = extract_bridge_features(cortex, b, ids, return_payload=True)
            prob = float(bg.predict_proba(f)[0])
            gate_ok = bool(payload.get("gate_ok", False))
            use = bool(prob >= float(bg.threshold) and gate_ok)
            alpha = float(bg.alpha_max * prob) if use else 0.0
            gate_decision = (use, prob)
            info = {"use": use, "prob": prob, "alpha": alpha, "gate_ok": gate_ok}
        except Exception:
            gate_decision = None
            alpha = b.alpha
            info = None
    txt = b.generate_text(
        prompt, tokens=tokens, temperature=temperature, top_k=top_k,
        use_memory=use_memory, alpha=alpha, gate_decision=gate_decision,
        use_span=use_span, span_min_suffix=b.span_min_suffix, **kw)
    return txt, info


def is_question_prompt(text):
    s = (text or "").strip()
    if not s:
        return False
    if s.endswith("?"):
        return True
    return bool(re.match(r"^(who|what|where|when|why|how|which|is|are|was|were|did|does|do|"
                         r"can|could|would|should|tell me|explain|describe|give me)\b", s, re.I))


_QUOTE_STOP = set("""a an the and or but if of in on at to for with about from by as is are was were be been being
do does did can could would should will shall may might must i you he she it we they his her their our your my me
this that these those there here what who whom whose which when where why how tell please explain describe give
book books text passage passages story stories say says said""".split())
_QUOTE_CACHE = {}


def _load_doc_text(brain, doc_id):
    key = str(doc_id)
    info = brain.docs.get(key, {})
    bid = str(info.get("id") or "").replace("pg", "")
    if bid:
        p = Path("corpus_v2/stream") / f"pg{bid}.txt"
        if p.exists():
            return p.read_text(encoding="utf-8", errors="ignore"), info
    return str(info.get("text") or ""), info


def _doc_snippets(brain, doc_id):
    key = str(doc_id)
    text, info = _load_doc_text(brain, doc_id)
    cached = _QUOTE_CACHE.get(key)
    if cached and cached["n"] == len(text):
        return cached
    snips = []
    seen = set()
    head_lines = [ln.strip() for ln in text[:800].splitlines() if ln.strip()]
    kept = []
    for ln in head_lines:
        low = ln.lower()
        if low.startswith(("contents", "chapter", "preface", "table of contents")):
            break
        kept.append(ln)
        if len(kept) >= 4:
            break
    head_lines = kept
    if head_lines:
        head = re.sub(r"\s+", " ", " ".join(head_lines))[:280]
        snips.append(("header", head, head.lower()))
        seen.add(head.lower())
    for m in re.finditer(r"[^.!?\n][^.!?]{20,360}[.!?]", text):
        sent = re.sub(r"\s+", " ", m.group(0)).strip()
        low = sent.lower()
        if 25 <= len(sent) <= 360 and low not in seen:
            seen.add(low)
            snips.append(("sentence", sent, low))
    cached = {"n": len(text), "info": info, "snips": snips}
    _QUOTE_CACHE[key] = cached
    return cached


# Standalone retrieval component (retrieval_qa.py); the hybrid find_quotes is
# defined once below and prefers the active brain's docs.
_QUOTE_INDEX = None


def get_quote_index(brain=None):
    global _QUOTE_INDEX
    if _QUOTE_INDEX is None:
        try:
            from retrieval_qa import QuoteIndex
            # Prefer the active brain's own document set over the hardcoded 1x
            # default store so a 10x brain quotes the books it actually holds.
            if brain is not None and getattr(brain, "docs", None):
                try:
                    _QUOTE_INDEX = QuoteIndex.from_brain(brain)
                except Exception:
                    _QUOTE_INDEX = None
            if _QUOTE_INDEX is None:
                try:
                    _QUOTE_INDEX = QuoteIndex.from_store()
                except Exception:
                    if brain is None:
                        return None
                    _QUOTE_INDEX = QuoteIndex.from_brain(brain)
        except Exception:
            return None
    return _QUOTE_INDEX


def invalidate_quote_index():
    """Drop the cached QuoteIndex after the active store gains documents."""
    global _QUOTE_INDEX
    _QUOTE_INDEX = None


def find_quotes(brain, query, k=3):
    """Hybrid extractive search via retrieval_qa.QuoteIndex (lexical + SDR memory boost)."""
    idx = get_quote_index(brain)
    if idx is not None:
        try:
            return idx.search(query, k=k, brain=brain, use_memory=True)
        except Exception:
            return idx.search(query, k=k, use_memory=False)
    return []


HELP = """Commands:
  /teach <input> => <target>   teach the hippocampus a new association (stored for sleep)
  /think [seed]                free-running thought: spreading activation over learned semantic memory
  /mind [seed]                 full cognitive loop: drives + affect + workspace + semantic spreading (+ GPT-2 prior)
  /cortex                      status of the pretrained GPT-2 cortex and its episodic store
  /cortex read <N|path> [max_tokens]  read a corpus book or text file into GPT-2 episodic memory
  /cortex recall <cue words>   GPT-2 + episodic pattern completion from text it read
  /cortex gen <prompt>         GPT-2 continuation (re-ranked by its episodic memory when available)
  /cortex sleep [steps]        consolidate the last read doc into LoRA adapters (guard: keep old retained)
  /own [status|on|off]         own BPE cortex (16k GELU full-MHA + re-encoded SDR store); on = normal chat & /ask use it
  /own read <N|path> [max_tokens]  read held-out book N (0..15) or a text file into the own episodic store
  /own recall <cue>            own cortex + SDR episodic pattern completion
  /own gen <prompt>            own cortex continuation (re-ranked by its episodic memory)
  /own ask <question>          extractive quote answer over stored books (no generation; use /ask for grounded generation+confidence)
  /own sem <token_id> [k]      semantic bridge: top next-token successors of a BPE token id
  /own sleep [N|path] [steps]  consolidate a held-out book (N) or text file into own-cortex LoRA (replay + guard)
  /own task [on|off|status|<prompt>]  route arithmetic/sorting prompts to the retention task adapter (or run one)
  /own quote <query>           extractive search over stored books (quotes + citations, no generation)
  /own mode [honest|raw]       chat behaviour: honest = quote/task or abstain; raw = old free-form continuation
  /own span [on|off|status]    context-stable verbatim SpanStore channel (merged 10x artifacts)
  /own wm [on|off|status|clear|reward good|bad|pick <query> :: <a> | <b> ...] parameter-free working-memory note buffer (BM25 + reward utility trace + mixed neuromod + learned pointer readout)
  /ask <question>              grounded answer: active cortex (own 16k GELU by default, else GPT-2) + episodic memory, citing docs
  /selftalk [turns] [topic]    run the two-hemisphere self-talk loop (Right memory/affect <-> Left language)
  /predict [words]             free-running thought through the recurrent predictive cortex (predict.pt)
  /search <words>              pick the next word by bounded lookahead search (LM + episodic + semantic)
  /read <N|path> [max_tokens]  read a corpus book (index N of corpus_big.txt) or a text file into episodic memory
  /recall <cue words>          sharp verbatim recall of text read before (survives restarts)
  /dream [seed]                noisy hippocampal free-association chain + Broca sentence
  /sleep                       bounded consolidation (replay buffer -> w2) + persist episodic memory
  /emotion social|curious|bored|calm   force the tone of the next reply
  /stats                       edges, drives, buffer, counters
  /save                        persist brain + buffer + drives to bio_brain.pt (and cognitive state)
  /reload                      discard unsaved changes, reload last checkpoint
  /exit                        save and quit
or simply type a word/sentence to chat.
The brain abstains ("I don't know") when its confidence margin is below threshold
instead of guessing; teach it with /teach x => y."""


def word_sents(text):
    """Split free text into lowercase word sentences (same rules as live.parse_books)."""
    sents = []
    for s in re.split(r"(?<=[.!?])\s+", text.lower()):
        ws = re.findall(r"[a-z']+", s)
        if 3 <= len(ws) <= 40:
            sents.append(ws)
    return sents


class EpisodicChat:
    """Bridge from chat commands to the frozen transformer + persistent episodic store.

    Loaded lazily on the first /read or /recall so ordinary chat does not pay
    for the transformer.  The store (context hidden state -> next word) is
    saved to episodic_memory.pt and reloaded on the next process start.
    """

    def __init__(self, checkpoint=EPISODIC_CKPT, max_items=50000, device=None):
        self.checkpoint = Path(checkpoint)
        self.max_items = max_items
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.live = None
        self.w2i = None
        self.i2w = None
        self.loaded_from_disk = False

    def ensure(self):
        if self.live is not None:
            return self.live
        from live import LiveLearner, EpisodicMemory, load_live_base, load_live_vocab
        vocab, w2i = load_live_vocab()
        model = load_live_base(self.device)
        live = LiveLearner(model, vocab, self.device, alpha=0.2, k=16, temp=0.08)
        if self.max_items is not None:
            live.memory.max_items = int(self.max_items)
        self.w2i = w2i
        self.i2w = {i: w for i, w in enumerate(vocab)}
        if self.checkpoint.exists():
            try:
                mem = EpisodicMemory.load(self.checkpoint, self.device)
                # never lower a loaded store's saved capacity; explicit finite
                # request is ignored unless caller opts in via set_cap.
                from cortex_v2 import _respect_capacity
                _respect_capacity(mem, self.max_items, set_cap=False)
                live.memory = mem
                self.loaded_from_disk = True
                print(f"[episodic] loaded {len(mem)} episodes from {self.checkpoint} "
                      f"(saved {getattr(mem, 'meta', {}).get('saved_at', '?')})")
            except Exception as e:   # corrupt/unknown file: start with an empty store
                print(f"[episodic] could not load {self.checkpoint} ({e}); starting empty")
        self.live = live
        return live

    def encode_words(self, words):
        return [self.w2i[w] for w in words if w in self.w2i]

    def read(self, sents, max_tokens=4000, save=True):
        """Stream word sentences through the frozen cortex into episodic memory."""
        live = self.ensure()
        read, tot, raw_words = [], 0, 0
        for s in sents:
            if tot >= max_tokens:
                break
            ids = self.encode_words(s)
            if len(ids) < 2:
                continue
            read.append(ids)
            tot += len(ids)
            raw_words += len(s)
        if not read:
            return {"sents": 0, "tokens": 0, "raw_words": 0, "n": 0, "ok_base": 0,
                    "ok_mem": 0, "surprise_sum": 0.0, "episodes": len(live.memory)}
        st = live.read_book(read, write=True)
        live.update_drives(st, accuracy=st["ok_mem"] / max(st["n"], 1), novelty=1.0)
        if save:
            self.save()
        return {"sents": len(read), "tokens": tot, "raw_words": raw_words, **st,
                "episodes": len(live.memory)}

    def recall(self, cue_words, steps=24, sim_thresh=0.99):
        """Sharp k=1 recall: continue the cue verbatim from episodic memory."""
        live = self.ensure()
        ids = self.encode_words(cue_words)
        if not ids:
            return [], []
        out, sims = live.recall(ids, steps=steps, sim_thresh=sim_thresh)
        return [self.i2w[i] for i in out], sims

    def save(self):
        if self.live is None or len(self.live.memory) == 0:
            return None
        meta = {"saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "n_episodes": len(self.live.memory), "vocab_size": len(self.i2w or [])}
        return self.live.memory.save(self.checkpoint, meta=meta)

    def episodes(self):
        return len(self.live.memory) if self.live is not None else 0


def load_speech(epochs=300, seed=0):
    """Load (or train once and cache) Broca's speech cortex."""
    w2i, i2w = build_vocab(BOOTSTRAP)
    speech = SpeechCortex(vocab_size=len(w2i))
    if SPEECH_CKPT.exists():
        try:
            speech.load_state_dict(
                torch.load(SPEECH_CKPT, map_location="cpu", weights_only=True))
            speech.eval()
            return speech, w2i, i2w
        except Exception:
            pass
    torch.manual_seed(seed)
    print(f"[speech cortex] training Broca's area on {len(BOOTSTRAP)} seed sentences ...")
    t0 = time.time()
    train_broca(speech, w2i, epochs=epochs)
    print(f"[speech cortex] trained in {time.time() - t0:.1f}s -> cached {SPEECH_CKPT}")
    torch.save(speech.state_dict(), SPEECH_CKPT)
    return speech, w2i, i2w


def find_concept(text, vocab):
    """Longest known association input contained in the message (word-boundary)."""
    padded = " " + " ".join(text.lower().split()) + " "
    best = None
    for w in vocab:
        if (" " + w.lower() + " ") in padded and (best is None or len(w) > len(best)):
            best = w
    return best


def speak(speech, w2i, i2w, emotion, concept, modifiers):
    prompt = [BOS, w2i[f"<{emotion}>"]]
    if concept is not None and concept in w2i:
        prompt.append(w2i[concept])
    mods = modifiers[emotion]
    text = speech.generate(prompt, i2w, max_len=mods["max_len"],
                           temperature=mods["temperature"])
    return text.strip() or "..."


def pick_tone_concept(candidates, emotion, concept_map, lock_tone=False):
    """Choose a (concept, tone) combo Broca was actually trained on.

    Broca only knows the (emotion, concept) pairs from its 40 seed sentences;
    prompting an unseen combo makes the tiny GRU improvise. Prefer the driving
    emotion, else adopt the emotion its training data has for that concept.
    """
    for c in candidates:
        if c and any(e["emotion"] == emotion for e in concept_map.get(c, [])):
            return c, emotion
    if not lock_tone:
        for c in candidates:
            entries = concept_map.get(c, []) if c else []
            if entries:
                return c, entries[0]["emotion"]
    return None, emotion


MOOD_TO_EMOTION = {"excited": "social", "content": "calm", "curious": "curious",
                   "settled": "calm", "calm": "calm", "uneasy": "curious", "low": "bored"}


def choose_tone(life, drive_to_emotion):
    """Tone from drives, modulated by current affect (mood overrides when strong)."""
    drive_tone = drive_to_emotion.get(life.drives.get_dominant_drive(), "calm")
    a = getattr(life, "affect", None)
    if a is None:
        return drive_tone
    mood_tone = MOOD_TO_EMOTION.get(a.mood(), "calm")
    if mood_tone != "calm" and (abs(a.valence) >= 0.10 or a.arousal >= 0.50):
        return mood_tone
    return drive_tone


def scaled_modifiers(life, modifiers):
    """Speech sampling temperature scaled by affect (arousal warms, content cools)."""
    a = getattr(life, "affect", None)
    scale = a.temperature_scale() if a is not None else 1.0
    return {k: {**v, "temperature": v.get("temperature", 0.7) * scale}
            for k, v in modifiers.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--broca-epochs", type=int, default=300)
    ap.add_argument("--no-own", action="store_true",
                    help="start with hippocampus+Broca chat and GPT-2 /ask; own cortex via /own on")
    args = ap.parse_args()

    pairs = get_all_association_pairs()
    vocab = {}
    for x, y in pairs:
        vocab.setdefault(x, word_to_stimulus(x))
        vocab.setdefault(y, word_to_stimulus(y))

    life = ContinualBrain(vocab=vocab, probe_pairs=pairs, checkpoint=CHECKPOINT_PATH)
    if life.load():
        print(f"[hippocampus] loaded | w1={int(life.brain.w1.mask.sum())} "
              f"w2={int(life.brain.w2.mask.sum())} edges | "
              f"buffer={len(life.buffer)} | vocab={len(life.vocab)}")
    else:
        print("[hippocampus] no checkpoint — fresh brain (teach it something)")
    if len(life.buffer) == 0:
        life.seed_buffer(pairs)

    speech, w2i, i2w = load_speech(epochs=args.broca_epochs)
    concept_map = get_concept_to_sentences()
    sem_codes = load_codes()
    sem = SemanticCortex(sem_codes) if sem_codes else None
    print(f"[neocortex] {'semantic codes loaded (' + str(len(sem.words)) + ' words)' if sem else 'no word_codes.json — run: python3.13 neocortex.py --build'}")
    pred_model = PredictiveCortex.load() if PREDICT_CKPT.exists() else None
    ep = EpisodicChat()
    pc = None                                  # PersistentPretrainedBrain (lazy: /cortex or /mind)
    ob = None                                  # OwnBrain (lazy: own BPE cortex)
    task_brain = None                          # lazy retention task adapter (arithmetic/sorting)
    task_error = None
    task_load_failed = False
    task_auto = True
    chat_mode = "honest"
    own_span_on = True                        # use merged SpanStore channel when available
    own_mon = None                             # calibrated confidence monitor for own cortex
    own_active = (not args.no_own) and OWN_CKPT.exists() and OWN_MEM.exists()
    own_wm_on = False                        # parameter-free working-memory note buffer
    wm_buffer = None
    pointer_head_cache = {"head": None, "mean": None, "std": None, "error": None}

    def ensure_pointer_head():
        if pointer_head_cache["head"] is not None:
            return (pointer_head_cache["head"], pointer_head_cache["mean"],
                    pointer_head_cache["std"])
        try:
            from copy_pointer_head import load_pointer_head
            if not OWN_POINTER_HEAD.exists():
                raise FileNotFoundError(f"pointer head missing: {OWN_POINTER_HEAD}")
            head, mean, std, meta = load_pointer_head(OWN_POINTER_HEAD)
            pointer_head_cache.update({"head": head, "mean": mean, "std": std,
                                       "error": None, "meta": meta})
            return head, mean, std
        except Exception as e:
            pointer_head_cache["error"] = f"{type(e).__name__}: {e}"
            raise

    def ensure_wm(b):
        nonlocal wm_buffer
        if wm_buffer is None:
            from working_memory import WorkingMemoryBuffer
            from mixed_neuromod import MixedNeuromod
            from dopamine import DopamineSystem
            from cortisol import CortisolSystem
            wm_buffer = WorkingMemoryBuffer(
                b.cortex.encode, b.cortex.decode,
                budget_tokens=56, max_notes=3,
                reward_weight=0.35, utility_lr=0.5,
                neuromod=MixedNeuromod(
                    dopamine=DopamineSystem(tonic=0.55),
                    cortisol=CortisolSystem(baseline=0.15, accuracy_threshold=0.60, window=20)))
        return wm_buffer

    def wm_observe(text):
        if own_wm_on and wm_buffer is not None and text:
            wm_buffer.observe(text)

    def wm_note_for(query):
        if not own_wm_on or wm_buffer is None or not wm_buffer.archive:
            return ""
        try:
            return wm_buffer.retrieve(query, policy="bm25")
        except Exception:
            return ""

    def ensure_own():
        nonlocal ob, own_mon
        if ob is None:
            from cortex_v2 import OwnCortex, OwnBrain
            try:
                from metal_stack import MetalCortex
                adapters = {"base": None}
                _sp = OWN_CKPT.parent / "sleep_lora.pt"
                if _sp.exists():
                    adapters["sleep"] = str(_sp)
                if OWN_TASK_LORA.exists():
                    adapters["task"] = str(OWN_TASK_LORA)
                cortex = MetalCortex(OWN_CKPT, adapters, tokenizer_path=None)
                cortex.set_expert("sleep" if "sleep" in cortex.adapters else "base")
            except Exception:
                cortex = OwnCortex(OWN_CKPT)
            gate_thr = 0.65
            gate_feat = "top1_mean"
            gate_by_len = None
            gate_schema = "none"
            gate_status = "missing"
            gate_art = None
            if OWN_GATE.exists():
                try:
                    gate_art = json.loads(OWN_GATE.read_text(encoding="utf-8"))
                    if gate_art.get("schema") == "gate_v2":
                        gate_schema = "gate_v2"
                        gate_feat = gate_art.get("feature", "margin38")
                        gate_thr = float(gate_art["threshold"])
                        gate_by_len = gate_art.get("thresholds_by_len") or None
                        gate_status = str(gate_art.get("budget_status", "provisional"))
                    elif gate_art.get("threshold") is not None:
                        gate_schema = "v1_legacy"
                        gate_feat = "top1_mean"
                        gate_thr = float(gate_art["threshold"])
                        gate_status = "legacy"
                except Exception as e:
                    gate_status = f"unreadable:{type(e).__name__}"
            load_mem = OWN_SESSION_MEM if OWN_SESSION_MEM.exists() else OWN_MEM
            ob = OwnBrain(cortex, memory_path=load_mem, semantic_path=OWN_SEM,
                          gate_threshold=gate_thr, gate_feature=gate_feat,
                          gate_thresholds_by_len=gate_by_len,
                          exact_memory_path=(None if load_mem == OWN_SESSION_MEM
                                             else (OWN_EXACT if OWN_EXACT.exists() else None)),
                          span_memory_path=(OWN_SPAN if (OWN_SPAN is not None and OWN_SPAN.exists())
                                            else None),
                          allow_protected_write=False)
            if gate_schema == "gate_v2" and gate_art is not None:
                try:
                    from gate_v2 import validate_gate_artifact
                    from live import store_content_sha256
                    v = validate_gate_artifact(
                        gate_art, store_content_sha256=store_content_sha256(ob.memory),
                        key_mode=ob.memory.key_mode, sdr_k=int(ob.memory.sdr_k),
                        dim=int(ob.memory.dim), strict=False)
                    gate_status = (str(gate_art.get("budget_status", "provisional"))
                                   if v.get("valid") else f"stale:{';'.join(v.get('problems', []))[:120]}")
                except Exception as e:
                    gate_status = f"invalid:{type(e).__name__}"
            elif gate_schema == "v1_legacy":
                try:
                    from provenance import check_gate_artifact
                    chk = check_gate_artifact(OWN_GATE, load_mem, mem=ob.memory)
                    gate_status = "legacy:" + ("stale" if chk.get("stale") else "ok")
                except Exception:
                    gate_status = "legacy:unchecked"
            ob.gate_feature_loaded = gate_feat
            ob.gate_artifact_schema = gate_schema
            ob.gate_artifact_status = gate_status
            ob.gate_artifact_file = str(OWN_GATE)
            if load_mem == OWN_MEM and ob.memory.max_items != OWN_MAX_ITEMS:
                # Separate writable session copy: benchmark object/file stays
                # untouched with its saved cap; only the copy grows in RAM and
                # will be persisted under cortex_v2/user_memory/ on a dirty save.
                from live import EpisodicMemory as _EM
                def _copy_mem(src):
                    if src is None:
                        return None
                    dst = _EM(src.dim, src.device, max_items=OWN_MAX_ITEMS,
                              key_mode=src.key_mode, sdr_k=src.sdr_k, overflow=src.overflow)
                    dst.keys = src.keys.clone(); dst.vals = src.vals.clone()
                    dst.surprises = src.surprises.clone(); dst.doc_ids = src.doc_ids.clone()
                    dst.meta = dict(src.meta)
                    dst.cap_saved = src.max_items
                    dst.cap_origin = "session"
                    return dst
                ob.memory = _copy_mem(ob.memory)
                ob.exact_memory = _copy_mem(ob.exact_memory)
                ob.memory_path = OWN_SESSION_MEM
                ob.exact_memory_path = (str(OWN_SESSION_MEM) + ".exact.pt"
                                        if ob.exact_memory is not None else None)
                ob.loaded_from_disk = False
                ob.manifest = None
                ob.manifest_trusted = True
                ob.channel_status = {"gist": f"session:{len(ob.memory)}",
                                     "exact": (f"session:{len(ob.exact_memory)}"
                                               if ob.exact_memory is not None else "none"),
                                     "span": (ob.channel_status.get("span") or "none"),
                                     "manifest": "none"}
            if ConfidenceMonitor is not None and OWN_CONF.exists():
                try:
                    own_mon = ConfidenceMonitor.load(OWN_CONF)
                except Exception:
                    own_mon = None
            ensure_wm(ob)
            # Metal stack bridge: learned router + biology->metal readout gate
            try:
                from metal_stack import MetalRouter
                _rp = Path("runs/metal_16k/router.pt")
                if _rp.exists():
                    ob.metal_router = MetalRouter.load(_rp)
            except Exception:
                pass
            try:
                from bridge_readout import BridgeGate
                _bp = Path("runs/metal_16k/bridge_gate.pt")
                if _bp.exists():
                    ob.bridge_gate = BridgeGate.load(_bp)
            except Exception:
                ob.bridge_gate = None
        return ob

    def ensure_task_brain():
        nonlocal task_brain, task_error, task_load_failed
        if task_brain is None and not task_load_failed and OWN_TASK_LORA.exists():
            try:
                oc = getattr(ob, "cortex", None) if ob is not None else None
                if oc is not None and hasattr(oc, "adapters") and "task" in oc.adapters:
                    # Single-bank path: share the main cortex's task expert (no second backbone)
                    from cortex_v2 import OwnBrain
                    task_brain = OwnBrain(oc, memory_path=None, max_items=OWN_MAX_ITEMS,
                                          gate_feature="top1_mean")
                else:
                    from cortex_v2 import OwnCortex, OwnBrain
                    tc = OwnCortex(OWN_CKPT, lora_path=OWN_TASK_LORA, auto_lora=False)
                    if not tc.lora_loaded:
                        raise RuntimeError(tc.lora_error or "task LoRA did not load")
                    task_brain = OwnBrain(tc, memory_path=None, max_items=OWN_MAX_ITEMS,
                                          gate_feature="top1_mean")
            except Exception as e:
                task_error = f"{type(e).__name__}: {e}"
                task_brain = None
                task_load_failed = True
                print(f"  [own task] adapter load failed (not retrying): {task_error}")
        return task_brain

    life.affect = Affect.load()
    if Path("affect_state.json").exists():
        print(f"[affect] restored from affect_state.json (mood {life.affect.mood()} "
              f"valence {life.affect.valence:+.2f} arousal {life.affect.arousal:.2f})")
    conf_monitor = None
    if ConfidenceMonitor is not None and CONFIDENCE_MODEL.exists():
        try:
            conf_monitor = ConfidenceMonitor.load(CONFIDENCE_MODEL)
            print(f"[confidence] self-monitor loaded: threshold {conf_monitor.threshold:.2f} "
                  f"(P(top-1 correct | entropy/margin/memory support))")
        except Exception as e:
            print(f"[confidence] could not load {CONFIDENCE_MODEL}: {e}")
    drive_to_emotion = get_drive_to_emotion()
    modifiers = get_emotion_modifiers()
    brain = life.brain

    print("\n=== BioBrain chatbot ===")
    if own_active:
        print(f"[own] own BPE cortex ACTIVE: {OWN_CKPT} + {OWN_MEM} [{OWN_MODEL_TAG}] "
              f"(normal chat & /ask use it; /own off for hippocampus+Broca)")
        print(f"[own] memory store: {OWN_MEM.name} | gate: {OWN_GATE.name} | "
              f"span: {OWN_SPAN.name if OWN_SPAN else 'none'} | "
              f"task adapter: {'available (auto-route on)' if OWN_TASK_LORA.exists() else 'missing'}")
    elif OWN_CKPT.exists() and OWN_MEM.exists():
        print("[own] own BPE cortex ready but inactive (use /own on; /own status for details)")
    else:
        print("[own] own BPE cortex not available (train + migrate_cortex.py; /cortex = GPT-2)")
    print("Chat freely. /help for commands.\n")

    force_emotion = None
    last_word = None

    while True:
        try:
            raw = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not raw:
            continue
        low = raw.lower()
        if low in {"exit", "quit", "/exit", "/quit"}:
            break
        if low == "/help":
            print(HELP)
            continue
        if low == "/stats":
            st = life.status()
            print(f"[hippocampus] w1={st['edges_w1']} w2={st['edges_w2']} | "
                  f"buffer={st['buffer']} | {st['stats']}")
            print(f"[drives] {st['drives']}")
            print(f"[affect] {life.affect.state()}")
            print(f"[speech] vocab={len(w2i)} concepts={len(concept_map)}")
            print(f"[episodic] episodes={ep.episodes()} loaded_from_disk={ep.loaded_from_disk}")
            if pc is not None:
                print(f"[pretrained] {pc.model_name} episodes={pc.episodes} "
                      f"loaded_from_disk={pc.loaded_from_disk} store={pc.checkpoint}")
            else:
                print("[pretrained] GPT-2 cortex not loaded (use /cortex ... or /mind)")
            if ob is not None:
                exact_txt = (f" | exact={len(ob.exact_memory)} ({Path(ob.exact_memory_path).name})"
                             if ob.exact_memory is not None else "")
                print(f"[own] {ob.cortex.name} params={ob.cortex.model.num_params()/1e6:.2f}M "
                      f"episodes={ob.episodes} docs={len(ob.docs)} active={own_active} "
                      f"store={ob.memory_path}{exact_txt}")
            else:
                print(f"[own] not loaded | active={own_active} | "
                      f"ckpt={'ok' if OWN_CKPT.exists() else 'missing'} "
                      f"store={'ok' if OWN_MEM.exists() else 'missing'} (use /own ...)")
            if conf_monitor is not None:
                st_c = conf_monitor.state()
                print(f"[confidence] monitor loaded (threshold {st_c['threshold']}, "
                      f"features {len(st_c['features'])})")
            continue
        if low == "/save":
            life.save()
            ep_saved = ep.save()
            life.affect.save()
            mind_saved = None
            if hasattr(life, "mind"):
                try:
                    mind_saved = life.mind.save()
                except Exception as e:
                    print(f"  [mind] state save failed: {e}")
            pc_saved = None
            if pc is not None and pc.brain is not None:
                try:
                    pc_saved = pc.save()
                except Exception as e:
                    print(f"  [cortex] episodic store save failed: {e}")
            own_saved = None
            if (ob is not None and ob.episodes > 0 and getattr(ob, "dirty", False)):
                try:
                    own_saved = ob.save(OWN_SESSION_MEM)
                    invalidate_quote_index()
                except Exception as e:
                    print(f"  [own] session store save failed: {e}")
            print("[saved]" + (f" + episodic store ({ep.episodes()} episodes)" if ep_saved else "")
                  + " + affect -> affect_state.json"
                  + (f" + mind -> {mind_saved}" if mind_saved else "")
                  + (f" + cortex -> {pc_saved}" if pc_saved else "")
                  + (f" + own store -> {own_saved}" if own_saved else ""))
            continue
        if low in {"/reload", "/load"}:
            print("[reloaded]" if life.load() else "[no checkpoint]")
            continue
        if low == "/sleep":
            r = life.consolidate()
            life.save()
            saved = ep.save()
            print(f"[sleep] replayed={r['replayed']} grown={r['grown']} "
                  f"pruned={r['pruned']} probe {r['probe_before']} -> {r['probe_after']} "
                  f"accepted={r['accepted']}"
                  + (f" | episodic store saved ({ep.episodes()} episodes)" if saved else ""))
            continue
        if low == "/read" or low.startswith("/read "):
            arg = raw.split(None, 1)[1].strip() if len(raw.split(None, 1)) > 1 else ""
            if not arg:
                print("  [usage] /read <book index N | path/to/text.txt> [max_tokens]")
                continue
            max_tok, target = 4000, arg
            parts = arg.rsplit(None, 1)
            if len(parts) == 2 and parts[1].isdigit():
                target, max_tok = parts[0].strip(), int(parts[1])
            t0 = time.time()
            if target.isdigit():
                from live import parse_books as live_books
                books = live_books()
                idx = int(target)
                if not (0 <= idx < len(books)):
                    print(f"  [read] book index must be 0..{len(books) - 1}")
                    continue
                sents = books[idx]
                source = f"corpus_big book {idx}"
            elif Path(target).exists():
                sents = word_sents(Path(target).read_text(encoding="utf-8", errors="ignore"))
                source = f"file {target}"
            else:
                print(f"  [read] no such book index or file: {target}")
                continue
            total_words = sum(len(s) for s in sents)
            try:
                res = ep.read(sents, max_tokens=max_tok)
            except OverflowError as e:
                print(f"  [read] store capacity reached: {e}")
                continue
            if res["n"] == 0:
                print(f"  [read] {source}: nothing readable (no in-vocab sentences)")
                continue
            kept_pct = 100.0 * res["tokens"] / max(res.get("raw_words", total_words), 1)
            print(f"  [read] {source}: {res['sents']} sents / {res['tokens']} in-vocab tokens "
                  f"({kept_pct:.0f}% of words known to the cortex) -> episodic memory "
                  f"{res['episodes']} episodes")
            print(f"  [read] while reading: base {res['ok_base'] / res['n'] * 100:.1f}% -> "
                  f"with memory {res['ok_mem'] / res['n'] * 100:.1f}% | mean surprise "
                  f"{res['surprise_sum'] / res['n']:.3f} | {time.time() - t0:.1f}s")
            print(f"  [read] saved -> {ep.checkpoint} | then try: /recall <a few words from it>")
            continue
        if low == "/recall" or low.startswith("/recall "):
            arg = raw.split(None, 1)[1].strip() if len(raw.split(None, 1)) > 1 else ""
            cue = re.findall(r"[a-z']+", arg.lower())
            if not cue:
                print("  [usage] /recall <cue words from text you read>")
                continue
            words, sims = ep.recall(cue, steps=24)
            if words:
                print(f"  [recall] {' '.join(cue)} -> ... {' '.join(words)}")
                print(f"  [recall] {len(words)} words recalled verbatim (mean sim "
                      f"{sum(sims) / len(sims):.3f}, episodes={ep.episodes()})")
                last_word = words[-1]
            else:
                print(f"  [recall] no verbatim memory for that cue (episodes={ep.episodes()})")
            continue
        if low == "/cortex" or low.startswith("/cortex "):
            parts = raw.split(None, 2)
            sub = parts[1].lower() if len(parts) > 1 else ""
            rest = parts[2].strip() if len(parts) > 2 else ""
            try:
                if pc is None:
                    from pretrained_brain import PersistentPretrainedBrain
                    pc = PersistentPretrainedBrain(checkpoint=PRETRAINED_CKPT)
                if sub in ("", "status"):
                    b = pc.ensure()
                    c = b.cortex
                    print(f"  [cortex] {c.model_name} pretrained (d={c.d}, V={c.V}, ctx={c.max_ctx}) "
                          f"| episodes={pc.episodes} loaded_from_disk={pc.loaded_from_disk} "
                          f"| lora_loaded={pc.lora_loaded} | docs={len(pc.docs)} | store={pc.checkpoint}")
                elif sub == "read":
                    if not rest:
                        print("  [usage] /cortex read <book index N | path/to/text.txt> [max_tokens]")
                        continue
                    toks = rest.split()
                    target = toks[0]
                    max_tok = int(toks[1]) if len(toks) > 1 and toks[1].isdigit() else 3000
                    if target.isdigit():
                        from pretrained_brain import raw_documents
                        docs = raw_documents()
                        idx = int(target)
                        if not (0 <= idx < len(docs)):
                            print(f"  [cortex] book index out of range (0..{len(docs) - 1})")
                            continue
                        text = docs[idx]
                    else:
                        p = Path(target)
                        if not p.exists():
                            print(f"  [cortex] file not found: {target}")
                            continue
                        text = p.read_text(encoding="utf-8", errors="ignore")
                    print(f"  [cortex] reading up to {max_tok} GPT-2 tokens ...")
                    rr = pc.read_text(text, max_tokens=max_tok)
                    print(f"  [cortex] read {rr['n']} tokens -> episodes {rr['episodes_before']} -> "
                          f"{rr['episodes_after']} | base top1 {rr['base_top1']*100:.1f}% "
                          f"nll {rr['base_nll']:.3f} | mean surprise {rr['mean_surprise']:.3f}")
                    print("  [cortex] try: /cortex recall <cue words from it> | /cortex gen <prompt>")
                elif sub == "recall":
                    if not rest:
                        print("  [usage] /cortex recall <cue words from text it read>")
                        continue
                    txt, sims = pc.recall_text(rest, tokens=20)
                    if txt and sims:
                        print(f"  [cortex recall] {rest} -> {txt[:300]}")
                        print(f"  [cortex recall] {len(sims)} tokens, mean sim "
                              f"{sum(sims) / len(sims):.3f}, min {min(sims):.3f} "
                              f"(episodes={pc.episodes})")
                    else:
                        print("  [cortex recall] no memory yet — use /cortex read <N|path> first")
                elif sub == "gen":
                    pc.ensure()
                    prompt = rest if rest else (last_word or "the")
                    txt = pc.generate_text(prompt, tokens=32, temperature=0.8, top_k=40,
                                           use_memory=(pc.episodes > 0), alpha=0.2)
                    print(f"  [cortex gen] {prompt} {txt}")
                    last_word = prompt.split()[-1] if prompt.split() else last_word
                elif sub == "sleep":
                    steps = int(rest) if rest.isdigit() else 60
                    pc.ensure()
                    print(f"  [cortex sleep] training LoRA adapters for {steps} steps on the last read doc ...")
                    res = pc.sleep_lora(steps=steps)
                    if not res.get("ok"):
                        print(f"  [cortex sleep] skipped: {res.get('reason')}")
                    else:
                        print(f"  [cortex sleep] doc {res['doc_id']} "
                              f"({str(res.get('doc_title') or '')[:60]}) | steps {res['steps']} "
                              f"| LoRA params {res['lora_params']} | loss "
                              f"{res['loss_first']:.3f} -> {res['loss_last']:.3f}")
                        old_s = ("old-val nll %.4f -> %.4f (d %+.4f)" % (
                            res["before_old"]["nll"], res["after_old"]["nll"], res["d_old_nll"])
                            if res.get("before_old") else "old-val n/a")
                        print(f"  [cortex sleep] new-val nll {res['before_new']['nll']:.4f} -> "
                              f"{res['after_new']['nll']:.4f} (d {res['d_new_nll']:+.4f}) | {old_s}")
                        if res["accepted"]:
                            print(f"  [cortex sleep] accepted; adapters saved -> {res['saved']}")
                        else:
                            print("  [cortex sleep] rolled back (retention guard)")
                else:
                    print("  [usage] /cortex [status | read <N|path> [max_tokens] | "
                          "recall <cue> | gen <prompt> | sleep [steps]]")
            except Exception as e:
                print(f"  [cortex] error: {type(e).__name__}: {e}")
            continue
        if low == "/own" or low.startswith("/own "):
            parts = raw.split(None, 2)
            sub = parts[1].lower() if len(parts) > 1 else ""
            rest = parts[2].strip() if len(parts) > 2 else ""
            try:
                if sub in ("", "status"):
                    b = ensure_own()
                    c = b.cortex
                    try:
                        from sleep_cortex import lora_modules
                        lparams = sum(m.A.numel() + m.B.numel() for _, _, m in lora_modules(c.model))
                    except Exception:
                        lparams = 0
                    base_params = c.model.num_params() - lparams
                    print(f"  [own] {c.name} params {base_params/1e6:.2f}M"
                          f"{' + LoRA ' + str(lparams) if lparams else ''} | d={c.d} "
                          f"V={c.V} ctx={c.ctx} tokenizer {c.tok_path.name} | active={own_active}")
                    cap_txt = "unbounded" if b.memory.max_items is None else str(b.memory.max_items)
                    _persist = ('persisted' if b.memory_path and Path(b.memory_path).exists()
                                else ('session-copy' if b.memory_path else 'session-only'))
                    print(f"  [own] episodes={b.episodes} docs={len(b.docs)} cap={cap_txt} "
                          f"origin={getattr(b.memory, 'cap_origin', '?')} | alpha={b.alpha} "
                          f"k={b.k} temp={b.temp} key={b.memory.key_mode} sdr_k={b.memory.sdr_k} | "
                          f"store={b.memory_path} ({_persist})")
                    if b.exact_memory is not None:
                        ecap = "unbounded" if b.exact_memory.max_items is None else str(b.exact_memory.max_items)
                        print(f"  [own] exact/verbatim channel: {len(b.exact_memory)} episodes cap={ecap} | "
                              f"store={b.exact_memory_path} | exact_thresh={b.exact_sim_thresh} "
                              f"overlap_min={b.exact_overlap_min}")
                    else:
                        print(f"  [own] exact/verbatim channel: {b.channel_status.get('exact')} "
                              f"(none configured / not loaded)")
                    print(f"  [own] channels: {b.channel_status} | manifest={b.channel_status.get('manifest')}"
                          + (f" | store_stale={b.store_stale()}" if hasattr(b, "store_stale") else ""))
                    if b.load_warnings:
                        print(f"  [own] warnings: {b.load_warnings}")
                    print(f"  [own] semantic bridge: "
                          f"{'loaded (V=%d, k=%d)' % (b.bridge.V, b.bridge.k) if b.bridge is not None else 'not loaded'}"
                          f" | calibrated confidence: {'loaded' if own_mon is not None else 'none'}"
                          f" | gate: feature={b.gate_feature} threshold={b.gate_threshold} "
                          f"artifact={getattr(b, 'gate_artifact_schema', 'none')}/{getattr(b, 'gate_artifact_status', '?')} "
                          f"policy={'length_conditioned' if getattr(b, 'gate_thresholds_by_len', None) else 'global'} "
                          f"(window=last min(64,T) prompt, frozen per call)")
                    if c.lora_loaded:
                        print(f"  [own] lora: loaded ({c.lora_path}; {c.lora_meta.get('mode', '?')})")
                    else:
                        print("  [own] lora: none"
                              + (f" (error: {c.lora_error})" if c.lora_error else ""))
                    print(f"  [own] task adapter: {OWN_TASK_LORA} | exists={OWN_TASK_LORA.exists()} | "
                          f"auto={task_auto} | loaded={task_brain is not None}"
                          + (f" | error={task_error}" if task_error else ""))
                    print(f"  [own] span channel: status={b.channel_status.get('span', 'none')} "
                          f"| enabled={own_span_on and b.span_memory is not None} "
                          f"| min_suffix={getattr(b, 'span_min_suffix', None)}")
                    wm_sents = len(wm_buffer.archive) if wm_buffer is not None else 0
                    wm_toks = wm_buffer.ingested_tokens if wm_buffer is not None else 0
                    wm_st = wm_buffer.state() if wm_buffer is not None else {}
                    wm_neuro = wm_st.get("neuromod") or {}
                    print(f"  [own] working memory: enabled={own_wm_on} | sentences={wm_sents} "
                          f"| tokens={wm_toks} | budget={getattr(wm_buffer, 'budget_tokens', 56)} "
                          f"| max_notes={getattr(wm_buffer, 'max_notes', 3)} | policy=bm25 "
                          f"| feedback={wm_st.get('feedback_events', 0)} "
                          f"| eff_cutoff={wm_st.get('effective_cutoff')} "
                          f"| eff_notes={wm_st.get('effective_max_notes')} "
                          f"| eff_dopamine={wm_neuro.get('effective_dopamine')} "
                          f"| cortisol={wm_neuro.get('cortisol')}")
                    print(f"  [own] metal: bank={getattr(b.cortex, 'name', '?')} "
                          f"experts={getattr(b.cortex, 'adapters', [])} active={getattr(b.cortex, 'active_expert', '?')} "
                          f"| router={'loaded' if getattr(b, 'metal_router', None) is not None else 'none'} "
                          f"| bridge={'loaded' if getattr(b, 'bridge_gate', None) is not None else 'none'}")
                    print(f"  [own] chat mode: {chat_mode} (honest = quote/task or abstain; raw = free continuation)")
                elif sub == "on":
                    b = ensure_own()
                    own_active = True
                    print(f"  [own] active -> normal chat & /ask use {b.cortex.name}; "
                          f"/own off restores hippocampus+Broca / GPT-2")
                elif sub == "off":
                    own_active = False
                    print("  [own] inactive -> hippocampus+Broca chat and GPT-2 /ask")
                elif sub == "read":
                    if not rest:
                        print("  [usage] /own read <book index N (0..15) | path/to/text.txt> [max_tokens]")
                        continue
                    toks = rest.split()
                    target = toks[0]
                    max_tok = int(toks[1]) if len(toks) > 1 and toks[1].isdigit() else 3000
                    b = ensure_own()
                    if target.isdigit():
                        files = sorted(OWN_STREAM_DIR.glob("*.txt"))
                        idx = int(target)
                        if not (0 <= idx < len(files)):
                            print(f"  [own] book index out of range (0..{len(files) - 1})")
                            continue
                        p = files[idx]
                        bid = p.stem.replace("pg", "")
                        title = p.stem
                        try:
                            meta = json.loads(Path("corpus_v2/meta.json").read_text(encoding="utf-8"))
                            title = {str(x["id"]): x.get("title") for x in meta.get("books", [])}.get(bid, title)
                        except Exception:
                            pass
                        prov = {"source": "corpus_v2", "id": bid, "title": title,
                                "url": f"https://www.gutenberg.org/ebooks/{bid}",
                                "license": "public domain (Project Gutenberg)"}
                        text = p.read_text(encoding="utf-8", errors="ignore")
                    else:
                        p = Path(target)
                        if not p.exists():
                            print(f"  [own] file not found: {target}")
                            continue
                        text = p.read_text(encoding="utf-8", errors="ignore")
                        prov = {"source": "file", "title": p.name, "path": str(p)}
                    before = b.episodes
                    print(f"  [own] reading up to {max_tok} BPE tokens ...")
                    rr = b.read_text(text, max_tokens=max_tok, provenance=prov)
                    print(f"  [own] read {rr['n']} tokens -> episodes {before} -> {b.episodes} | "
                          f"base top1 {rr['base_top1']*100:.1f}% nll {rr['base_nll']:.3f} | "
                          f"mean surprise {rr['mean_surprise']:.3f}")
                    saved = b.save(OWN_SESSION_MEM)
                    invalidate_quote_index()
                    if own_wm_on:
                        wm_observe(b.cortex.decode(b.cortex.encode(text)[:max_tok]))
                    print(f"  [own] saved -> {saved} (session store; benchmark stores read-only) | try: /own recall <cue> | /own ask <question>")
                elif sub == "recall":
                    if not rest:
                        print("  [usage] /own recall <cue words from text it read>")
                        continue
                    b = ensure_own()
                    txt, sims = b.recall_text(rest, tokens=20)
                    if txt and sims:
                        print(f"  [own recall] {rest} -> {txt[:300]}")
                        print(f"  [own recall] {len(sims)} tokens, mean sim "
                              f"{sum(sims) / len(sims):.3f}, min {min(sims):.3f} "
                              f"(episodes={b.episodes}, mode={getattr(b, 'last_recall_mode', 'gist')}, "
                              f"exact_steps={getattr(b, 'last_recall_used_exact', 0)}, "
                              f"fallback_steps={getattr(b, 'last_recall_fallback', 0)})")
                    else:
                        print("  [own recall] no memory yet — use /own read <N|path> first")
                elif sub == "gen":
                    b = ensure_own()
                    prompt = rest if rest else (last_word or "the")
                    wm_note = wm_note_for(prompt)
                    gen_prompt = (f"Memory note: {wm_note}\n{prompt}") if wm_note else prompt
                    txt, b_info = generate_own_bridged(
                        b, gen_prompt, tokens=32, temperature=0.8, top_k=40,
                        use_memory=(b.episodes > 0),
                        use_span=(own_span_on and b.span_memory is not None))
                    print(f"  [own gen] {prompt} {txt}"
                          + (f" | wm note ({len(wm_note.split())}w)" if wm_note else "")
                          + (f" | bridge use={b_info['use']} p={b_info['prob']:.3f} alpha={b_info['alpha']:.3f}"
                             if b_info else ""))
                    wm_observe(prompt); wm_observe(txt)
                    last_word = prompt.split()[-1] if prompt.split() else last_word
                elif sub == "sleep":
                    b = ensure_own()
                    c = b.cortex
                    model = c.model
                    import numpy as np
                    import shutil
                    from sleep_cortex import (add_lora_own, lora_modules, snapshot_lora,
                                              restore_lora, train_lora_own, eval_ids_own,
                                              save_lora_own)
                    toks = rest.split() if rest else []
                    target = toks[0] if toks else "4"
                    steps = int(toks[1]) if len(toks) > 1 and toks[1].isdigit() else 40
                    tag = "4k" if c.V == 4096 else "8k" if c.V == 8192 else "16k" if c.V == 16384 else "8k"
                    data_dir = Path("corpus_v2") / f"v2_{tag}"
                    if target.isdigit():
                        bins = sorted((data_dir / "stream").glob("*.bin"))
                        idx = int(target)
                        if not (0 <= idx < len(bins)):
                            print(f"  [own sleep] book index out of range (0..{len(bins) - 1})")
                            continue
                        arr = np.memmap(bins[idx], dtype=np.uint16, mode="r")
                        ids = [int(x) for x in arr[:12000]]
                        label = bins[idx].stem
                    else:
                        p = Path(target)
                        if not p.exists():
                            print(f"  [own sleep] file not found: {target}")
                            continue
                        ids = c.encode(p.read_text(encoding="utf-8", errors="ignore"))
                        label = p.name
                    if len(ids) < 1200:
                        print("  [own sleep] text too short (need >=1200 tokens)")
                        continue
                    train_tokens = min(6000, max(500, len(ids) - 1026))
                    train_ids = ids[:train_tokens]
                    tail_ids = ids[train_tokens:train_tokens + 1024]
                    val_arr = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
                    val_ids = [int(x) for x in val_arr[:2048]]
                    replay_ids = [int(x) for x in val_arr[:8192]]
                    if not lora_modules(model):
                        add_lora_own(model, rank=8, alpha=16.0)
                    for _, _, m in lora_modules(model):
                        m.A.requires_grad_(True)
                        m.B.requires_grad_(True)
                    before_new = eval_ids_own(model, tail_ids, device=c.device)
                    before_val = eval_ids_own(model, val_ids, device=c.device)
                    snap = snapshot_lora(model)
                    print(f"  [own sleep] {label}: training {steps} steps on {len(train_ids)} tokens "
                          f"(replay 25% val, lr 1e-4) ...")
                    stats = train_lora_own(model, train_ids, old_ids=replay_ids, steps=steps,
                                           batch=4, ctx=c.ctx, lr=1e-4, old_ratio=0.25,
                                           anchor=1e-3, seed=0, log_every=0)
                    after_new = eval_ids_own(model, tail_ids, device=c.device)
                    after_val = eval_ids_own(model, val_ids, device=c.device)
                    raw_d_new = after_new["nll"] - before_new["nll"]
                    raw_d_val = after_val["nll"] - before_val["nll"]
                    # longer-scale replay for history retention is val; guard as in sleep_cortex
                    accepted = bool(raw_d_new <= -0.01 and raw_d_val <= 0.02)
                    saved = None
                    if accepted:
                        ap = Path(c.lora_path) if c.lora_path else (Path(c.checkpoint_path).parent / "sleep_lora.pt")
                        if ap.exists():
                            try:
                                shutil.copy2(ap, ap.with_name("sleep_lora_prev.pt"))
                            except Exception:
                                pass
                        meta = {"mode": f"chat sleep {label}", "steps": steps, "tag": tag,
                                "book": target, "rank": 8, "alpha": 16.0}
                        saved = save_lora_own(model, ap, meta=meta)
                        c.lora_loaded = True
                        c.lora_path = str(ap)
                        c.lora_meta = meta
                        d_new, d_val = raw_d_new, raw_d_val
                    else:
                        restore_lora(model, snap)
                        after_new, after_val = before_new, before_val
                        d_new = d_val = 0.0
                    for p in model.parameters():
                        p.requires_grad_(False)
                    suffix = f"saved -> {saved}" if saved else ("rejected, rolled back" if not accepted else "accepted")
                    print(f"  [own sleep] new-tail nll {before_new['nll']:.4f} -> "
                          f"{after_new['nll']:.4f} (d {d_new:+.4f}; raw {raw_d_new:+.4f}) "
                          f"top1 {before_new['top1']*100:.1f}% -> {after_new['top1']*100:.1f}% | "
                          f"val nll {before_val['nll']:.4f} -> {after_val['nll']:.4f} "
                          f"(d {d_val:+.4f}; raw {raw_d_val:+.4f}) | accepted={accepted} | {suffix}")
                    if accepted and getattr(b, "store_stale", lambda: False)():
                        print("  [own sleep] WARNING: store/gate fingerprint is now stale after LoRA update; "
                              "re-encode/recalibrate before saving memory")
                elif sub == "ask":
                    if not rest:
                        print("  [usage] /own ask <question about text it has read>")
                        continue
                    b = ensure_own()
                    if detect_task_prompt(rest):
                        tb = ensure_task_brain()
                        if tb is not None:
                            kind = detect_task_prompt(rest)
                            ans, verified, how = run_task_adapter(tb, rest, kind)
                            print(f"  [own ask] routed to task adapter | {how}"
                                  f"{' (verified)' if verified else ' (unverified)'}")
                            print(f"Brain> {ans}")
                            continue
                    qs = find_quotes(b, rest, k=3)
                    if qs and qs[0].get("confident", False):
                        top = qs[0]
                        print(f"  [own ask] extractive answer (no generation) | {top['title']} | "
                              f"score {top['score']} | cov {top['coverage']} | {top['source']} | {top['url']}")
                        print(f"Brain> \"{top['quote']}\"")
                        if len(qs) > 1:
                            print(f"  [own ask] other matches: " + "; ".join(
                                f"{q['title']} ({q['score']})" for q in qs[1:3]))
                    else:
                        print("  [own ask] not enough evidence in memory to answer reliably "
                              "(no confident passage matched).")
                        for q in qs[:2]:
                            print(f"    closest: [{q['title']}] (score {q['score']}) {q['quote'][:180]}")
                        print("  [own ask] try /own quote <keywords> or /own task <arithmetic template>.")
                elif sub == "task":
                    arg = rest.strip()
                    if arg.lower() in ("", "status"):
                        tb = ensure_task_brain()
                        print(f"  [own task] auto={task_auto} | adapter={OWN_TASK_LORA} | "
                              f"exists={OWN_TASK_LORA.exists()} | loaded={tb is not None}"
                              + (f" | error={task_error}" if task_error else ""))
                        if tb is not None:
                            try:
                                from sleep_cortex import lora_modules
                                lp = sum(m.A.numel() + m.B.numel() for _, _, m in lora_modules(tb.cortex.model))
                            except Exception:
                                lp = 0
                            print(f"  [own task] base {tb.cortex.name} + LoRA {lp} params | greedy router")
                    elif arg.lower() == "on":
                        task_auto = True
                        print("  [own task] auto-routing ON (arithmetic/sorting prompts -> task adapter)")
                    elif arg.lower() == "off":
                        task_auto = False
                        print("  [own task] auto-routing OFF")
                    else:
                        tb = ensure_task_brain()
                        if tb is None:
                            print(f"  [own task] task adapter unavailable: {task_error or 'missing ' + str(OWN_TASK_LORA)}")
                            continue
                        kind = detect_task_prompt(arg) or "arith"
                        ans, verified, how = run_task_adapter(tb, arg, kind)
                        print(f"  [own task] adapter={OWN_TASK_LORA.name} | kind={kind} | "
                              f"{how}{' (verified)' if verified else ' (unverified)'}")
                        print(f"Brain> {(arg + ans).strip()}")
                elif sub == "quote":
                    if not rest:
                        print("  [usage] /own quote <keywords or question>")
                        continue
                    b = ensure_own()
                    qs = find_quotes(b, rest, k=3)
                    if not qs:
                        print("  [own quote] no passage in the stored books matched that query.")
                        continue
                    print(f"  [own quote] extractive search (no generation) | {len(qs)} match(es):")
                    for i, q in enumerate(qs, 1):
                        tag = "confident" if q.get("confident") else "low-coverage"
                        print(f"   {i}. [{q['title']} | {q['kind']} | score {q['score']} | "
                              f"cov {q.get('coverage', '?')} | {tag}] {q['source']} · {q['url']}")
                        print(f"      \"{q['quote']}\"")
                elif sub == "wm":
                    arg = rest.strip().lower()
                    b = ensure_own()
                    if arg in ("", "status"):
                        st = wm_buffer.state()
                        neuro = st.get("neuromod") or {}
                        print(f"  [own wm] enabled={own_wm_on} | sentences={st['sentences']} "
                              f"| ingested_tokens={st['ingested_tokens']} "
                              f"| budget={st['budget_tokens']} | max_notes={st['max_notes']} "
                              f"| policy=bm25 | reward_weight={st['reward_weight']} "
                              f"| utility_lr={st['utility_lr']} "
                              f"| feedback_events={st['feedback_events']} "
                              f"| utilities_nonzero={st['utilities_nonzero']} "
                              f"| last_retrieved={st['last_retrieved_orders']}")
                        print(f"  [own wm] neuromod_active={st['neuromod_active']} "
                              f"| effective_cutoff={st['effective_cutoff']} "
                              f"| effective_max_notes={st['effective_max_notes']} "
                              f"| effective_dopamine={neuro.get('effective_dopamine')} "
                              f"| cortisol={neuro.get('cortisol')} "
                              f"| focus_gain={neuro.get('focus_gain')} "
                              f"| reward_trace={neuro.get('reward_trace')}")
                    elif arg in ("on", "off"):
                        own_wm_on = (arg == "on")
                        print(f"  [own wm] -> {'on' if own_wm_on else 'off'}"
                              " (observes chat/read text; injects BM25 + utility notes into /own gen & raw chat)")
                    elif arg in ("clear", "reset"):
                        wm_buffer.reset()
                        print("  [own wm] cleared active buffer + archive")
                    elif arg.startswith("pick"):
                        body = rest[len("pick"):].strip()
                        if "::" not in body:
                            print("  [usage] /own wm pick <query> :: <candidate1> | <candidate2> | ...")
                            continue
                        qpart, cpart = body.split("::", 1)
                        query = qpart.strip()
                        candidates = [c.strip() for c in cpart.split("|") if c.strip()]
                        if not query or len(candidates) < 2:
                            print("  [usage] /own wm pick <query> :: <candidate1> | <candidate2> | ...")
                            continue
                        try:
                            head, mean, std = ensure_pointer_head()
                        except Exception as e:
                            print(f"  [own wm pick] pointer head unavailable: {e}")
                            continue
                        res = wm_buffer.readout(query, candidates, head, mean, std)
                        note_preview = res["note"][:140] + ("..." if len(res["note"]) > 140 else "")
                        print(f"  [own wm pick] query={query!r} | note={note_preview!r}")
                        for c, sc in zip(candidates, res["scores"]):
                            mark = "*" if sc == max(res["scores"]) else " "
                            print(f"    {mark} {c!r}: score={sc:.3f}")
                        print(f"  [own wm pick] -> {res['candidate']} (index {res['index']}, "
                              f"note_orders={[int(r['order']) for r in res.get('selected', [])]})")
                    elif arg.startswith("reward") or arg.startswith("feedback"):
                        toks = rest.split()
                        label = toks[1].lower() if len(toks) > 1 else ""
                        if label in ("good", "positive", "pos", "yes", "right", "1"):
                            reward, accuracy = 1.0, 1.0
                        elif label in ("bad", "negative", "neg", "no", "wrong", "0"):
                            reward, accuracy = -1.0, 0.0
                        else:
                            print("  [usage] /own wm reward good|bad (credits/debits the last retrieved notes)")
                            continue
                        fb = wm_buffer.feedback(reward=reward, accuracy=accuracy)
                        print(f"  [own wm reward] reward={reward:+.1f} accuracy={accuracy:.1f} "
                              f"| credited_orders={fb['updated_orders']} "
                              f"| outcome={fb['outcome']:+.2f} "
                              f"| effective_cutoff={fb['effective_cutoff']} "
                              f"| effective_max_notes={fb['effective_max_notes']} "
                              f"| cortisol={fb['neuromod'].get('cortisol')} "
                              f"| effective_dopamine={fb['neuromod'].get('effective_dopamine')}")
                        if not fb["updated_orders"]:
                            print("  [own wm reward] no retrieved notes credited yet — run /own gen or a raw chat turn first")
                    else:
                        print("  [usage] /own wm [on|off|status|clear|reward good|bad|pick <query> :: <a> | <b> ...]")
                elif sub == "span":
                    arg = rest.strip().lower()
                    b = ensure_own()
                    if arg in ("", "status"):
                        print(f"  [own span] enabled={own_span_on} | channel={b.channel_status.get('span', 'none')} "
                              f"| min_suffix={b.span_min_suffix} | path={b.span_memory_path}")
                    elif arg in ("on", "off"):
                        own_span_on = (arg == "on")
                        print(f"  [own span] -> {'on' if own_span_on else 'off'}")
                    else:
                        print("  [usage] /own span [on|off|status]")
                elif sub == "mode":
                    arg = rest.strip().lower()
                    if arg in ("", "status"):
                        print(f"  [own mode] {chat_mode} (honest = quote/task or abstain; raw = free continuation)")
                    elif arg in ("honest", "raw"):
                        chat_mode = arg
                        print(f"  [own mode] -> {chat_mode}")
                    else:
                        print("  [usage] /own mode [honest|raw]")
                elif sub == "sem":
                    b = ensure_own()
                    if b.bridge is None:
                        print("  [own sem] semantic bridge not loaded")
                        continue
                    toks = rest.split()
                    if not toks or not toks[0].isdigit():
                        print("  [usage] /own sem <token_id> [k]")
                        continue
                    tid = int(toks[0])
                    kk = int(toks[1]) if len(toks) > 1 and toks[1].isdigit() else 5
                    rows = b.bridge.recall(tid, k=kk)
                    desc = ", ".join(f"{i}({b.cortex.decode([i])!r}) {w:.3f}" for i, w in rows[:kk])
                    print(f"  [own sem] token {tid} ({b.cortex.decode([tid])!r}) -> {desc}")
                else:
                    print("  [usage] /own [status|on|off | read <N|path> [max_tokens] | "
                          "recall <cue> | gen <prompt> | ask <question> | quote <query> | "
                          "mode [honest|raw] | wm [on|off|status|clear|reward good|bad|pick <query> :: <a> | <b> ...] | sem <token_id> [k] | "
                          "sleep [N|path] [steps] | task [on|off|status|<prompt>]]")
            except Exception as e:
                print(f"  [own] error: {type(e).__name__}: {e}")
            continue
        if low == "/ask" or low.startswith("/ask "):
            q = raw.split(None, 1)[1].strip() if len(raw.split(None, 1)) > 1 else ""
            if not q:
                print("  [usage] /ask <question about text it has read>")
                continue
            try:
                if own_active:
                    b = ensure_own()
                    res = b.ask(q, tokens=40, alpha=b.alpha, temperature=0.7, monitor=own_mon)
                    print(f"  [ask] cortex: own {b.cortex.name} (episodes={b.episodes})")
                else:
                    if pc is None:
                        from pretrained_brain import PersistentPretrainedBrain
                        pc = PersistentPretrainedBrain(checkpoint=PRETRAINED_CKPT)
                    res = pc.ask(q, tokens=40, alpha=0.2, temperature=0.7)
                    print("  [ask] cortex: GPT-2 pretrained")
                srcs = res.get("sources") or []
                if srcs:
                    print("  [ask] memory sources:")
                    for s in srcs[:3]:
                        yr = f" {s.get('year')}" if s.get("year") else ""
                        print(f"    - {str(s.get('title', '?'))[:88]} | {s.get('source')}{yr} "
                              f"| sim {s.get('best_sim')} | {str(s.get('url', ''))[:90]}")
                else:
                    print("  [ask] no episodic source matched (own: /own read | GPT-2: /cortex read or roam.py --ingest)")
                cf = res.get("confidence") or {}
                line = (f"  [ask] confidence: top1 {cf.get('top1_prob')} P | "
                        f"entropy {cf.get('entropy')} nats | best_source_sim {cf.get('best_source_sim')}")
                if cf.get("memory_gate") is not None:
                    line += f" | gate {cf['memory_gate']}"
                    if not cf.get("used_memory", True):
                        line += " (memory skipped)"
                if cf.get("calibrated_p") is not None:
                    line += f" | calibrated P(correct) {cf['calibrated_p']}"
                print(line)
                print(f"Brain> {res.get('answer', '')}")
            except Exception as e:
                print(f"  [ask] error: {type(e).__name__}: {e}")
            continue
        if low == "/selftalk" or low.startswith("/selftalk "):
            arg = raw.split(None, 1)[1].strip() if len(raw.split(None, 1)) > 1 else ""
            turns, topic = 3, arg
            parts = arg.split(None, 1)
            if parts and parts[0].isdigit():
                turns = max(1, min(8, int(parts[0])))
                topic = parts[1] if len(parts) > 1 else ""
            if not topic:
                topic = last_word or "the things i know"
            try:
                if pc is None:
                    from pretrained_brain import PersistentPretrainedBrain
                    pc = PersistentPretrainedBrain(checkpoint=PRETRAINED_CKPT)
                b = pc.ensure()
                from two_halves import HemisphereBrain, SelfTalkLoop
                hb = HemisphereBrain(cortex=pc.cortex, memory=b.memory, intact=True, bandwidth=16,
                                     affect=life.affect)
                hb.right.docs = pc.docs          # share provenance registry
                res = SelfTalkLoop(hb).run(topic=topic, turns=turns, tokens=30,
                                           temperature=0.75, remember=True)
                print(f"  [selftalk] topic {topic!r} | {turns} exchanges "
                      f"(Right memory/affect <-> Left language)")
                for m in res["transcript"]:
                    print(f"  [{'R' if m['speaker'] == 'R' else 'L'}] {m['text'][:260]}")
                a = res["affect_end"]
                print(f"  [selftalk] affect {res['affect_start']['mood']} -> {a['mood']} "
                      f"(v{a['valence']:+.2f} a{a['arousal']:.2f}) | remembered self-talk "
                      f"docs {res['remembered_doc_ids']}")
                ids = [int(k) for k in pc.docs if str(k).isdigit()]
                pc.next_doc_id = (max(ids) + 1) if ids else 0
                pc.save()
                print(f"  [selftalk] saved -> {pc.checkpoint}")
            except Exception as e:
                print(f"  [selftalk] error: {type(e).__name__}: {e}")
            continue
        if low.startswith("/emotion"):
            tok = low.split()[1] if len(low.split()) > 1 else ""
            if tok in EMOTIONS:
                force_emotion = tok
                print(f"[tone forced: {tok}]")
            else:
                print(f"[usage] /emotion {'|'.join(EMOTIONS)}")
            continue

        m = re.match(r"^(?:/teach|teach)\s+(.+?)\s*(?:=>|->|=)\s*(.+)$", raw, re.I)
        if m:
            x = m.group(1).strip().lower()
            y = m.group(2).strip().lower()
            info = life.observe(x, y, interaction=1.0, force=True)
            print(f"[taught] '{x}' -> '{y}' | surprise {info['surprise']:.2f} | "
                  f"w2 edges {int(brain.w2.mask.sum())} | buffer {len(life.buffer)}")
            last_word = y
            continue

        if low == "/think" or low.startswith("/think "):
            seed = (low.split(None, 1)[1].strip() if low.startswith("/think ") else None)
            if seed is None:
                seed = last_word or random.choice(list(life.vocab))
            if sem is None:
                print("  [neocortex] no word_codes.json — run: python3.13 neocortex.py --build")
                continue
            chain = sem.think(seed, steps=10, drives=life.drives.get_state(),
                              rng=random, temp=0.18 * life.affect.temperature_scale())
            emo = force_emotion or choose_tone(life, drive_to_emotion)
            locked = force_emotion is not None
            force_emotion = None
            sp_c, emo = pick_tone_concept([chain[-1], seed], emo,
                                          concept_map, lock_tone=locked)
            sentence = speak(speech, w2i, i2w, emo, sp_c,
                             scaled_modifiers(life, modifiers))
            print(f"  [thought] " + " -> ".join(chain))
            print(f"  [tone] {emo}  drives={life.drives.get_state()}  "
                  f"mood={life.affect.mood()} temp_scale={life.affect.temperature_scale()}")
            print(f"Brain> {sentence}")
            last_word = chain[-1] if chain else last_word
            continue

        if low == "/mind" or low.startswith("/mind "):
            seed = (low.split(None, 1)[1].strip() if low.startswith("/mind ") else
                    (last_word or "cat"))
            try:
                from mind import Mind, MIND_STATE
                if not hasattr(life, "mind"):
                    cortex_arg = False
                    try:
                        if pc is None:
                            from pretrained_brain import PersistentPretrainedBrain
                            pc = PersistentPretrainedBrain(checkpoint=PRETRAINED_CKPT)
                        cortex_arg = pc.ensure_cortex()
                    except Exception as e:
                        print(f"  [mind] pretrained cortex unavailable ({type(e).__name__}: {e}); "
                              f"using spread/memory only")
                    life.mind = Mind.load(path=MIND_STATE, seed=0, personality="balanced",
                                          cortex=cortex_arg)
                    if getattr(life.mind, "restored_from", None):
                        print(f"  [mind] restored state from {life.mind.restored_from} "
                              f"(ws {len(life.mind.ws)} slots, mood {life.mind.affect.mood()})")
                    if life.mind.cortex is not None:
                        pr = life.mind.cortex_prior
                        print(f"  [mind] cortex {life.mind.cortex.model_name} prior active "
                              f"(covers {len(pr.words)}/{len(life.mind.sem.words)} lexicon words)")
                mnd = life.mind
                chain = mnd.run(seed, steps=10)
                a = mnd.affect.state()
                print("  [mind] " + " -> ".join(chain) if chain else "  [mind] (no known words)")
                print(f"  [mind] mood {a['mood']} valence {a['valence']:+.2f} "
                      f"arousal {a['arousal']:.2f} temp_scale {a['temperature_scale']} | "
                      f"drives {mnd.drives.get_state()} | "
                      f"workspace {[s.key for s in mnd.ws.top(5)]}")
                if chain:
                    last_word = chain[-1]
            except Exception as e:
                print(f"  [mind] error: {e}")
            continue

        if low == "/predict" or low.startswith("/predict "):
            if pred_model is None:
                print("  [predictive cortex] no predict.pt — run: python3.13 predict.py --train")
                continue
            prompt = (low.split(None, 1)[1].strip().split()
                      if low.startswith("/predict ") else
                      (last_word or "the").split())
            words = pred_model.think(prompt, steps=30,
                                     temperature=0.7 * life.affect.temperature_scale(),
                                     top_k=25, rng=random)
            print("  [predictive cortex] " + " ".join(words))
            last_word = words[-1] if words else last_word
            continue

        if low == "/search" or low.startswith("/search "):
            arg = raw.split(None, 1)[1].strip() if len(raw.split(None, 1)) > 1 else ""
            prompt = [w for w in re.findall(r"[a-z']+", arg.lower())]
            try:
                from search import search_next
                live = ep.ensure()
                ids = ep.encode_words(prompt)
                if not ids:
                    print("  [usage] /search <prompt words in the 500-word live vocab>")
                    continue
                sem_s = None
                try:
                    from memory_bridge import MemoryBridge
                    br = MemoryBridge.load_default()
                    sem_s = br.sem if br is not None else None
                except Exception:
                    sem_s = None
                best, ranked = search_next(live, ids, k=5, lam=0.2, sem_store=sem_s,
                                           sem_beta=0.0)
                cand = ", ".join(f"{ep.i2w[i]}({s:.2f})" for i, s, _, _ in ranked)
                bestw = ep.i2w[best]
                print(f"  [search] prompt '{' '.join(prompt)}' -> candidates {cand}")
                print(f"  [search] picked '{bestw}' (bounded one-step lookahead, lam 0.2)")
                emo = force_emotion or choose_tone(life, drive_to_emotion)
                locked = force_emotion is not None
                force_emotion = None
                sp_c, emo = pick_tone_concept([bestw], emo, concept_map, lock_tone=locked)
                sentence = speak(speech, w2i, i2w, emo, sp_c,
                                 scaled_modifiers(life, modifiers))
                print(f"  [tone] {emo}  [broca] concept={sp_c or '-'}")
                print(f"Brain> {sentence}")
                last_word = bestw
            except Exception as e:
                print(f"  [search] error: {e}")
            continue

        if low == "/dream" or low.startswith("/dream "):
            seed = (low.split(None, 1)[1].strip() if low.startswith("/dream ") else None)
            if seed is None:
                seed = last_word or random.choice(list(life.vocab))
            chain = [seed]
            cur = seed
            for _ in range(6):
                stim = word_to_stimulus(cur)
                brain.hidden_layer.reset_state()
                acc = torch.zeros(brain.hidden_size)
                for _ in range(STEPS):
                    acc += brain.hidden_layer(brain.w1(stim))
                acc = acc + torch.randn_like(acc) * 0.3
                h = k_wta(acc, k=K_HIDDEN)
                o = torch.relu(brain.w2(h))
                nxt = decode_activity(o, life.vocab)
                chain.append(nxt)
                cur = nxt
                if nxt == "unknown":
                    break
            emo = force_emotion or choose_tone(life, drive_to_emotion)
            locked = force_emotion is not None
            force_emotion = None
            sp_c, emo = pick_tone_concept([chain[-1], seed], emo, concept_map,
                                          lock_tone=locked)
            sentence = speak(speech, w2i, i2w, emo, sp_c,
                             scaled_modifiers(life, modifiers))
            print(f"  [dream] " + " -> ".join(chain))
            print(f"  [tone] {emo}")
            print(f"Brain> {sentence}")
            last_word = chain[-1] if chain else last_word
            continue

        # ---------------- normal chat turn ----------------
        if own_active:
            try:
                b = ensure_own()
                prompt = raw
                task_kind = detect_task_prompt(prompt) if (task_auto and OWN_TASK_LORA.exists()) else None
                if task_kind:
                    tb = ensure_task_brain()
                    if tb is not None:
                        ans, verified, how = run_task_adapter(tb, prompt, task_kind)
                        print(f"  [own task] {task_kind} -> adapter {OWN_TASK_LORA.name} | "
                              f"{how}{' (verified)' if verified else ' (unverified)'}")
                        print(f"Brain> {(prompt + ans).strip()}")
                        last_word = raw.split()[-1].lower() if raw.split() else last_word
                        continue
                if chat_mode == "honest":
                    if is_question_prompt(prompt):
                        qs = find_quotes(b, prompt, k=3)
                        if qs and qs[0].get("confident", False):
                            top = qs[0]
                            print(f"  [own quote] {top['title']} | score {top['score']} | "
                                  f"cov {top.get('coverage')} | {top['source']} · {top['url']}")
                            print(f"Brain> \"{top['quote']}\"")
                        else:
                            print("  [own] no confident passage matched (honest mode — no free-form answer).")
                            print("Brain> I'm a 34M research model and can't answer that reliably yet. "
                                  "Try /own quote <keywords>, /own task <arithmetic template>, "
                                  "or /own gen <text> for raw continuation.")
                    else:
                        print("  [own] honest mode — raw continuation is disabled for normal chat.")
                        print("Brain> I'm a small research model: I can verify arithmetic templates "
                              "(/own task), search stored books (/own quote <query>), "
                              "or continue text (/own gen <prompt>).")
                    last_word = raw.split()[-1].lower() if raw.split() else last_word
                    continue
                wm_note = wm_note_for(prompt)
                gen_prompt = (f"Memory note: {wm_note}\n{prompt}") if wm_note else prompt
                txt, b_info = generate_own_bridged(
                    b, gen_prompt, tokens=48, temperature=0.75, top_k=40,
                    use_memory=(b.episodes > 0),
                    use_span=(own_span_on and b.span_memory is not None),
                    repetition_penalty=1.15)
                print(f"  [own cortex] {b.cortex.name} | episodes={b.episodes} | "
                      f"alpha={b.alpha} (use /own off for hippocampus+Broca)"
                      + (f" | wm note ({len(wm_note.split())}w)" if wm_note else "")
                      + (f" | bridge use={b_info['use']} p={b_info['prob']:.3f}" if b_info else ""))
                print(f"Brain> {(prompt + txt).strip()}")
                wm_observe(prompt)
                wm_observe(txt)
                last_word = raw.split()[-1].lower() if raw.split() else last_word
            except Exception as e:
                print(f"  [own] error: {type(e).__name__}: {e}")
            continue
        concept_in = find_concept(low, life.vocab)
        if concept_in is not None:
            pred, conf, best, _ = life.infer(concept_in)
            life.observe(concept_in, None, interaction=1.0)
            known = True
        else:
            pred, conf, best, _ = life.infer_stimulus(word_to_stimulus(low))
            life.observe(low, None, stimulus=word_to_stimulus(low), interaction=1.0)
            known = False

        # affect: appraisal of this turn (confidence = competence, unknown = novelty)
        life.affect.appraise(surprise=1.0 - float(conf), novelty=0.0 if known else 1.0,
                             accuracy=float(conf), repetition=0.0,
                             drives=life.drives.get_state())

        emotion = force_emotion or choose_tone(life, drive_to_emotion)
        locked = force_emotion is not None
        force_emotion = None

        # Broca gets the word the user actually used when it was trained on it,
        # otherwise the hippocampus's recalled word, otherwise the driving tone.
        sp_concept, emotion = pick_tone_concept(
            [concept_in if known else None, pred], emotion, concept_map,
            lock_tone=locked)

        label = f"'{concept_in}'" if known else f"(new word) '{low}'"
        thr = float(life.cfg["confidence_threshold"])
        # self-monitor / abstention: no memory of the word, unknown readout or a
        # margin below the hippocampus confidence threshold -> "I don't know"
        # instead of asserting a guess.  Confident recalls keep the old flow.
        unsure = (not known) or pred == "unknown" or float(conf) < thr
        tag = "" if conf >= thr else "  (low confidence)"
        if unsure:
            print(f"  [hippocampus] {label} -> (no confident recall)  conf={conf:.2f}{tag}")
            print(f"  [confidence] abstain: margin {conf:.2f} < {thr:.2f} or unknown input")
            print(f"  [drives] {life.drives.get_dominant_drive()}  {life.drives.get_state()}")
            print(f"  [affect] mood={life.affect.mood()} valence={life.affect.valence:+.2f} "
                  f"arousal={life.affect.arousal:.2f} temp_scale={life.affect.temperature_scale()}")
            print("Brain> I don't know. (I'm not sure what that is.)")
            if not known or pred == "unknown":
                print(f"  hint: teach it with  /teach {low} => <answer>")
            last_word = concept_in or low
            continue
        sentence = speak(speech, w2i, i2w, emotion, sp_concept,
                         scaled_modifiers(life, modifiers))

        print(f"  [hippocampus] {label} -> {pred}  conf={conf:.2f}{tag}")
        print(f"  [drives] {life.drives.get_dominant_drive()} -> tone={emotion}  "
              f"{life.drives.get_state()}")
        print(f"  [affect] mood={life.affect.mood()} valence={life.affect.valence:+.2f} "
              f"arousal={life.affect.arousal:.2f} temp_scale={life.affect.temperature_scale()}")
        print(f"  [broca] concept={sp_concept or '-'}")
        print(f"Brain> {sentence}")
        last_word = pred if pred != "unknown" else (concept_in or low)

    life.save()
    ep_saved = ep.save()
    try:
        life.affect.save()
    except Exception:
        pass
    mind_saved = None
    if hasattr(life, "mind"):
        try:
            mind_saved = life.mind.save()
        except Exception:
            pass
    pc_saved = None
    if pc is not None and pc.brain is not None:
        try:
            pc_saved = pc.save()
        except Exception:
            pass
    own_saved = None
    if ob is not None and ob.episodes > 0 and getattr(ob, "dirty", False):
        try:
            own_saved = ob.save(OWN_SESSION_MEM)
        except Exception:
            pass
    print("[saved life state]" + (f" | episodic store: {ep.episodes()} episodes" if ep_saved else "")
          + " | affect" + (f" | mind state -> {mind_saved}" if mind_saved else "")
          + (f" | cortex store -> {pc_saved}" if pc_saved else "")
          + (f" | own store -> {own_saved}" if own_saved else ""))


if __name__ == "__main__":
    main()
