"""Span-preserving memory pruning experiment.

Same 50% episode budget as surprise-50, but within every 256-key read block
keep the contiguous half-window with highest total surprise (instead of
scattered top-surprise keys).  Builds episodic_memory_16k_span50.pt, compares
contiguous run coverage and sharp multi-token recall + cloze with active store.
"""
import json, os, sys, time, uuid
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from cortex_v2 import OwnCortex, OwnBrain
from compress_memory import eval_on_cloze, calibrate_gate_for
from tasks_v1 import load_tasks

RAW = ROOT / "cortex_v2/episodic_memory_16k_sleepraw.pt"
OUT = ROOT / "cortex_v2/episodic_memory_16k_span50.pt"
KEEP_FRAC = 0.5
BLOCK = 256


def run_stats(positions):
    if positions is None or len(positions) == 0:
        return {"n": 0, "mean_run": 0.0, "max_run": 0, "n_runs": 0,
                "frac_ge8": 0.0, "frac_ge16": 0.0}
    runs, cur, last = [], 1, None
    for p in positions:
        if last is not None and p == last + 1:
            cur += 1
        else:
            if last is not None:
                runs.append(cur)
            cur = 1
        last = p
    if last is not None:
        runs.append(cur)
    total = sum(runs)
    in16 = sum(l for l in runs if l >= 16)
    in8 = sum(l for l in runs if l >= 8)
    return {"n": total, "mean_run": round(float(np.mean(runs)), 2), "max_run": int(max(runs)),
            "n_runs": len(runs), "frac_ge8": round(in8 / max(1, total), 3),
            "frac_ge16": round(in16 / max(1, total), 3)}


def build_span_store(raw_path=None, out_path=None):
    raw_path = Path(raw_path) if raw_path is not None else RAW
    out_path = Path(out_path) if out_path is not None else OUT
    ck = torch.load(raw_path, map_location="cpu", weights_only=False)
    keys, vals, dids, surp = ck["keys"], ck["vals"], ck["doc_ids"], ck["surprises"].float()
    doc_list = sorted(int(d) for d in torch.unique(dids).tolist())
    if not doc_list:
        raise ValueError(f"span build: no doc_ids found in {raw_path}")
    keep = []
    doc_stats = {}
    for d in doc_list:
        idx = np.where(dids.numpy() == d)[0]
        kept_d = []
        blocks = [idx[i:i + BLOCK] for i in range(0, len(idx), BLOCK)]
        for bi, blk in enumerate(blocks):
            w = max(1, int(round(len(blk) * KEEP_FRAC)))
            if w >= len(blk):
                kept_d.extend(blk.tolist()); continue
            s = surp[blk].numpy()
            cs = np.concatenate([[0.0], np.cumsum(s)])
            wins = cs[w:] - cs[:-w]
            start = int(np.argmax(wins))
            kept_d.extend(blk[start:start + w].tolist())
        keep.extend(kept_d)
        # local positions contiguous in original store order
        kept_set = set(int(x) for x in kept_d)
        pos = [k for k in range(len(idx)) if int(idx[k]) in kept_set]
        doc_stats[str(d)] = run_stats(pos)
    if set(int(d) for d in doc_list) != set(int(x) for x in np.unique(dids.numpy())):
        raise AssertionError("span build did not cover every doc_id in the store")
    keep = sorted(keep)
    kt = torch.tensor(keep, dtype=torch.long)
    out = dict(ck)
    for name in ("keys", "vals", "doc_ids", "surprises"):
        out[name] = ck[name][kt]
    if out.get("keys_packed") or "keys_shape" in out:
        out["keys_shape"] = [int(out["keys"].shape[0]), int(out["dim"])]
    out["meta"] = dict(ck.get("meta") or {})
    out["meta"]["pruning"] = "span_window_50"
    out["meta"]["pruning_doc_count"] = len(doc_list)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
    try:
        torch.save(out, tmp)
        os.replace(tmp, out_path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return out, doc_stats


@torch.inference_mode()
def sharp_generate(cortex, brain, prompt_ids, n):
    cur = list(prompt_ids)[-cortex.max_ctx:]
    out = []
    # Freeze the gate once per call on the prompt hidden states (same contract
    # as OwnBrain.generate_text / verifier.prompt_gate).
    h0, _ = cortex.hidden_logits(cur)
    gate_ok, _gate_val = brain.gate_use(h0) if len(brain.memory) > 0 else (False, 0.0)
    for _ in range(n):
        h, logits = cortex.hidden_logits(cur[-cortex.max_ctx:])
        step = logits[-1]
        if len(brain.memory) > 0 and gate_ok:
            pb = torch.softmax(step, dim=-1)
            mp, ex = brain.memory.query_probs(
                h[-1:], cortex.V, k=brain.k, temp=brain.temp,
                exact_thresh=getattr(brain, "exact_sim_thresh", None))
            if bool(ex[0]):
                step = torch.log(mp[0].clamp_min(1e-12))
            else:
                step = torch.log((0.8 * pb + 0.2 * mp[0]).clamp_min(1e-12))
        tok = int(step.argmax())
        out.append(tok); cur.append(tok)
    return out


def recall_test(cortex, brain, stream_files, n_prompts=16, gen=16):
    rng = np.random.default_rng(20261224)
    exact = 0; total = 0; recalls = []
    for fi, sf in enumerate(stream_files):
        arr = np.memmap(sf, dtype=np.uint16, mode="r")
        ids = [int(x) for x in np.array(arr[:min(8000, len(arr))])]
        # choose 4 block starts, prompt lengths random inside block, generate 16
        for _ in range(n_prompts // 4):
            b = int(rng.integers(0, 31))
            start = b * 256
            j = int(rng.integers(1, 256 - gen))  # prefix length within block
            prompt = ids[start:start + j]
            gold = ids[start + j:start + j + gen]
            out = sharp_generate(cortex, brain, prompt, gen)
            acc = sum(a == g for a, g in zip(out, gold)) / gen
            recalls.append(acc); exact += int(out == gold); total += 1
    return {"mean_top1": round(float(np.mean(recalls)), 4), "exact": exact, "n": total}


def main():
    t0 = time.time()
    out, doc_stats = build_span_store()
    print("span50 store:", EVAL_SIZE(out), "eps", out["vals"].numel(), "runs per doc:", doc_stats)
    # run stats for current compressed store (for comparison from previous script output)
    comp = torch.load(ROOT / "cortex_v2/episodic_memory_16k_compressed.pt", map_location="cpu", weights_only=False)
    print("compressed eps", comp["vals"].numel())

    cortex = OwnCortex(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt")
    gate = json.loads((ROOT / "cortex_v2/memory_gate_16k_compressed.json").read_text())["threshold"]
    raw_b = OwnBrain(cortex, memory_path=RAW, gate_threshold=gate, gate_feature="top1_mean")
    comp_b = OwnBrain(cortex, memory_path=ROOT / "cortex_v2/episodic_memory_16k_compressed.pt", gate_threshold=gate, gate_feature="top1_mean")
    span_b = OwnBrain(cortex, memory_path=OUT, gate_threshold=gate, gate_feature="top1_mean")
    files = sorted((ROOT / "corpus_v2/v2_16k/stream").glob("*.bin"))
    res = {"span50_runs": doc_stats, "gate_threshold": gate}
    for name, b in [("surprise50", comp_b), ("span50", span_b), ("raw", raw_b)]:
        rc = recall_test(cortex, b, files, n_prompts=16, gen=16)
        res[f"recall_{name}"] = rc
        print(f"recall {name:10s}: mean_top1 {rc['mean_top1']:.3f} exact {rc['exact']}/{rc['n']}")

    # cloze evaluation with the existing gate threshold
    tasks = [t for t in load_tasks() if t["kind"] == "cloze_mc"]
    for name, b in [("surprise50", comp_b), ("span50", span_b)]:
        ev = eval_on_cloze(cortex, b.memory, tasks, None, gate)
        res[f"cloze_{name}"] = {"gated": round(ev["gated"]["acc"], 4),
                                "gated_mem_books": round(ev["gated"]["acc_mem_books"], 4),
                                "gated_unseen": round(ev["gated"]["acc_unseen"], 4),
                                "used": ev["gated"]["used"]}
        print(f"cloze {name}:", res[f"cloze_{name}"])
    res["seconds"] = round(time.time() - t0, 1)
    (ROOT / "span_prune_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("saved span_prune_results.json", f"{res['seconds']}s")


def EVAL_SIZE(out):
    return f"{OUT.stat().st_size/1e6:.3f} MB" if OUT.exists() else ""


if __name__ == "__main__":
    main()
