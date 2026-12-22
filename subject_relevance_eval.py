"""subject_relevance_eval.py — learned subject-relevance head + divided attention.

Splits stored docs into fit (26) / calibration (6) / heldout test (8).
Builds contextual hidden-state token rows (subject doc stream = positive;
distractor doc stream = negative) per subject window.  Trains
SubjectRelevanceHead, calibrates a threshold on heldout calibration docs,
tests AUC/precision on heldout docs, plugs the head score into the
hypnagogic daydream/snap controller, and explores divided attention with two
simultaneous subject vectors.
"""
from __future__ import annotations

import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(r"C:\Users\User\OneDrive\Desktop\Experiment")
sys.path.insert(0, str(ROOT))

from span_store import SpanStore
from train_cortex import load_checkpoint
from subject_head import SubjectRelevanceHead, LocalSubjectRelevanceHead
from divided_attention import DividedAttention
from hypnagogic import HypnagogicPivot
from dopamine import DopamineSystem

OUT = ROOT / "council/runs/2026-12-22_root_x10/subject_relevance_eval_results.json"
HEAD_OUT = ROOT / "runs/metal_16k/subject_relevance_head.pt"
SPAN = ROOT / "cortex_v2/span_memory_16k_x10.pt"


def auc_score(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for a in pos:
        for b in neg:
            wins += 1.0 if a > b else (0.5 if a == b else 0.0)
    return wins / (len(pos) * len(neg))


def threshold_metrics(prob, y, thr):
    tp = sum(1 for p, t in zip(prob, y) if p >= thr and t == 1)
    fp = sum(1 for p, t in zip(prob, y) if p >= thr and t == 0)
    fn = sum(1 for p, t in zip(prob, y) if p < thr and t == 1)
    tn = sum(1 for p, t in zip(prob, y) if p < thr and t == 0)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    acc = (tp + tn) / max(len(y), 1)
    bal = 0.5 * (rec + tn / max(tn + fp, 1))
    return {"threshold": round(float(thr), 4), "precision": round(prec, 4),
            "recall": round(rec, 4), "accuracy": round(acc, 4),
            "balanced_accuracy": round(bal, 4), "tp": tp, "fp": fp,
            "fn": fn, "tn": tn}


def collapse(h):
    """h (T,D) -> mean normalized vector (D,) on CPU."""
    hn = F.normalize(h.float().cpu(), dim=-1)
    return F.normalize(hn.mean(0, keepdim=True), dim=-1)[0]


def main():
    t0 = time.time()
    span = SpanStore.load(SPAN)
    rng = random.Random(20261228)
    docs = list(span.doc_ids)
    rng.shuffle(docs)
    fit_docs, calib_docs, test_docs = docs[:26], docs[26:32], docs[32:]
    print(f"[subj] fit={len(fit_docs)} calib={len(calib_docs)} test={len(test_docs)}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(str(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"), device=dev)
    ck.pop("optimizer", None); ck.pop("eval", None); ck.clear(); gc.collect()
    model.eval()

    def doc_states(d, n_subject_windows=1, stream_len=100):
        arr = [int(x) for x in span.tokens[d]]
        out = {"doc": int(d), "h_sub": None, "h_dist": None, "subjects": [], "tokens_sub": [], "tokens_dist": []}
        with torch.inference_mode():
            # subject streams (contextual hidden states from same doc)
            s1 = rng.randrange(0, max(1, len(arr) - stream_len - 5))
            sub_toks = arr[s1:s1 + stream_len]
            out["tokens_sub"] = sub_toks
            hs, _ = model.hidden_logits(sub_toks)
            out["h_sub"] = F.normalize(hs.float().cpu(), dim=-1)
            # distractor stream from another doc
            other = rng.choice([x for x in span.doc_ids if x != d])
            oa = [int(x) for x in span.tokens[other]]
            o0 = rng.randrange(0, max(1, len(oa) - stream_len - 5))
            dist_toks = oa[o0:o0 + stream_len]
            out["tokens_dist"] = dist_toks
            hd, _ = model.hidden_logits(dist_toks)
            out["h_dist"] = F.normalize(hd.float().cpu(), dim=-1)
            # subject windows
            for _ in range(n_subject_windows):
                sw0 = rng.randrange(0, max(1, len(arr) - 40))
                sw = arr[sw0:sw0 + 32]
                hsw, _ = model.hidden_logits(sw)
                out["subjects"].append(collapse(hsw))
        return out

    def rows_from(dd):
        seqs = []
        for s in dd["subjects"]:
            seqs.append((dd["h_sub"], s, torch.ones(len(dd["h_sub"]))))
            seqs.append((dd["h_dist"], s, torch.zeros(len(dd["h_dist"]))))
        return seqs

    fit_data = [doc_states(d, n_subject_windows=2) for d in fit_docs]
    calib_data = [doc_states(d, n_subject_windows=2) for d in calib_docs]
    test_data = [doc_states(d, n_subject_windows=1) for d in test_docs]
    print(f"[subj] states built fit={len(fit_data)} elapsed={time.time()-t0:.1f}s", flush=True)

    fit_seqs = [r for dd in fit_data for r in rows_from(dd)]
    calib_seqs = [r for dd in calib_data for r in rows_from(dd)]
    test_seqs = [r for dd in test_data for r in rows_from(dd)]
    print(f"[subj] seqs fit={len(fit_seqs)} calib={len(calib_seqs)} test={len(test_seqs)}", flush=True)

    head = LocalSubjectRelevanceHead(kernel=16).to(dev)

    def seq_features(seqs):
        F_list, Y_list = [], []
        for h, s, y in seqs:
            F_list.append(head.features(h.to(dev), s.to(dev)).cpu())
            Y_list.append(y.cpu())
        return torch.cat(F_list), torch.cat(Y_list)

    Ff, Yf = seq_features(fit_seqs)
    Fc, Yc = seq_features(calib_seqs)
    Ft, Yt = seq_features(test_seqs)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=1e-3)
    y_calib = Yc.numpy().astype(int).tolist()
    best_cal_auc = -1.0
    best_state = None
    best_step = 0
    for step in range(1, 301):
        idx = torch.randint(0, len(Yf), (512,), generator=torch.Generator().manual_seed(step))
        fb, yb = Ff[idx].to(dev), Yf[idx].to(dev)
        loss = F.binary_cross_entropy_with_logits(head.fc(fb).squeeze(-1), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward(); opt.step()
        if step % 40 == 0:
            with torch.inference_mode():
                pc = torch.sigmoid(head.fc(Fc.to(dev)).squeeze(-1)).cpu().numpy().tolist()
            a = auc_score(pc, y_calib)
            if a > best_cal_auc:
                best_cal_auc, best_step = a, step
                best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
            print(f"[subj] train step {step}/300 loss={loss.item():.4f} calib_auc={a:.4f} "
                  f"best={best_cal_auc:.4f}@{best_step} elapsed={time.time()-t0:.1f}s", flush=True)
    if best_state is not None:
        head.load_state_dict(best_state)

    with torch.inference_mode():
        p_calib = torch.sigmoid(head.fc(Fc.to(dev)).squeeze(-1)).cpu().numpy().tolist()
        p_test = torch.sigmoid(head.fc(Ft.to(dev)).squeeze(-1)).cpu().numpy().tolist()
    y_test = Yt.numpy().astype(int).tolist()
    # calibrate threshold on heldout calib docs by balanced accuracy
    grid = sorted(set(round(x, 3) for x in p_calib))
    best_thr, best_bal = 0.5, -1.0
    for thr in grid[::max(1, len(grid)//200)]:
        m = threshold_metrics(p_calib, y_calib, thr)
        if m["balanced_accuracy"] > best_bal:
            best_bal, best_thr = m["balanced_accuracy"], thr
    head_eval = {
        "train_loss": round(float(loss.item()), 4),
        "best_calib_auc": round(float(best_cal_auc), 4),
        "best_step": best_step,
        "calib_threshold": round(float(best_thr), 4),
        "calib_balanced_accuracy": round(float(best_bal), 4),
        "test_auc": auc_score(p_test, y_test),
        "test_at_threshold": threshold_metrics(p_test, y_test, best_thr),
        "test_acc_at_0.5": threshold_metrics(p_test, y_test, 0.5),
    }
    # cosine baseline
    cos_calib = [(h.numpy() * s.numpy()).sum() / (np.linalg.norm(h.numpy()) * np.linalg.norm(s.numpy()) + 1e-9)
                 for h_seq, s, _ in calib_seqs for h in h_seq]
    cos_test = [(h.numpy() * s.numpy()).sum() / (np.linalg.norm(h.numpy()) * np.linalg.norm(s.numpy()) + 1e-9)
                for h_seq, s, _ in test_seqs for h in h_seq]
    cos_thr, cos_bal = 0.0, -1.0
    for thr in sorted(set(round(x, 3) for x in cos_calib)):
        m = threshold_metrics(cos_calib, y_calib, thr)
        if m["balanced_accuracy"] > cos_bal:
            cos_bal, cos_thr = m["balanced_accuracy"], thr
    cos_eval = {"calib_threshold": round(float(cos_thr), 4), "calib_balanced_accuracy": round(float(cos_bal), 4),
                "test_auc": auc_score(cos_test, y_test),
                "test_at_threshold": threshold_metrics(cos_test, y_test, cos_thr)}
    print("[subj] head", json.dumps(head_eval), flush=True)
    print("[subj] cosine", json.dumps(cos_eval), flush=True)

    # hypnagogic diagnostic using learned head association on heldout docs
    snap_total = snap_hits = dd_steps = total_steps = entries = pivots = 0
    per_doc = []
    for dd in test_data:
        s = dd["subjects"][0]
        # score subject and distractor streams
        with torch.inference_mode():
            psub = head.probability(dd["h_sub"].to(dev), s.to(dev)).cpu().numpy().tolist()
            pdist = head.probability(dd["h_dist"].to(dev), s.to(dev)).cpu().numpy().tolist()
        stream = [(dd["tokens_sub"][i], 1, psub[i], dd["h_sub"][i]) for i in range(len(psub))]
        stream += [(dd["tokens_dist"][i], 0, pdist[i], dd["h_dist"][i]) for i in range(len(pdist))]
        rng.shuffle(stream)
        hp = HypnagogicPivot(s.tolist(), low_focus=0.30, snap_threshold=best_thr,
                             max_daydream=10, daydream_relax=0.55,
                             snap_focus_gain=1.6, min_focus_steps=3)
        dop = DopamineSystem(tonic=0.18, novelty_gain=0.01, reward_gain=0.10)
        prev = None
        ls = lh = ldd = 0
        for tok, is_subj, p, hvec in stream:
            nov = dop.observe_tokens([[prev, tok]]) if prev is not None else 0.0
            dop.observe(novelty=nov)
            rec = hp.step(dop.level(), hvec.tolist(), association=float(p))
            if rec["state"] == "daydream" or rec["entered_daydream"]:
                ldd += 1
            if rec["snap"]:
                ls += 1
                if is_subj:
                    lh += 1
                dop.observe(accuracy=1.0 if is_subj else 0.0)
            prev = tok
        snap_total += ls; snap_hits += lh; dd_steps += ldd; total_steps += len(stream)
        entries += hp.daydreams; pivots += hp.pivots
        per_doc.append({"doc": int(dd["doc"]), "snaps": ls, "snap_hits": lh,
                        "snap_precision": round(lh / max(ls, 1), 4),
                        "daydream_steps": ldd})
    hypno = {
        "snap_threshold": round(float(best_thr), 4),
        "snaps": snap_total, "snap_hits_subject": snap_hits,
        "snap_precision": round(snap_hits / max(snap_total, 1), 4),
        "chance_precision": round(sum(1 for dd in test_data for _ in dd["tokens_sub"]) / max(
            sum(len(dd["tokens_sub"]) + len(dd["tokens_dist"]) for dd in test_data), 1), 4),
        "daydream_frac": round(dd_steps / max(total_steps, 1), 4),
        "daydream_entries": entries, "pivots": pivots, "per_doc": per_doc,
    }
    print("[subj] hypno", json.dumps({k: hypno[k] for k in (
        "snaps", "snap_precision", "chance_precision", "daydream_frac", "daydream_entries")}), flush=True)

    # divided attention: pairs of heldout subjects + background stream
    pairs = [(test_data[i], test_data[(i + 1) % len(test_data)]) for i in range(0, len(test_data), 2)]
    divided = []
    single_correct = divided_correct = total = 0
    for da, db in pairs:
        # background from a third heldout doc's distractor stream
        bg_dd = next(dd for dd in test_data if dd["doc"] not in (da["doc"], db["doc"]))
        K = min(len(da["h_sub"]), len(db["h_sub"]), len(bg_dd["h_dist"]), 60)
        hA = da["h_sub"][:K]; hB = db["h_sub"][:K]; hBG = bg_dd["h_dist"][:K]
        sA, sB = da["subjects"][0], db["subjects"][0]
        divider = DividedAttention(head, [sA, sB], threshold=best_thr, pivot_rate=0.0)
        # divided classification over all 3 streams
        labels = ([0] * K) + ([1] * K) + ([-1] * K)
        H = torch.cat([hA, hB, hBG], dim=0)
        scores = divider.score(H.to(dev)).cpu()  # (3K,2)
        preds = []
        for row in scores:
            j = int(row.argmax()); val = float(row[j])
            preds.append(j if val >= best_thr else -1)
        correct = sum(1 for p, y in zip(preds, labels) if p == y)
        # per-class recall / precision
        def cls_stats(cls):
            tp = sum(1 for p, y in zip(preds, labels) if p == cls and y == cls)
            fp = sum(1 for p, y in zip(preds, labels) if p == cls and y != cls)
            fn = sum(1 for p, y in zip(preds, labels) if p != cls and y == cls)
            return {"recall": round(tp / max(tp + fn, 1), 4), "precision": round(tp / max(tp + fp, 1), 4)}
        # single-subject focused baseline for subject A: A vs background (ignore B)
        with torch.inference_mode():
            pA = head.probability(hA.to(dev), sA.to(dev)).cpu().tolist()
            pBg = head.probability(hBG.to(dev), sA.to(dev)).cpu().tolist()
        single_tp = sum(1 for p in pA if p >= best_thr)
        single_fp = sum(1 for p in pBg if p >= best_thr)
        single_rec = single_tp / max(K, 1)
        single_prec = single_tp / max(single_tp + single_fp, 1)
        divided.append({
            "docs": [int(da["doc"]), int(db["doc"])],
            "n_per_stream": K,
            "three_way_accuracy": round(correct / max(len(labels), 1), 4),
            "subjectA": cls_stats(0), "subjectB": cls_stats(1), "background": cls_stats(-1),
            "single_focus_A": {"recall": round(single_rec, 4), "precision": round(single_prec, 4)},
        })
        divided_correct += correct; total += len(labels)
        single_correct += single_tp + (K - single_fp)
        print(f"[subj] divided pair={da['doc']}/{db['doc']} acc={divided[-1]['three_way_accuracy']} "
              f"A={divided[-1]['subjectA']} B={divided[-1]['subjectB']} singleA={divided[-1]['single_focus_A']}", flush=True)

    res = {
        "n_fit_docs": len(fit_docs), "n_calib_docs": len(calib_docs), "n_test_docs": len(test_docs),
        "head_params": int(sum(p.numel() for p in head.parameters())),
        "head": head_eval, "cosine": cos_eval, "hypnagogic": hypno,
        "divided_attention": {
            "pairs": divided,
            "mean_three_way_accuracy": round(divided_correct / max(total, 1), 4),
            "single_focus_binary_accuracy": round(single_correct / max(2 * total / 3, 1), 4),
        },
        "elapsed_s": round(time.time() - t0, 1), "errors": [],
    }
    HEAD_OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"type": "local", "state_dict": head.state_dict(), "kernel": 16,
                "calibrated_threshold": float(best_thr),
                "test_auc": head_eval["test_auc"]}, HEAD_OUT)
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[subj] final", json.dumps({
        "head_test_auc": head_eval["test_auc"], "head_thr": head_eval["test_at_threshold"],
        "cos_test_auc": cos_eval["test_auc"], "hypno_snap_precision": hypno["snap_precision"],
        "divided_acc": res["divided_attention"]["mean_three_way_accuracy"],
        "single_acc": res["divided_attention"]["single_focus_binary_accuracy"],
        "elapsed_s": res["elapsed_s"]}), flush=True)


if __name__ == "__main__":
    main()
