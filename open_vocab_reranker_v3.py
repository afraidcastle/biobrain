"""open_vocab_reranker_v3.py — copy-and-verify v2: representation-aware verifier + compute/accuracy Pareto.

Card t_96392e00 (narrowed scope per board comment: B representation-aware verifier, C accuracy-vs-
compute Pareto). Builds on the frozen artifacts of open_vocab_reranker_v2.py (commit 77b6f37, card
t_88f1a7e8): the multi-token candidate pools and 60 surface features under
runs/metal_16k/open_vocab_reranker_v2/ are reused unchanged (candidate generator is NOT rebuilt;
the MC-preserving v2 gate policy is reused as-is for the MC condition).

What is new
-----------
1. Representation-aware scoring from the frozen cortex (no weight/adapter changes):
   - prompt last-layer hidden states H in R^{L x 512} for every train / eval item (cortex forward
     only, cached under runs/metal_16k/open_vocab_reranker_v3/);
   - candidate token embeddings E[token] from the tied input embedding (cortex tok_emb).
2. Tiered verifier family (all < 1M params, train-only data: corpus_v2/v2_16k/train.bin items):
   - surface-only baselines from v2 (logistic 61 params, MLP 3,969 params);
   - repr_linear (~67 params): surface 60 + 6 parameter-free representation scalars
     (cos/dot of candidate mean embedding vs prompt last hidden state, vs attention-pooled prompt
     context h_pool = softmax(H h_last / sqrt d) H, first-token cosine, attention peak, log norm);
   - repr_mlp (~4.4k params): same 66 features through a 64-hidden GELU MLP;
   - crossattn (d_r=32/64/128): candidate tokens as queries, prompt hidden states as keys/values
     (single-head cross-attention over prompt tokens) + a learned attentional prompt-pooling query
     + candidate content projection + cosine interactions + surface-feature encoder -> MLP -> 1.
     ~72k / ~156k / ~352k params (< 1M). Candidate-in-context LM re-scoring logp and kNN/retrieval
     agreement enter through the reused 60 surface features (lm_total_logp/lm_first_logp/lm_cont_*,
     knn_*), so the verifier is representation-aware on top of them.
3. Multi-seed training (3 seeds for the primary cross-attention model), model selection on the
   train-only full-pool gate-cal listwise NLL (same protocol as v2), plus the 3-seed averaged
   scorer as a self-consistency compute point.
4. Evaluation on frozen suite v1 (primary) with the audit stats convention
   (stats_conventions.paired_primary_test: paired book-cluster bootstrap CI + exact McNemar,
   task bootstrap CI, exact cluster sign-flip p, per-book table, Holm within pre-registered
   family), NLL/token + paired bootstrap CI, per-length (1 vs 2-3 token) and frequency-quartile
   splits, multi-token candidate coverage (inherited 8/30, reported separately), and controls:
   shuffled surface features, shuffled candidate representation, wrong-prompt hidden states
   (cross-book H swap), untrained null, wrong-book / LOBO / in-store kNN feature swaps, base LM
   within candidates, oracle ceiling.
5. Accuracy-vs-compute Pareto (scope C): params, candidates scored/item, measured verifier scoring
   seconds/item (GPU + CPU), top-K candidate budget sweep (score only top-K by LM prior), two-stage
   surface->repr top-100 re-scoring point, 3-seed self-consistency, vs base LM and v2 reranker.

Frozen hygiene: suite v1 sha256 verified before/after (immutable); suite v2 task targets are
never read (blind replication stages exist but only run if the pre-registered v1 bar is met);
cortex checkpoint sha verified before/after, no weights changed -> retention dNLL = 0.

Stages (GPU stages stay under the 3-minute laptop cap; caches gitignored under
runs/metal_16k/open_vocab_reranker_v3/):
  python3.13 open_vocab_reranker_v3.py --stage h-train --chunk 0/4
  python3.13 open_vocab_reranker_v3.py --stage h-eval
  python3.13 open_vocab_reranker_v3.py --stage train
  python3.13 open_vocab_reranker_v3.py --stage eval
  # only if the v1 bar is met:
  python3.13 open_vocab_reranker_v3.py --stage h-v2 --chunk 0/2
  python3.13 open_vocab_reranker_v3.py --stage eval-v2
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import general_semantics as gs  # noqa: E402
import open_vocab_reranker as ovr  # noqa: E402
import open_vocab_reranker_v2 as ov2  # noqa: E402
import stats_conventions as sc  # noqa: E402

ART_DIR = ROOT / "runs" / "metal_16k" / "open_vocab_reranker_v3"
V2_ART = ov2.ART_DIR
OUT_PATH = ROOT / "open_vocab_reranker_v3_results.json"
MD_PATH = ROOT / "open_vocab_reranker_v3_results.md"
V2_OUT_PATH = ROOT / "open_vocab_reranker_v3_v2_results.json"
TRAIN_ITEMS_PATH = ov2.TRAIN_ITEMS_PATH
H_TRAIN_PREFIX = "h_train_chunk_"
H_EVAL_OPEN = ART_DIR / "h_eval_open.pt"
H_EVAL_MC = ART_DIR / "h_eval_mc.pt"
H_V2_PREFIX = "h_v2_chunk_"
MODELS_PATH = ART_DIR / "models.pt"
PAREJO = ART_DIR / "pareto.json"

SEED = gs.SEED
V = gs.VOCAB_SIZE
NF_SURF = ov2.NF  # 60
DR_LIST = (32, 64, 128)
PRIMARY_DR = 64
PRIMARY_KIND = "repr_mlp"
PRIMARY_PREFIX = "repr_mlp_s"
PRIMARY_KEY = f"{PRIMARY_PREFIX}{SEED}"
SEEDS = (SEED, SEED + 1, SEED + 2)
EPOCHS_REPR = 60
EPOCHS_CROSS = 24
TRAIN_H_CHUNKS = 4
BATCH_ITEMS = 16
FULL_TRAIN_N = 300
FULL_TRAIN_IDS = ART_DIR / "trainfull_ids.json"
TRAINFULL_PREFIX = "trainfull_shard_"


# ----------------------------------------------------------------- hidden-state extraction
def extract_hidden(cortex, pids, device, batch_size=12, log=print):
    """Prompt last-layer hidden states H [L,512] fp16 per prompt (causal forward, prompt only)."""
    import torch
    model = cortex.model.eval()
    N = len(pids)
    order = sorted(range(N), key=lambda i: len(pids[i]))
    out = {}
    t0 = time.time()
    ctx = int(cortex.ctx)
    with torch.inference_mode():
        for b0 in range(0, N, batch_size):
            idxs = order[b0:b0 + batch_size]
            lens = [min(len(pids[i]), ctx) for i in idxs]
            T = max(lens)
            xb = torch.zeros((len(idxs), T), dtype=torch.long, device=device)
            for r, i in enumerate(idxs):
                xb[r, :lens[r]] = torch.as_tensor(pids[i][-lens[r]:], dtype=torch.long)
            _logits, _loss, h = model(xb)
            h = h.detach().float().cpu()
            for r, i in enumerate(idxs):
                out[int(i)] = h[r, :lens[r]].to(torch.float16).numpy()
            if (b0 // batch_size + 1) % 8 == 0 or b0 + batch_size >= N:
                log(f"[v3] hidden {min(b0 + batch_size, N)}/{N} ({time.time()-t0:.1f}s)", flush=True)
    return out, round(time.time() - t0, 2)


def stage_h_train(args):
    import torch
    ART_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    items, _meta = ov2.load_train_items()
    ci, cn = ov2._parse_chunk(args.chunk)
    n = len(items)
    lo = int(round(ci * n / cn))
    hi = int(round((ci + 1) * n / cn))
    sub = items[lo:hi]
    sha_ck = gs.sha256_file(gs.CHECKPOINT)
    cortex, dev, _ng, _ret, _rs, _piece = ov2.build_model_ctx(args.device)
    pids = [[int(x) for x in it["pid"]] for it in sub]
    hmap, secs = extract_hidden(cortex, pids, dev)
    assert gs.sha256_file(gs.CHECKPOINT) == sha_ck, "cortex checkpoint changed!"
    payload = {
        "meta": {"chunk": ci, "n_chunks": cn, "lo": lo, "hi": hi, "n": len(sub),
                 "cortex_sha256": sha_ck, "d": int(cortex.d), "seconds": secs,
                 "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
        "h": {sub[i]["item_id"]: hmap[i] for i in range(len(sub))},
    }
    out = ART_DIR / f"{H_TRAIN_PREFIX}{ci}.pt"
    torch.save(payload, str(out))
    lens = [v.shape[0] for v in payload["h"].values()]
    print(f"[v3] wrote {out} n={len(sub)} prompt_tokens mean={np.mean(lens):.1f} "
          f"max={np.max(lens)} ({time.time()-t0:.1f}s)", flush=True)


def stage_h_eval(args):
    import torch
    ART_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks, meta = ov2.load_frozen_tasks()
    sha_before = gs.sha256_file(gs.TASKS_PATH)
    ck_before = gs.sha256_file(gs.CHECKPOINT)
    cortex, dev, _ng, _ret, _rs, _piece = ov2.build_model_ctx(args.device)
    out = {}
    for fam, key in (("cloze_open", "open"), ("cloze_mc", "mc")):
        sub = [t for t in tasks if t["family"] == fam]
        pids = [gs.encode(t["prompt"]) for t in sub]
        hmap, secs = extract_hidden(cortex, pids, dev)
        payload = {
            "meta": {"suite": "general_semantics_v1", "family": fam, "n": len(sub),
                     "tasks_sha256": sha_before, "cortex_sha256": ck_before,
                     "d": int(cortex.d), "seconds": secs,
                     "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
            "h": {t["id"]: hmap[j] for j, t in enumerate(sub)},
        }
        path = H_EVAL_OPEN if key == "open" else H_EVAL_MC
        torch.save(payload, str(path))
        lens = [v.shape[0] for v in payload["h"].values()]
        print(f"[v3] wrote {path} n={len(sub)} tokens mean={np.mean(lens):.1f} "
              f"max={np.max(lens)} ({secs}s)", flush=True)
    assert gs.sha256_file(gs.TASKS_PATH) == sha_before, "frozen task file changed!"
    assert gs.sha256_file(gs.CHECKPOINT) == ck_before, "checkpoint changed!"
    print(f"[v3] h-eval done ({time.time()-t0:.1f}s)", flush=True)


def stage_h_v2(args):
    """Blind-replication hidden-state extraction (ONLY if the pre-registered v1 bar is met)."""
    import torch
    ART_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks, meta = ov2.load_frozen_tasks_v2()
    sha_before = gs.sha256_file(ovr.V2_TASKS_PATH)
    ck_before = gs.sha256_file(gs.CHECKPOINT)
    open_tasks = [t for t in tasks if t["family"] == "cloze_open"]
    ci, cn = ov2._parse_chunk(args.chunk)
    a = int(round(ci * len(open_tasks) / cn))
    b = int(round((ci + 1) * len(open_tasks) / cn))
    sub = open_tasks[a:b]
    cortex, dev, _ng, _ret, _rs, _piece = ov2.build_model_ctx(args.device)
    pids = [gs.encode(t["prompt"]) for t in sub]
    hmap, secs = extract_hidden(cortex, pids, dev)
    assert gs.sha256_file(ovr.V2_TASKS_PATH) == sha_before, "frozen v2 task file changed!"
    assert gs.sha256_file(gs.CHECKPOINT) == ck_before, "checkpoint changed!"
    out = ART_DIR / f"{H_V2_PREFIX}{ci}.pt"
    torch.save({"meta": {"suite": "general_semantics_v2", "shard": ci, "n_chunks": cn,
                         "lo": a, "hi": b, "n": len(sub), "tasks_sha256": sha_before,
                         "cortex_sha256": ck_before, "seconds": secs},
                "h": {t["id"]: hmap[j] for j, t in enumerate(sub)}}, str(out))
    print(f"[v3] wrote {out} n={len(sub)} ({time.time()-t0:.1f}s)", flush=True)


# ----------------------------------------------------------------- representation features / models
REPR_SCALAR_NAMES = [
    "cos_mean_last", "dot_mean_last", "cos_mean_pool", "cos_first_last",
    "attn_peak_mean", "log_norm_mean",
]


def _masked_mean(Eids, lens, dim=1):
    """Eids [N,3,d], lens [N] -> mean over valid tokens [N,d]."""
    import torch
    mask = (torch.arange(Eids.shape[1], device=Eids.device)[None, :] < lens[:, None]).to(Eids.dtype)
    return (Eids * mask[:, :, None]).sum(dim) / lens.clamp(min=1).to(Eids.dtype)[:, None]


def item_repr_scalars(H, ids, lens, E, need_grad=False):
    """Parameter-free representation scalars [N,6] from prompt H [L,d] and candidate ids [N,3].

    H: float tensor [L,d]; ids: long [N,3] (-1 padded); lens: long [N]; E: embedding table [V,d].
    """
    import torch
    d = H.shape[1]
    h_last = H[-1]
    scale = math.sqrt(d)
    # parameter-free attentional pooling over prompt tokens using last hidden state as query
    s = (H @ h_last) / scale
    w = torch.softmax(s, dim=0)
    h_pool = w @ H
    ids_c = ids.clamp(min=0)
    Eids = E[ids_c]                                  # [N,3,d]
    mask = (torch.arange(3, device=ids.device)[None, :] < lens[:, None]).to(Eids.dtype)
    n_tok = lens.clamp(min=1).to(Eids.dtype)
    c = (Eids * mask[:, :, None]).sum(1) / n_tok[:, None]   # [N,d]
    e0 = Eids[:, 0, :]
    cos_last = torch.nn.functional.cosine_similarity(c, h_last[None, :], dim=-1)
    dot_last = (c @ h_last) / scale
    cos_pool = torch.nn.functional.cosine_similarity(c, h_pool[None, :], dim=-1)
    cos_first = torch.nn.functional.cosine_similarity(e0, h_last[None, :], dim=-1)
    att_scores = (c @ H.T) / scale                    # [N,L]
    attn_peak = torch.softmax(att_scores, dim=-1).max(dim=-1).values
    log_norm = torch.log1p(c.norm(dim=-1))
    return torch.stack([cos_last, dot_last, cos_pool, cos_first, attn_peak, log_norm], dim=1)


def build_repr_scalars_np(H, ids, lens, E, device="cpu"):
    """Numpy wrapper for parameter-free representation scalars."""
    import torch
    with torch.no_grad():
        Ht = torch.as_tensor(np.asarray(H, dtype=np.float32), device=device)
        idt = torch.as_tensor(np.asarray(ids, dtype=np.int64), device=device)
        lt = torch.as_tensor(np.asarray(lens, dtype=np.int64), device=device)
        Et = (E if torch.is_tensor(E) else torch.as_tensor(E)).to(device)
        out = item_repr_scalars(Ht, idt, lt, Et)
        return out.cpu().numpy().astype(np.float32)


def make_v3_model(kind, dr=None):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if kind == "repr_linear":
        class ReprLinear(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(NF_SURF + len(REPR_SCALAR_NAMES), 1)

            def forward(self, x):
                return self.lin(x).squeeze(-1)
        return ReprLinear()

    if kind == "repr_mlp":
        class ReprMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin1 = nn.Linear(NF_SURF + len(REPR_SCALAR_NAMES), 64)
                self.lin2 = nn.Linear(64, 1)

            def forward(self, x):
                return self.lin2(F.gelu(self.lin1(x))).squeeze(-1)
        return ReprMLP()

    if kind == "crossattn":
        dr = int(dr or PRIMARY_DR)
        n_feat = NF_SURF + len(REPR_SCALAR_NAMES)

        class CrossAttnVerifier(nn.Module):
            """Candidate-token queries x prompt hidden-state keys/values + learned prompt pooling."""

            def __init__(self, d_model=512, n_feat=n_feat):
                super().__init__()
                self.dr = dr
                self.Wk = nn.Linear(d_model, dr, bias=False)
                self.Wv = nn.Linear(d_model, dr, bias=False)
                self.Wq = nn.Linear(d_model, dr, bias=False)
                self.Wc = nn.Linear(d_model, dr, bias=False)
                self.q_pool = nn.Parameter(torch.randn(dr) * 0.02)
                self.Ws = nn.Linear(n_feat, dr)
                self.ln_x = nn.LayerNorm(4 * dr + 1)
                self.drop = nn.Dropout(0.2)
                self.mlp1 = nn.Linear(4 * dr + 1, 64)
                self.mlp2 = nn.Linear(64, 1)

            def forward(self, H, plen, E, X, ids, lens, row_chunk=256):
                """Batched scoring.

                H [B,L,d] padded prompt hidden states; plen [B]; E [V,d];
                X [B,N,66] standardized surface+repr-scalar features; ids [B,N,3]; lens [B,N] -> [B,N].
                """
                dr = self.dr
                B, N, _ = ids.shape
                L = H.shape[1]
                scale = math.sqrt(dr)
                Hk = self.Wk(H)                       # [B,L,dr]
                Hv = self.Wv(H)                       # [B,L,dr]
                pmask = (torch.arange(L, device=H.device)[None, :] < plen[:, None])  # [B,L]
                s_pool = (Hk @ self.q_pool) / scale   # [B,L]
                s_pool = s_pool.masked_fill(~pmask, -1e9)
                w = torch.softmax(s_pool, dim=-1) * pmask.to(Hk.dtype)
                z_pool = (w[:, :, None] * Hv).sum(1)  # [B,dr]
                outs = []
                for r0 in range(0, N, row_chunk):
                    r1 = min(r0 + row_chunk, N)
                    ids_c = ids[:, r0:r1].clamp(min=0)     # [B,R,3]
                    lens_c = lens[:, r0:r1]                # [B,R]
                    X_c = X[:, r0:r1]                      # [B,R,66]
                    R = r1 - r0
                    mask = (torch.arange(3, device=ids.device)[None, None, :] < lens_c[:, :, None])  # [B,R,3]
                    uniq, inv = torch.unique(ids_c.reshape(-1), sorted=True, return_inverse=True)
                    Eu = E[uniq]
                    Qu = self.Wq(Eu)
                    Cu = self.Wc(Eu)
                    inv = inv.view(B, R, 3)
                    Q = Qu[inv]                         # [B,R,3,dr]
                    C = Cu[inv]                         # [B,R,3,dr]
                    scores = torch.einsum("brtd,bld->brtl", Q, Hk) / scale
                    keep = mask[:, :, :, None] & pmask[:, None, None, :]
                    scores = scores.masked_fill(~keep, -1e9)
                    att = torch.softmax(scores, dim=-1) * keep.to(scores.dtype)
                    zc = torch.einsum("brtl,bld->brtd", att, Hv)
                    mf = mask.to(Q.dtype)
                    ntok = lens_c.clamp(min=1).to(Q.dtype)
                    z_cross = (zc * mf[:, :, :, None]).sum(2) / ntok[:, :, None]
                    cand_c = (C * mf[:, :, :, None]).sum(2) / ntok[:, :, None]
                    cos_cross = F.cosine_similarity(z_cross, cand_c, dim=-1)
                    xs = self.Ws(X_c)
                    zp = z_pool[:, None, :].expand(B, R, -1)
                    x = torch.cat([z_cross, zp, cand_c, cos_cross[..., None], xs], dim=-1)
                    x = self.drop(self.ln_x(x))
                    outs.append(self.mlp2(F.gelu(self.mlp1(x))).squeeze(-1))
                return torch.cat(outs, dim=1)            # [B,N]
        return CrossAttnVerifier()

    raise ValueError(kind)


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))


# ----------------------------------------------------------------- data loading helpers
def load_train_items():
    return ov2.load_train_items()


def load_h_train():
    import torch
    files = sorted(ART_DIR.glob(f"{H_TRAIN_PREFIX}*.pt"))
    if not files:
        raise SystemExit("no h_train chunks; run --stage h-train first")
    h = {}
    metas = []
    for f in files:
        d = torch.load(str(f), map_location="cpu", weights_only=False)
        h.update(d["h"])
        metas.append(d["meta"])
    return h, metas


def load_v2_meta():
    import torch
    p = torch.load(str(V2_ART / "reranker.pt"), map_location="cpu", weights_only=False)
    meta = p["meta"]
    mu = np.asarray(meta["mu"], dtype=np.float32)
    sd = np.asarray(meta["sd"], dtype=np.float32)
    return p, meta, mu, sd


def get_embedding_matrix(cortex):
    """Tied token embedding table E [V,d] float32 CPU tensor (candidate token embeddings)."""
    import torch
    m = cortex.model
    if hasattr(m, "tok_emb"):
        w = m.tok_emb.weight
    elif hasattr(m, "wte"):
        w = m.wte.weight
    else:
        raise RuntimeError("cannot find token embedding table")
    return w.detach().float().cpu()


def load_embedding_only(device=None):
    """Load only the frozen cortex embedding table (no ngram/retriever/candidate setup)."""
    import torch
    from cortex_v2 import OwnCortex
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cortex = OwnCortex(gs.CHECKPOINT, device=dev)
    E = get_embedding_matrix(cortex)
    del cortex
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return E, dev


def collect_train_rows():
    """Reuse v2 cached train chunks: per item surface features + ids + lens + gold label."""
    import torch
    items = {}
    for f in sorted(V2_ART.glob(f"{ov2.TRAIN_CHUNK_PREFIX}*.pt")):
        d = torch.load(str(f), map_location="cpu", weights_only=False)
        for it in d["items"]:
            items[it["item_id"]] = it
    return items


def collect_gate_cal():
    import torch
    out = []
    for f in sorted(V2_ART.glob(f"{ov2.GATE_CAL_PREFIX}*.pt")):
        out.extend(torch.load(str(f), map_location="cpu", weights_only=False)["open"])
    return out


def collect_eval_open():
    return ov2.load_eval_open_items()


def collect_eval_mc():
    import torch
    return torch.load(str(V2_ART / "eval_mc.pt"), map_location="cpu", weights_only=False)["mc"]


# ----------------------------------------------------------------- full-pool train features
def select_full_train_ids(rows):
    if FULL_TRAIN_IDS.exists():
        return json.loads(FULL_TRAIN_IDS.read_text(encoding="utf-8"))
    ART_DIR.mkdir(parents=True, exist_ok=True)
    tr = sorted(k for k in rows if not ov2._is_val_item(k))
    rng = random.Random(SEED)
    rng.shuffle(tr)
    ids = sorted(tr[:FULL_TRAIN_N])
    FULL_TRAIN_IDS.write_text(json.dumps(ids), encoding="utf-8")
    return ids


def stage_feat_train_full(args):
    """Extract full eval-style candidate pools (3,466 cands, 60 surface features) for train-only items.

    Training rows are restricted to the 700-row cache for speed; representation-aware models that
    score arbitrary candidate token embeddings need train rows drawn from the SAME full candidate
    pool as evaluation (v2 pitfall: train/eval candidate-pool mismatch). Gold span is always added
    (prefix rows computed if absent) so every train item has a positive.
    """
    import torch
    ART_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    items, _meta = load_train_items()
    by_id = {it["item_id"]: it for it in items}
    rows_cache = collect_train_rows()
    ids_all = select_full_train_ids(rows_cache)
    ci, cn = ov2._parse_chunk(args.chunk)
    a = int(round(ci * len(ids_all) / cn))
    b = int(round((ci + 1) * len(ids_all) / cn))
    sub_ids = ids_all[a:b]
    sha_ck = gs.sha256_file(gs.CHECKPOINT)
    cortex, dev, ng_view, ret, ret_src, _piece_base = ov2.build_model_ctx(args.device)
    piece = ov2.PieceV2()
    cfg = {"lm_top": ov2.LM_TOP, "seed1": ov2.SEED1_EVAL, "cont_top": ov2.CONT_TOP_EVAL,
           "stage2_top": ov2.STAGE2_TOP, "cont3_top": ov2.CONT3_TOP,
           "multi_cap_2": ov2.MULTI_CAP_2, "multi_cap_3": ov2.MULTI_CAP_3}
    pids = [[int(x) for x in by_id[k]["pid"]] for k in sub_ids]
    logp0_all, h_last_all = ovr.forward_prompts_last(cortex, pids, dev)
    knn_sims, knn_idx = ovr.batch_retrieve(ret, h_last_all, dev)
    out_items = []
    for bi, item_id in enumerate(sub_ids):
        it = by_id[item_id]
        pid = pids[bi]
        logp0 = logp0_all[bi]
        kst = ovr.knn_precompute(knn_sims[bi], knn_idx[bi], ret_src)
        ovr.make_knn_stats_with_frame(kst, pid)
        cfeat = ovr.ctx_feature_cache(pid)
        plan = ov2.plan_candidates_v2(pid, logp0, ng_view, kst, piece, cfg, is_train=False)
        seeds = list(plan["seeds"])
        r1 = ovr.forward_prefixes_last(cortex, [pid + [int(s)] for s in seeds], dev)
        rows1 = {int(s): r1[j] for j, s in enumerate(seeds)}
        ov2.extend_stage1_v2(plan, rows1, piece, cfg)
        stage2 = list(plan["stage2"])
        r2 = ovr.forward_prefixes_last(cortex, [pid + [int(x), int(y)] for (x, y) in stage2], dev)
        rows2 = {(int(x), int(y)): r2[j] for j, (x, y) in enumerate(stage2)}
        ov2.finalize_candidates_v2(plan, rows1, rows2, piece, cfg, is_train=False)
        cand_list = list(plan["cand_list"])
        gold = tuple(int(x) for x in it["aid"])
        if gold not in cand_list:
            g0 = int(gold[0])
            if g0 not in rows1:
                rows1[g0] = ovr.forward_prefixes_last(cortex, [pid + [g0]], dev)[0]
            if len(gold) == 3 and (int(gold[0]), int(gold[1])) not in rows2:
                rows2[(int(gold[0]), int(gold[1]))] = ovr.forward_prefixes_last(
                    cortex, [pid + [int(gold[0]), int(gold[1])]], dev)[0]
            cand_list = cand_list + [gold]
            ovr.add_cand(plan["cand"], gold, "gold")
        X = ov2.build_feature_matrix_v2(plan, cand_list, rows1, rows2, ng_view, piece, kst, cfeat)
        gold_idx = cand_list.index(gold)
        out_items.append({
            "item_id": item_id, "window": it.get("window"),
            "features": X.astype(np.float16),
            "cand_ids": np.asarray([list(sp) + [-1] * (3 - len(sp)) for sp in cand_list], dtype=np.int16),
            "lens": np.asarray([len(sp) for sp in cand_list], dtype=np.int8),
            "gold_idx": int(gold_idx), "gold_span": [int(x) for x in gold],
            "gold_n_tokens": len(gold), "answer": it.get("answer"),
            "gold_in_cand": 1,
        })
        if (bi + 1) % 5 == 0 or bi + 1 == len(sub_ids):
            print(f"[v3] trainfull {bi+1}/{len(sub_ids)} items ({time.time()-t0:.1f}s)", flush=True)
    assert gs.sha256_file(gs.CHECKPOINT) == sha_ck, "cortex checkpoint changed!"
    out = ART_DIR / f"{TRAINFULL_PREFIX}{ci}.pt"
    torch.save({"meta": {"chunk": ci, "n_chunks": cn, "lo": a, "hi": b, "n": len(out_items),
                         "constants": cfg, "cortex_sha256": sha_ck,
                         "seconds": round(time.time() - t0, 1)}, "items": out_items}, str(out))
    print(f"[v3] wrote {out} n={len(out_items)} mean_cand={np.mean([len(x['lens']) for x in out_items]):.1f} "
          f"({time.time()-t0:.1f}s)", flush=True)


def load_full_train_rows():
    import torch
    files = sorted(ART_DIR.glob(f"{TRAINFULL_PREFIX}*.pt"))
    rows = {}
    for f in files:
        d = torch.load(str(f), map_location="cpu", weights_only=False)
        for it in d["items"]:
            key = it["item_id"]
            rows[key] = {"item_id": key, "window": it.get("window"),
                         "features": it["features"].astype(np.float32),
                         "ids": np.asarray(it["cand_ids"], dtype=np.int64),
                         "lens": np.asarray(it["lens"], dtype=np.int64),
                         "gold_local": int(it["gold_idx"]),
                         "gold_span": it["gold_span"], "gold_n_tokens": it["gold_n_tokens"],
                         "answer": it.get("answer")}
    return rows


# ----------------------------------------------------------------- standardized inputs
class Norm:
    def __init__(self, mu_surf, sd_surf, mu_repr, sd_repr):
        self.mu_surf = np.asarray(mu_surf, dtype=np.float32)
        self.sd_surf = np.asarray(sd_surf, dtype=np.float32)
        self.mu_repr = np.asarray(mu_repr, dtype=np.float32)
        self.sd_repr = np.asarray(sd_repr, dtype=np.float32)

    def surf(self, X):
        return np.clip((X.astype(np.float32) - self.mu_surf) / self.sd_surf, -8.0, 8.0)

    def repr(self, R):
        return np.clip((R.astype(np.float32) - self.mu_repr) / self.sd_repr, -8.0, 8.0)

    def both(self, X, R):
        return np.concatenate([self.surf(X), self.repr(R)], axis=1)


def fit_repr_norm(items_dict, h_map, E, device="cpu"):
    """Fit repr-scalar standardization on a deterministic subsample of train rows."""
    ids = sorted(items_dict)
    rows = []
    for k in ids[:300]:
        it = items_dict[k]
        if k not in h_map:
            continue
        R = build_repr_scalars_np(h_map[k], it["ids"], it["lens"], E, device=device)
        take = np.linspace(0, len(R) - 1, min(120, len(R))).astype(int)
        rows.append(R[take])
    R = np.concatenate(rows, 0)
    mu = R.mean(0)
    sd = R.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32)


# ----------------------------------------------------------------- training
def _item_tensors(it, device):
    import torch
    X = torch.as_tensor(it["features"].astype(np.float32), device=device)
    ids = torch.as_tensor(np.asarray(it["ids"], dtype=np.int64), device=device)
    lens = torch.as_tensor(np.asarray(it["lens"], dtype=np.int64), device=device)
    return X, ids, lens


def _prep_h(H_np, device):
    import torch
    return torch.as_tensor(np.asarray(H_np, dtype=np.float32), device=device)


def train_one_model(kind, dr, norm, train_items, val_items, gc_items, h_map, E_np, tr_ids, va_ids,
                    seed, epochs, device, batch_items=BATCH_ITEMS, log=print,
                    r_cache=None, r_gc_cache=None, lr=None):
    """Train one verifier (vectorized over items); select epoch on gate-cal full-pool listwise NLL."""
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if lr is None:
        lr = 1e-4 if kind == "crossattn" else 1e-3
    model = make_v3_model(kind, dr=dr).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=(5e-2 if kind == "crossattn" else 1e-4))
    E_t = torch.as_tensor(E_np, dtype=torch.float32, device=device)
    t_prep = time.time()
    bi = batch_items

    def prep_common(keys):
        out = []
        for k in keys:
            it = train_items[k]
            Xs = norm.surf(it["features"].astype(np.float32))
            ids = np.asarray(it["ids"], dtype=np.int64)
            lens = np.asarray(it["lens"], dtype=np.int64)
            if r_cache is not None and k in r_cache:
                R = norm.repr(r_cache[k])
            else:
                R = norm.repr(build_repr_scalars_np(h_map[k], ids, lens, E_t, device=device))
            X66 = np.concatenate([Xs, R], axis=1)
            rec = {"it": it, "k": k, "X": torch.as_tensor(X66, dtype=torch.float32, device=device),
                   "ids": torch.as_tensor(ids, dtype=torch.long, device=device),
                   "lens": torch.as_tensor(lens, dtype=torch.long, device=device),
                   "gold": int(it["gold_local"])}
            if kind == "crossattn":
                rec["H"] = torch.as_tensor(np.asarray(h_map[k], dtype=np.float32), dtype=torch.float32, device=device)
            out.append(rec)
        return out

    tr_rows = prep_common(tr_ids)
    va_rows = prep_common(va_ids) if va_ids else []
    gc_pre = []
    for it in gc_items:
        item_id = it.get("item_id")
        if item_id not in h_map:
            continue
        ids_np = np.asarray(it["cand_ids"], dtype=np.int64)
        lens_np = np.asarray(it["lens_all"], dtype=np.int64)
        Xs = norm.surf(it["features"].astype(np.float32))
        if r_gc_cache is not None and item_id in r_gc_cache:
            Rg = norm.repr(r_gc_cache[item_id])
        else:
            Rg = norm.repr(build_repr_scalars_np(h_map[item_id], ids_np, lens_np, E_t, device=device))
        X66 = np.concatenate([Xs, Rg], axis=1)
        gc_pre.append((it, torch.as_tensor(X66, dtype=torch.float32, device=device),
                       torch.as_tensor(ids_np, device=device),
                       torch.as_tensor(lens_np, device=device),
                       torch.as_tensor(np.asarray(h_map[item_id], dtype=np.float32), device=device)))

    if kind == "crossattn":
        def collate(rows, idxs):
            B = len(idxs)
            nf = NF_SURF + len(REPR_SCALAR_NAMES)
            Nmax = max(int(rows[i]["X"].shape[0]) for i in idxs)
            Lmax = max(int(rows[i]["H"].shape[0]) for i in idxs)
            Hb = torch.zeros((B, Lmax, 512), device=device)
            plen = torch.tensor([int(rows[i]["H"].shape[0]) for i in idxs], dtype=torch.long, device=device)
            Xs = torch.zeros((B, Nmax, nf), device=device)
            ids = torch.zeros((B, Nmax, 3), dtype=torch.long, device=device)
            lens = torch.zeros((B, Nmax), dtype=torch.long, device=device)
            ns = torch.tensor([int(rows[i]["X"].shape[0]) for i in idxs], dtype=torch.long, device=device)
            for r, i in enumerate(idxs):
                h = rows[i]["H"]
                Hb[r, :h.shape[0]] = h
                n = int(rows[i]["X"].shape[0])
                Xs[r, :n] = rows[i]["X"]
                ids[r, :n] = rows[i]["ids"]
                lens[r, :n] = rows[i]["lens"]
            gold = torch.tensor([rows[i]["gold"] for i in idxs], dtype=torch.long, device=device)
            return Hb, plen, Xs, ids, lens, gold, ns

        def forward_rows(rows, idxs):
            Hb, plen, Xs, ids, lens, gold, ns = collate(rows, idxs)
            s = model(Hb, plen, E_t, Xs, ids, lens, row_chunk=512)
            return s, gold, ns

        def batches_for(rows, g, shuffle=True):
            order = sorted(range(len(rows)), key=lambda i: int(rows[i]["H"].shape[0]))
            bs = [order[i:i + bi] for i in range(0, len(order), bi)]
            if shuffle:
                perm = torch.randperm(len(bs), generator=g).tolist()
                bs = [bs[j] for j in perm]
            return bs
    else:
        def collate(rows, idxs):
            B = len(idxs)
            nf = NF_SURF + len(REPR_SCALAR_NAMES)
            Nmax = max(int(rows[i]["X"].shape[0]) for i in idxs)
            Xs = torch.zeros((B, Nmax, nf), device=device)
            ns = torch.tensor([int(rows[i]["X"].shape[0]) for i in idxs], dtype=torch.long, device=device)
            for r, i in enumerate(idxs):
                n = int(rows[i]["X"].shape[0])
                Xs[r, :n] = rows[i]["X"]
            gold = torch.tensor([rows[i]["gold"] for i in idxs], dtype=torch.long, device=device)
            return Xs, gold, ns

        def forward_rows(rows, idxs):
            Xs, gold, ns = collate(rows, idxs)
            return model(Xs), gold, ns

        def batches_for(rows, g, shuffle=True):
            order = list(range(len(rows)))
            if shuffle:
                order = torch.randperm(len(order), generator=g).tolist()
            return [order[i:i + bi] for i in range(0, len(order), bi)]

    def listwise_loss(s, gold, ns):
        tot = 0.0
        for b in range(s.shape[0]):
            sv = s[b, :ns[b]]
            tot = tot + (torch.logsumexp(sv, dim=0) - sv[gold[b]])
        return tot / max(s.shape[0], 1)

    g = torch.Generator().manual_seed(seed)
    best = {"gc_nll": float("inf"), "state": None, "epoch": -1, "val_nll": float("inf"),
            "val_top1": 0.0, "gc_top1": 0, "gc_cov": 0}
    t0 = time.time()

    # gc full-pool items are all ~3,466 candidates: pad into batches for fast per-epoch eval
    def prep_gc_batches(rows, bi_gc=12):
        if not rows:
            return []
        Nmax = max(int(r[2].shape[0]) for r in rows)
        out = []
        for i0 in range(0, len(rows), bi_gc):
            sub = rows[i0:i0 + bi_gc]
            B = len(sub)
            X66 = torch.zeros((B, Nmax, NF_SURF + len(REPR_SCALAR_NAMES)), device=device)
            ids = torch.zeros((B, Nmax, 3), dtype=torch.long, device=device)
            lens = torch.zeros((B, Nmax), dtype=torch.long, device=device)
            Hl = [r[4] for r in sub]
            Lmax = max(int(h.shape[0]) for h in Hl)
            Hb = torch.zeros((B, Lmax, 512), device=device)
            plen = torch.tensor([int(h.shape[0]) for h in Hl], dtype=torch.long, device=device)
            for b, (it, x66, ids_b, lens_b, h) in enumerate(sub):
                n = int(ids_b.shape[0])
                X66[b, :n] = x66
                ids[b, :n] = ids_b
                lens[b, :n] = lens_b
                Hb[b, :h.shape[0]] = h
            golds = torch.tensor([int(r[0]["gold_idx"]) for r in sub], dtype=torch.long, device=device)
            ns = torch.tensor([int(r[2].shape[0]) for r in sub], dtype=torch.long, device=device)
            out.append((X66, ids, lens, Hb, plen, golds, ns))
        return out

    gc_batches = prep_gc_batches(gc_pre)

    def eval_rows(rows, batch_list):
        vnll, vtop, vcnt = 0.0, 0, 0
        for idxs in batch_list:
            s, gold, ns = forward_rows(rows, idxs)
            for b in range(s.shape[0]):
                sv = s[b, :ns[b]]
                gi = int(gold[b])
                vnll += float(torch.logsumexp(sv, dim=0) - sv[gi])
                vtop += int(int(torch.argmax(sv)) == gi)
                vcnt += 1
        return vnll / max(vcnt, 1), vtop / max(vcnt, 1)

    def eval_gc():
        gnll, gtop, gcov = 0.0, 0, 0
        for X66, ids, lens, Hb, plen, golds, ns in gc_batches:
            if kind == "crossattn":
                s = model(Hb, plen, E_t, X66, ids, lens, row_chunk=1024)
            else:
                s = model(X66)
            for b in range(s.shape[0]):
                sv = s[b, :ns[b]]
                gi = int(golds[b])
                if gi >= 0:
                    gnll += float(torch.logsumexp(sv, dim=0) - sv[gi])
                    gcov += 1
                    gtop += int(int(torch.argmax(sv)) == gi)
        return gnll / max(gcov, 1), gtop, gcov

    for ep in range(epochs):
        tt = time.time()
        model.train()
        for idxs in batches_for(tr_rows, g, shuffle=True):
            opt.zero_grad()
            s, gold, ns = forward_rows(tr_rows, idxs)
            loss = listwise_loss(s, gold, ns)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        ttrain = time.time() - tt
        model.eval()
        with torch.no_grad():
            tv = time.time()
            if va_rows:
                val_nll, val_top1 = eval_rows(va_rows, batches_for(va_rows, g, shuffle=False))
            else:
                val_nll, val_top1 = float("inf"), 0.0
            tval = time.time() - tv
            tg = time.time()
            gc_nll, gc_top1, gcov = eval_gc()
            tgc = time.time() - tg
        if gc_nll < best["gc_nll"] - 1e-5:
            best = {"gc_nll": gc_nll, "state": {k: v.detach().clone().cpu() for k, v in model.state_dict().items()},
                    "epoch": ep, "val_nll": val_nll, "val_top1": val_top1,
                    "gc_top1": int(gc_top1), "gc_cov": int(gcov)}
        if True:
            log(f"[v3] {kind}{'' if dr is None else dr} seed={seed} ep{ep+1}/{epochs} "
                f"val_nll={val_nll:.4f} gc_nll={gc_nll:.4f} gc_top1={int(gc_top1)}/{gcov} best_ep={best['epoch']} "
                f"({time.time()-t0:.1f}s; train {ttrain:.1f}s val {tval:.1f}s gc {tgc:.1f}s; prep {t0-t_prep:.1f}s)",
                flush=True)
    params = count_params(model)
    return best, params, round(time.time() - t0, 1)


def stage_train(args):
    import torch
    ART_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    train_items, _meta = load_train_items()
    h_map, h_metas = load_h_train()
    _p, v2meta, mu_surf, sd_surf = load_v2_meta()
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    E_t, dev = load_embedding_only(args.device)
    E_np = E_t.numpy().astype(np.float32)
    # item rows: prefer full eval-style pools for train items (same candidate distribution as eval);
    # fall back to the 700-row v2 train cache
    full_rows = load_full_train_rows()
    if full_rows:
        rows = full_rows
        rows_source = "full_eval_style_pool_trainfull"
        tr_ids = sorted(rows.keys())
        va_ids = []
    else:
        rows = collect_train_rows()
        rows_source = "v2_700row_cache"
        tr_ids = sorted(k for k in rows if not ov2._is_val_item(k) and k in h_map)
        va_ids = sorted(k for k in rows if ov2._is_val_item(k) and k in h_map)
    prev_meta = None
    if MODELS_PATH.exists():
        import torch as _t
        prev_meta = _t.load(str(MODELS_PATH), map_location="cpu", weights_only=False).get("meta")
    if prev_meta and "mu_repr" in prev_meta and rows_source == "v2_700row_cache":
        mu_r = np.asarray(prev_meta["mu_repr"], dtype=np.float32)
        sd_r = np.asarray(prev_meta["sd_repr"], dtype=np.float32)
    else:
        mu_r, sd_r = fit_repr_norm(rows, h_map, E_t, device=dev)
    norm = Norm(mu_surf, sd_surf, mu_r, sd_r)
    gc_raw = collect_gate_cal()
    gc_items = []
    for it in gc_raw:
        item_id = it["item_id"]
        if item_id not in h_map:
            continue
        d = dict(it)
        d["lens_all"] = np.asarray(it["lens"])
        gc_items.append(d)
    print(f"[v3] train items={len(tr_ids)} val items={len(va_ids)} gate_cal={len(gc_items)} "
          f"E={tuple(E_np.shape)} device={dev}", flush=True)
    # precompute parameter-free representation scalars once (shared by all model trainings)
    cache_path = ART_DIR / ("repr_scalars_cache_full.pt" if rows_source != "v2_700row_cache"
                            else "repr_scalars_cache.pt")
    r_cache, r_gc_cache = None, None
    if cache_path.exists():
        _c = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        r_cache, r_gc_cache = _c["r_rows"], _c["r_gc"]
        print(f"[v3] repr scalar cache loaded rows={len(r_cache)} gc={len(r_gc_cache)}", flush=True)
    else:
        t_rc = time.time()
        r_cache = {}
        for k in tr_ids + va_ids:
            it = rows[k]
            r_cache[k] = build_repr_scalars_np(h_map[k], np.asarray(it["ids"], dtype=np.int64),
                                               np.asarray(it["lens"], dtype=np.int64), E_t, device=dev)
        r_gc_cache = {}
        for it in gc_items:
            item_id = it.get("item_id")
            if item_id in h_map:
                r_gc_cache[item_id] = build_repr_scalars_np(
                    h_map[item_id], np.asarray(it["cand_ids"], dtype=np.int64),
                    np.asarray(it["lens_all"], dtype=np.int64), E_t, device=dev)
        torch.save({"r_rows": r_cache, "r_gc": r_gc_cache}, str(cache_path))
        print(f"[v3] repr scalar cache rows={len(r_cache)} gc={len(r_gc_cache)} ({time.time()-t_rc:.1f}s)", flush=True)
    payload = {
        "meta": {
            "mu_surf": mu_surf.tolist(), "sd_surf": sd_surf.tolist(),
            "mu_repr": mu_r.tolist(), "sd_repr": sd_r.tolist(),
            "repr_scalar_names": REPR_SCALAR_NAMES,
            "surface_features": ov2.FEATURES, "nf_surf": NF_SURF,
            "n_train_items": len(tr_ids), "n_val_items": len(va_ids),
            "n_gate_cal_items": len(gc_items), "seeds": list(SEEDS),
            "rows_source": rows_source,
            "model_selection": "train-only full-pool gate-cal listwise NLL (val-split train.bin items)",
            "h_meta": h_metas,
        },
        "models": {},
    }
    if MODELS_PATH.exists():
        import torch as _t
        prev = _t.load(str(MODELS_PATH), map_location="cpu", weights_only=False)
        payload["models"] = prev.get("models", {})
    plan = [("repr_linear", None, SEED, EPOCHS_REPR),
            ("repr_mlp", None, SEED, EPOCHS_REPR),
            ("repr_mlp", None, SEED + 1, EPOCHS_REPR),
            ("repr_mlp", None, SEED + 2, EPOCHS_REPR),
            ("crossattn", DR_LIST[0], SEED, EPOCHS_CROSS),
            ("crossattn", DR_LIST[1], SEED, EPOCHS_CROSS),
            ("crossattn", DR_LIST[2], SEED, EPOCHS_CROSS)]
    only = [s.strip() for s in (args.only or "").split(",") if s.strip()]
    epochs_override = int(args.epochs) if getattr(args, "epochs", None) else None
    for kind, dr, seed, epochs in plan:
        key = f"{kind}{'' if dr is None else dr}_s{seed}"
        if only and key not in only:
            continue
        if epochs_override:
            epochs = epochs_override
        best, params, secs = train_one_model(
            kind, dr, norm, rows, rows, gc_items, h_map, E_np, tr_ids, va_ids,
            seed, epochs, dev, batch_items=BATCH_ITEMS, log=print,
            r_cache=r_cache, r_gc_cache=r_gc_cache)
        payload["models"][key] = {"kind": kind, "dr": dr, "seed": seed, "params": params,
                                  "state": best["state"], "epoch": best["epoch"],
                                  "epochs_run": epochs,
                                  "lr": (1e-4 if kind == "crossattn" else 1e-3),
                                  "val_nll": best["val_nll"], "val_top1": best["val_top1"],
                                  "gc_nll": best["gc_nll"], "gc_top1": best["gc_top1"],
                                  "gc_cov": best["gc_cov"], "seconds": secs}
        print(f"[v3] trained {key}: params={params} best_ep={best['epoch']} "
              f"gc_nll={best['gc_nll']:.4f} gc_top1={best['gc_top1']}/{best['gc_cov']} ({secs}s)",
              flush=True)
        # incremental save so long runs survive timeouts
        torch.save(payload, str(MODELS_PATH))
    payload["meta"]["train_seconds"] = round(time.time() - t0, 1)
    payload["meta"]["trained_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    torch.save(payload, str(MODELS_PATH))
    print(f"[v3] wrote {MODELS_PATH} ({time.time()-t0:.1f}s)", flush=True)


def load_models():
    import torch
    p = torch.load(str(MODELS_PATH), map_location="cpu", weights_only=False)
    return p, p["meta"], p["models"]


# ----------------------------------------------------------------- scoring
def score_items_with_model(spec, items, h_map, E_np, norm, device, model=None):
    """Score each item's candidate pool (list of (item, scores np.ndarray))."""
    import torch
    kind = spec["kind"]
    dr = spec.get("dr")
    if model is None:
        model = make_v3_model(kind, dr=dr)
        model.load_state_dict(spec["state"])
        model.eval()
    model = model.to(device)
    E_t = torch.as_tensor(E_np, dtype=torch.float32, device=device)
    out = []
    with torch.no_grad():
        for it in items:
            ids_np = np.asarray(it["cand_ids"], dtype=np.int64)
            lens_np = np.asarray(it["lens"], dtype=np.int64)
            X = it["features"].astype(np.float32)
            Xs = norm.surf(X)
            ids = torch.as_tensor(ids_np, device=device)
            lens = torch.as_tensor(lens_np, device=device)
            R = build_repr_scalars_np(h_map[it["id"]], ids_np, lens_np, E_t, device=device)
            X66 = torch.as_tensor(np.concatenate([Xs, norm.repr(R)], axis=1), device=device)
            if kind == "crossattn":
                H = _prep_h(h_map[it["id"]], device)[None]
                plen = torch.tensor([H.shape[1]], dtype=torch.long, device=device)
                s = model(H, plen, E_t, X66[None], ids[None], lens[None], row_chunk=2048)[0]
            else:
                s = model(X66)
            out.append((it, s.float().cpu().numpy().astype(np.float64)))
    return out


def score_surface_v2(kind, items, mu, sd):
    """Score with v2 cached surface reranker (mlp or logistic)."""
    import torch
    p = torch.load(str(V2_ART / "reranker.pt"), map_location="cpu", weights_only=False)
    key = "mlp64" if kind == "mlp" else "logistic"
    m = ov2.make_model("mlp" if kind == "mlp" else "logistic")
    m.load_state_dict(p[key])
    m.eval()
    out = []
    with torch.no_grad():
        for it in items:
            X = norm_surface(it["features"].astype(np.float32), mu, sd)
            s = m(torch.from_numpy(X)).numpy().astype(np.float64)
            out.append((it, s))
    return out


def norm_surface(X, mu, sd):
    return np.clip((X.astype(np.float32) - mu) / sd, -8.0, 8.0)


def softmax1(s):
    s = np.asarray(s, dtype=np.float64)
    z = s - s.max()
    e = np.exp(z)
    return e / max(e.sum(), 1e-300)


def build_open_rows(items, scores_list, base_rows_by_id, gate_params, piece, tag="reranker"):
    """Turn per-item scores into metric rows with optional v2-gate fallback to base LM."""
    rows = []
    for (it, s) in scores_list:
        sp = softmax1(s)
        best = int(np.argmax(s))
        pred = tuple(int(x) for x in np.asarray(it["cand_ids"])[best].tolist() if x >= 0)
        gold = tuple(int(x) for x in it["gold_span"])
        gi = int(it["gold_idx"])
        n_tok = int(it["gold_n_tokens"])
        br = base_rows_by_id[it["id"]]
        base_nll = float(br["nll_per_token"])
        rer_exact = int(gi >= 0 and pred == gold)
        rer_first = int(pred[0] == gold[0])
        nll_re = float(-math.log(max(sp[gi], 1e-300)) / n_tok) if gi >= 0 else base_nll
        gf = ov2.gate_features(it["features"].astype(np.float32), s, it["cand_ids"], piece)
        dec = ov2.gate_decision(gf, gate_params) if gate_params is not None else 1
        if dec:
            exact, first, nll, src = rer_exact, rer_first, nll_re, tag
        else:
            exact = int(br.get("span_exact", br.get("correct", 0)))
            first = int(br.get("first_token_top1", 0))
            nll, src = base_nll, "lm_argmax_fallback"
        rows.append({
            "id": it["id"], "book": it["book"], "gold_answer": it.get("gold_answer"),
            "pred_span": list(pred), "gold_span": list(gold),
            "span_exact": int(exact), "first_token_top1": int(first),
            "nll_per_token": nll, "nll_token_fallback": nll,
            "reranker_span_exact": rer_exact, "reranker_first_token_top1": rer_first,
            "reranker_nll_per_token": nll_re, "gate_rerank": int(dec), "gate_source": src,
            "covered": int(gi >= 0), "n_tokens": n_tok, "gold_idx": gi,
            "n_candidates": len(it["cand_ids"]),
            "base_nll_per_token": base_nll,
            "nll_token_mix50": ov2.row_nll_terms(nll, n_tok, base_nll),
        })
    return rows


def summarize_rows(rows, base_rows_by_id, field="span_exact", nll_field="nll_token_fallback"):
    """Summary + stats_conventions primary paired test vs base + NLL bootstrap CI."""
    n = len(rows)
    k = sum(int(r[field]) for r in rows)
    kf = sum(int(r["first_token_top1"]) for r in rows)
    nll_vals = [r[nll_field] for r in rows if r.get(nll_field) is not None]
    cov = float(np.mean([r["covered"] for r in rows])) if rows else 0.0
    out = {
        "n": n, "k": k, "acc": round(k / n, 4) if n else 0.0,
        "acc_wilson": gs.wilson(k, n),
        "first_token_k": kf, "first_token_acc": round(kf / n, 4) if n else 0.0,
        "coverage_span": round(cov, 4),
        "nll_per_token_mean": round(float(np.mean(nll_vals)), 4) if nll_vals else None,
        "mde_pp_approx": gs.mde_pp(k / n if n else 0.0, n),
        "gate_rerank_items": int(sum(int(r.get("gate_rerank", 0)) for r in rows)),
    }
    base_simple = [{"id": r["id"], "book": r["book"],
                    "correct": int(base_rows_by_id[r["id"]].get("span_exact",
                                base_rows_by_id[r["id"]].get("correct", 0)))}
                   for r in rows if r["id"] in base_rows_by_id]
    cand_simple = [{"id": r["id"], "book": r["book"], "correct": int(r[field])} for r in rows]
    prim = sc.paired_primary_test(cand_simple, base_simple, field="correct", cluster_key="book")
    out["primary_test_vs_base"] = prim
    out["mcnemar_p"] = prim.get("mcnemar_exact_p")
    out["flips_up"] = prim.get("discordant_b_a_only")
    out["flips_down"] = prim.get("discordant_c_b_only")
    out["pair_diff_ci"] = prim.get("cluster_bootstrap_pooled_ci_pp")
    out["task_diff_ci"] = prim.get("task_bootstrap_ci_pp")
    # NLL delta + paired book bootstrap CI
    nll_rows = [r for r in rows if r.get(nll_field) is not None and r["id"] in base_rows_by_id]
    if nll_rows:
        d = [float(r[nll_field]) - float(base_rows_by_id[r["id"]]["nll_per_token"]) for r in nll_rows]
        out["nll_delta_vs_base"] = round(float(np.mean(d)), 4)
        out["nll_median_delta_vs_base"] = round(float(np.median(d)), 4)
        out["nll_improve_count"] = int(sum(1 for x in d if x < 0))
        out["nll_delta_ci"] = ovr.book_boot_nll(rows, base_rows_by_id, nll_field)
    return out


def oracle_and_splits(open_items, rows_by_id, base_rows_by_id):
    return ov2.oracle_and_splits(open_items, rows_by_id, base_rows_by_id)


# ----------------------------------------------------------------- Pareto helpers
def budget_eval(items, scores_list, base_rows_by_id, budget, gate_params, piece, sort_field="lm"):
    """Score only top-K candidates by LM prior (or keep full); return summary dict + wall timing."""
    rows = []
    cov_k = 0
    for (it, s_full) in scores_list:
        X = it["features"].astype(np.float32)
        prior = X[:, ov2.FIDX["lm_total_logp"]].astype(np.float64)
        C = len(prior)
        K = C if (budget is None or budget >= C) else int(budget)
        order = np.argsort(-prior, kind="stable")[:K]
        s = s_full[order]
        sp = softmax1(s)
        best = int(np.argmax(s))
        cand = np.asarray(it["cand_ids"])
        pred = tuple(int(x) for x in cand[order[best]].tolist() if x >= 0)
        gold = tuple(int(x) for x in it["gold_span"])
        gi = int(it["gold_idx"])
        n_tok = int(it["gold_n_tokens"])
        br = base_rows_by_id[it["id"]]
        base_nll = float(br["nll_per_token"])
        in_sub = gi in set(order.tolist())
        cov_k += int(in_sub)
        if in_sub:
            pos = int(np.where(order == gi)[0][0])
            nll_re = float(-math.log(max(sp[pos], 1e-300)) / n_tok)
        else:
            nll_re = base_nll
        # gate uses full-pool surface gate features + full-pool scores (prefix unchanged otherwise)
        nll = nll_re
        rows.append({"id": it["id"], "book": it["book"], "gold_answer": it.get("gold_answer"),
                     "span_exact": int(pred == gold), "first_token_top1": int(pred[0] == gold[0]),
                     "nll_per_token": nll, "nll_token_fallback": nll, "covered": int(gi >= 0),
                     "n_tokens": n_tok, "n_candidates": K,
                     "base_nll_per_token": base_nll,
                     "nll_token_mix50": ov2.row_nll_terms(nll, n_tok, base_nll)})
    k = sum(r["span_exact"] for r in rows)
    nll_mean = float(np.mean([r["nll_per_token"] for r in rows]))
    # primary test vs base
    base_simple = [{"id": r["id"], "book": r["book"],
                    "correct": int(base_rows_by_id[r["id"]].get("span_exact", 0))} for r in rows]
    cand_simple = [{"id": r["id"], "book": r["book"], "correct": int(r["span_exact"])} for r in rows]
    prim = sc.paired_primary_test(cand_simple, base_simple, field="correct")
    return {"budget": budget, "n": len(rows), "k": int(k), "acc": round(k / max(len(rows), 1), 4),
            "gold_in_budget": int(cov_k), "nll_per_token_mean": round(nll_mean, 4),
            "mcnemar_p": prim.get("mcnemar_exact_p"),
            "cluster_ci_pp": prim.get("cluster_bootstrap_pooled_ci_pp"),
            "mean_candidates_scored": round(float(np.mean([r["n_candidates"] for r in rows])), 1)}


def measure_scoring_time(spec, items, h_map, E_np, norm, device, repeats=1):
    """Wall time to score all items' candidate pools with a verifier (verifier scoring only)."""
    import torch
    while True:
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        break
    t0 = time.time()
    for _ in range(repeats):
        _ = score_items_with_model(spec, items, h_map, E_np, norm, device)
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    secs = time.time() - t0
    ncand = float(np.mean([len(it["cand_ids"]) for it in items]))
    return round(secs / repeats, 3), round(1000.0 * secs / repeats / len(items), 2), round(ncand, 1)


# ----------------------------------------------------------------- evaluation (suite v1)
def stage_eval(args):
    import torch
    t0 = time.time()
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tasks, tmeta = ov2.load_frozen_tasks()
    sha_before = gs.sha256_file(gs.TASKS_PATH)
    ck_before = gs.sha256_file(gs.CHECKPOINT)
    open_items, _h_last, _item_ids, n_shards = ov2.load_eval_open_items()
    mc_items = collect_eval_mc()
    h_open = torch.load(str(H_EVAL_OPEN), map_location="cpu", weights_only=False)["h"]
    h_mc = torch.load(str(H_EVAL_MC), map_location="cpu", weights_only=False)["h"]
    payload_models, pmeta, models = load_models()
    norm = Norm(pmeta["mu_surf"], pmeta["sd_surf"], pmeta["mu_repr"], pmeta["sd_repr"])
    E_t, dev = load_embedding_only(args.device)
    E_np = E_t.numpy().astype(np.float32)
    # prompt-forward timing estimate from h-eval meta
    he_meta = torch.load(str(H_EVAL_OPEN), map_location="cpu", weights_only=False)["meta"]
    piece = ov2.PieceV2()
    tasks_by_id = {t["id"]: t for t in tasks}
    blo, bmc, base_rows_by_id, base_mc_rows = ov2.get_base_refs("v1")
    gate_params, gate_meta = ov2.load_gate()
    _p2, rmeta, v2models = ov2.load_reranker()
    mu2 = np.asarray(rmeta["mu"], dtype=np.float32)
    sd2 = np.asarray(rmeta["sd"], dtype=np.float32)

    # attach eval hidden states under item id key expected by scorer (h_map keyed by id)
    def score_spec(spec, its, hmap):
        return score_items_with_model(spec, its, hmap, E_np, norm, dev)

    # ---- baseline v2 surface conditions (reproduce published numbers)
    base_surface = {
        "v2_surface_mlp64": score_surface_v2("mlp", open_items, mu2, sd2),
        "v2_surface_logistic": score_surface_v2("logistic", open_items, mu2, sd2),
    }
    base_surface_mc = {
        "v2_surface_mlp64": score_surface_v2("mlp", mc_items, mu2, sd2),
        "v2_surface_logistic": score_surface_v2("logistic", mc_items, mu2, sd2),
    }
    all_open_rows, conds = {}, {}

    def add_open_cond(name, scores_list, gated=True, field="span_exact"):
        rows = build_open_rows(open_items, scores_list, base_rows_by_id,
                               gate_params if gated else None, piece, tag=name)
        key = name if gated else name + "_ungated"
        all_open_rows[key] = rows
        conds[key] = summarize_rows(rows, base_rows_by_id)
        return rows

    for name, sl in base_surface.items():
        add_open_cond(name, sl, gated=True)
        add_open_cond(name, sl, gated=False)
    # base LM within candidates (surface lm_total_logp) + frozen base
    base_lm_list = [(it, it["features"][:, ov2.FIDX["lm_total_logp"]].astype(np.float64))
                    for it in open_items]
    rows_base_cand = build_open_rows(open_items, base_lm_list, base_rows_by_id, None, piece, tag="base")
    all_open_rows["base_lm_within_cands"] = rows_base_cand
    conds["base_lm_within_cands"] = summarize_rows(rows_base_cand, base_rows_by_id)

    # ---- v3 representation models
    model_names = sorted(models.keys())
    v3_scores = {}
    for mkey in model_names:
        spec = models[mkey]
        sl = score_spec(spec, open_items, h_open)
        v3_scores[mkey] = sl
        add_open_cond(mkey, sl, gated=True)
        add_open_cond(mkey, sl, gated=False)
    # primary = compact representation-aware MLP (66 features), 3 seeds averaged
    prim_key = PRIMARY_KEY
    prim_spec = models[prim_key]
    prim_scores = v3_scores[prim_key]
    # 3-seed average scores for primary (self-consistency compute point)
    seed_keys = [k for k in model_names if k.startswith(PRIMARY_PREFIX)]
    avg_scores = []
    for idx, (it, s) in enumerate(prim_scores):
        ss = [v3_scores[k][idx][1] for k in seed_keys]
        z = []
        for s0 in ss:
            s0 = np.asarray(s0, dtype=np.float64)
            z.append((s0 - s0.mean()) / max(s0.std(), 1e-9))
        avg_scores.append((it, np.mean(z, axis=0)))
    SEEDAVG = PRIMARY_KIND + "_seedavg3"
    add_open_cond(SEEDAVG, avg_scores, gated=True)
    add_open_cond(SEEDAVG, avg_scores, gated=False)

    # ---- controls for primary
    rng = random.Random(SEED + 101)
    # (1) shuffled surface features, representation intact
    sh_surf = []
    for it in open_items:
        X = it["features"].astype(np.float32)
        perm = np.asarray(rng.sample(range(len(X)), len(X)), dtype=np.int64)
        si = dict(it)
        si["features"] = X[perm]
        sh_surf.append(si)
    sl_sh_surf = score_spec(prim_spec, sh_surf, h_open)
    add_open_cond("ctrl_shuffled_surface", sl_sh_surf, gated=True)
    add_open_cond("ctrl_shuffled_surface", sl_sh_surf, gated=False)
    # (2) shuffled candidate representation (ids permuted across candidates, surface intact)
    sh_repr = []
    rng2 = random.Random(SEED + 102)
    for it in open_items:
        ids = np.asarray(it["cand_ids"]).copy()
        lens = np.asarray(it["lens"]).copy()
        perm = np.asarray(rng2.sample(range(len(ids)), len(ids)), dtype=np.int64)
        si = dict(it)
        si["cand_ids"] = ids[perm]
        si["lens"] = lens[perm]
        sh_repr.append(si)
    sl_sh_repr = score_spec(prim_spec, sh_repr, h_open)
    add_open_cond("ctrl_shuffled_repr", sl_sh_repr, gated=True)
    add_open_cond("ctrl_shuffled_repr", sl_sh_repr, gated=False)
    # (3) wrong-prompt hidden states: swap H across books (rotate sorted book list)
    books = sorted({it["book"] for it in open_items})
    by_book = {}
    for it in open_items:
        by_book.setdefault(it["book"], []).append(it)
    h_wrong = {}
    for b in books:
        wb = books[(books.index(b) + 1) % len(books)]
        src = by_book[wb]
        for j, it in enumerate(by_book[b]):
            donor = src[j % len(src)]
            h_wrong[it["id"]] = h_open[donor["id"]]
        h_wrong[("__book__", b)] = wb
    sl_wrong_h = score_spec(prim_spec, open_items, h_wrong)
    add_open_cond("ctrl_wrong_prompt_h", sl_wrong_h, gated=True)
    add_open_cond("ctrl_wrong_prompt_h", sl_wrong_h, gated=False)
    # (4) untrained null model with identical architecture
    torch.manual_seed(SEED + 202)
    null_model = make_v3_model(PRIMARY_KIND, dr=None)
    null_model.eval()
    sl_null = score_items_with_model(prim_spec, open_items, h_open, E_np, norm, dev, model=null_model)
    add_open_cond("ctrl_null_untrained", sl_null, gated=True)
    add_open_cond("ctrl_null_untrained", sl_null, gated=False)
    # (5) kNN feature swap controls (wrong book / LOBO / in-store) using v2 retrieval controls
    rc = torch.load(str(V2_ART / "retrieval_controls.pt"), map_location="cpu", weights_only=False)
    for cond_name in ("wrong_book", "lobo", "in_store"):
        blocks = rc["conditions"][cond_name]
        swap_items = []
        for it, kst in zip(open_items, blocks):
            X = it["features"].astype(np.float32).copy()
            kst = dict(kst)
            ovr.make_knn_stats_with_frame(kst, gs.encode(tasks_by_id[it["id"]]["prompt"]))
            for ci in range(len(it["cand_ids"])):
                sp = tuple(int(x) for x in np.asarray(it["cand_ids"])[ci].tolist() if x >= 0)
                vals = ovr.knn_features_for_span(kst, sp)
                for j, nm in enumerate(ov2.KNN_FEATURE_NAMES):
                    X[ci, ov2.FIDX[nm]] = vals[j]
            si = dict(it)
            si["features"] = X
            swap_items.append(si)
        sl_swap = score_spec(prim_spec, swap_items, h_open)
        add_open_cond(f"ctrl_knn_swap_{cond_name}", sl_swap, gated=True)
        add_open_cond(f"ctrl_knn_swap_{cond_name}", sl_swap, gated=False)

    # ---- MC secondary
    mc_res = {}
    for mkey in model_names:
        spec = models[mkey]
        sl_mc = score_spec(spec, mc_items, h_mc)
        mc_res[mkey] = mc_rows_from_scores(mc_items, sl_mc, base_mc_rows, gate_params, piece)
    for name, sl in base_surface_mc.items():
        mc_res[name] = mc_rows_from_scores(mc_items, sl, base_mc_rows, gate_params, piece)
    # primary seed ensemble MC
    sl_mc_avg = []
    for idx, it in enumerate(mc_items):
        zs = []
        for k in seed_keys:
            s0 = score_spec(models[k], [it], h_mc)[0][1]
            zs.append((s0 - s0.mean()) / max(s0.std(), 1e-9))
        sl_mc_avg.append((it, np.mean(zs, axis=0)))
    mc_res[SEEDAVG] = mc_rows_from_scores(mc_items, sl_mc_avg, base_mc_rows, gate_params, piece)

    # ---- splits/oracle for the primary ungated condition
    rows_by_id = {r["id"]: r for r in all_open_rows[prim_key + "_ungated"]}
    oracle, splits = oracle_and_splits(open_items, rows_by_id, base_rows_by_id)
    train_mm = np.memmap(gs.TRAIN_BIN, dtype=np.uint16, mode="r")
    counts = np.zeros(V, dtype=np.int64)
    for st in range(0, len(train_mm), 5_000_000):
        seg = np.asarray(train_mm[st:st + 5_000_000])
        counts += np.bincount(seg.astype(np.int64), minlength=V)
    freqs = sorted(int(it["freq_first_tok"]) for it in open_items)
    qs = [freqs[int(len(freqs) * q)] for q in (0.25, 0.5, 0.75)]

    def qidx(f):
        return 0 if f <= qs[0] else 1 if f <= qs[1] else 2 if f <= qs[2] else 3

    qsplits = {"1": [], "2": [], "3": [], "4": []}
    for it in open_items:
        qsplits[str(qidx(int(it["freq_first_tok"])) + 1)].append(it)

    def summ_q(items_sub):
        if not items_sub:
            return {"n": 0}
        k = sum(rows_by_id[it["id"]]["span_exact"] for it in items_sub)
        bk = sum(int(base_rows_by_id[it["id"]].get("span_exact", 0)) for it in items_sub)
        return {"n": len(items_sub), "rerank_span_k": k,
                "rerank_span_acc": round(k / len(items_sub), 4),
                "base_span_k": bk, "base_span_acc": round(bk / len(items_sub), 4),
                "candidate_ceiling_k": sum(int(it["gold_covered"]) for it in items_sub),
                "mean_nll": round(float(np.mean([rows_by_id[it["id"]]["nll_per_token"] for it in items_sub])), 4),
                "mean_base_nll": round(float(np.mean([float(base_rows_by_id[it["id"]]["nll_per_token"])
                                                      for it in items_sub])), 4)}

    splits["freq_quartile_thresholds"] = qs
    splits["freq_quartile"] = {k: summ_q(v) for k, v in qsplits.items()}
    # also splits for gated primary
    rows_g = {r["id"]: r for r in all_open_rows[prim_key]}
    one = [it for it in open_items if int(it["gold_n_tokens"]) == 1]
    multi = [it for it in open_items if int(it["gold_n_tokens"]) > 1]

    def slim(its, rowsmap):
        if not its:
            return {"n": 0}
        k = sum(rowsmap[it["id"]]["span_exact"] for it in its)
        kf = sum(rowsmap[it["id"]]["first_token_top1"] for it in its)
        return {"n": len(its), "span_k": int(k), "span_acc": round(k / len(its), 4),
                "first_k": int(kf), "first_acc": round(kf / len(its), 4)}

    splits["gated_one_token"] = {"primary": slim(one, rows_g), "primary_ungated": slim(one, rows_by_id),
                                 "base": {"n": len(one), "span_k": sum(int(base_rows_by_id[it["id"]].get("span_exact", 0)) for it in one)}}
    splits["gated_multi_token"] = {"primary": slim(multi, rows_g), "primary_ungated": slim(multi, rows_by_id),
                                   "base": {"n": len(multi), "span_k": sum(int(base_rows_by_id[it["id"]].get("span_exact", 0)) for it in multi)}}

    # ---- MC summary helper
    def mc_summary(rows_mc, name):
        n = len(rows_mc)
        k = sum(r["correct"] for r in rows_mc)
        up = sum(1 for r in rows_mc if r["correct"] > r["base_correct"])
        dn = sum(1 for r in rows_mc if r["correct"] < r["base_correct"])
        base_k = sum(r["base_correct"] for r in rows_mc)
        pairs = {}
        for r in rows_mc:
            pairs.setdefault(str(r["book"]), []).append(float(r["correct"]) - float(r["base_correct"]))
        bs = sorted(pairs)
        rngm = random.Random(1234)
        boots = []
        for _ in range(2000):
            s = [rngm.choice(bs) for _ in bs]
            boots.append(sum(x for b in s for x in pairs[b]))
        return {"name": name, "n": n, "k": int(k), "acc": round(k / n, 4),
                "acc_wilson": gs.wilson(k, n), "base_k": int(base_k), "base_acc": round(base_k / n, 4),
                "diff_items": int(k - base_k), "diff_pp": round(100.0 * (k - base_k) / n, 2),
                "diff_items_ci": [round(float(np.quantile(boots, 0.025)), 2),
                                  round(float(np.quantile(boots, 0.975)), 2)],
                "flips_up": int(up), "flips_down": int(dn),
                "mcnemar_p": round(gs.mcnemar_exact(up, dn), 4),
                "gate_rerank_items": int(sum(r.get("gate_rerank", 0) for r in rows_mc)),
                "ungated_k": int(sum(r["ungated_correct"] for r in rows_mc)),
                "lm_fallback_k": int(sum(r["lm_correct"] for r in rows_mc))}

    mc_summary_res = {name: mc_summary(mc_res[name], name) for name in mc_res}

    # ---- Pareto table (scope C)
    pareto = []
    # base LM reference (frozen results)
    pareto.append({"name": "base_lm_frozen", "params": 0, "candidates_scored_mean": 0.0,
                   "seconds_per_item_gpu": 0.0, "k_open": int(blo["base_lm"]["k"]),
                   "acc_open": float(blo["base_lm"]["acc"]),
                   "nll_per_token": float(blo["base_lm"]["nll_per_token_mean"]),
                   "note": "frozen baseline (no reranker; verifier compute 0)"})
    for nm, src_key in (("v2_surface_logistic", "v2_surface_logistic"),
                        ("v2_surface_mlp64", "v2_surface_mlp64")):
        s = conds[src_key + "_ungated"]
        sec, ms_item, ncand = 0.0, 0.0, 0.0
        # timing measured below for v3 models; surface v2 is separate
        pareto.append({"name": nm, "params": (rmeta["logistic"]["params"] if "logistic" in nm
                                              else rmeta["mlp"]["params"]),
                       "candidates_scored_mean": round(float(np.mean([it["n_candidates"] for it in open_items])), 1),
                       "seconds_per_item_gpu": None, "k_open": s["k"], "acc_open": s["acc"],
                       "nll_per_token": s["nll_per_token_mean"],
                       "mcnemar_p": s["mcnemar_p"], "cluster_ci_pp": s["pair_diff_ci"],
                       "note": "v2 cached surface reranker (ungated); GPU timing not measured (CPU artifact)"})
    for mkey in model_names:
        spec = models[mkey]
        sec, ms_item, ncand = measure_scoring_time(spec, open_items, h_open, E_np, norm, dev, repeats=1)
        s = conds[mkey + "_ungated"]
        pareto.append({"name": mkey, "params": spec["params"],
                       "candidates_scored_mean": ncand,
                       "seconds_per_item_gpu": round(ms_item / 1000.0, 5),
                       "seconds_per_item_gpu_ms": ms_item,
                       "k_open": s["k"], "acc_open": s["acc"],
                       "nll_per_token": s["nll_per_token_mean"],
                       "mcnemar_p": s["mcnemar_p"], "cluster_ci_pp": s["pair_diff_ci"],
                       "note": "ungated; verifier scoring only on cached pools"})
    # budget sweep for primary ungated
    budget_rows = []
    for K in (10, 25, 50, 100, 250, 750, 1500, None):
        b = budget_eval(open_items, prim_scores, base_rows_by_id, K, None, piece)
        # measure time on subset by truncating? approximate via scaling measurement below
        budget_rows.append(b)
    # two-stage re-scoring: surface mlp64 full pool -> top-100 -> primary repr re-score
    two_stage = two_stage_eval(open_items, base_surface["v2_surface_mlp64"], prim_scores,
                               base_rows_by_id, gate_params, piece, K=100)
    # seed-average timing
    avg_specs = [models[k] for k in seed_keys]
    ta = time.time()
    _ = [score_spec(spec, open_items, h_open) for spec in avg_specs]
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    sec_avg = time.time() - ta
    pareto.append({"name": SEEDAVG, "params": models[prim_key]["params"],
                   "candidates_scored_mean": round(float(np.mean([it["n_candidates"] for it in open_items])), 1),
                   "seconds_per_item_gpu": round(sec_avg / len(open_items), 5),
                   "seconds_per_item_gpu_ms": round(1000.0 * sec_avg / len(open_items), 2),
                   "k_open": conds[SEEDAVG + "_ungated"]["k"],
                   "acc_open": conds[SEEDAVG + "_ungated"]["acc"],
                   "nll_per_token": conds[SEEDAVG + "_ungated"]["nll_per_token_mean"],
                   "mcnemar_p": conds[SEEDAVG + "_ungated"]["mcnemar_p"],
                   "cluster_ci_pp": conds[SEEDAVG + "_ungated"]["pair_diff_ci"],
                   "note": "3 seeds scored (z-normalized average) = 3x scoring compute"})
    # add timing-based estimates to budget rows (scale single-model per-item scoring by fraction scored)
    base_sec, base_ms, base_nc = measure_scoring_time(prim_spec, open_items, h_open, E_np, norm, dev, repeats=1)
    for b in budget_rows:
        frac = b["mean_candidates_scored"] / max(base_nc, 1.0)
        # attention cost is linear in candidate rows; budget also includes prompt forward once
        b["seconds_per_item_gpu_ms_est"] = round(base_ms * frac, 2)

    # ---- verdict
    def _simple(rows):
        return [{"id": r["id"], "book": r["book"], "correct": int(r["span_exact"])} for r in rows]

    pairwise = {}
    prim_rows_u = all_open_rows[prim_key + "_ungated"]
    for other in (["v2_surface_mlp64_ungated", "v2_surface_logistic_ungated",
                   "ctrl_shuffled_surface_ungated", "ctrl_shuffled_repr_ungated",
                   "ctrl_wrong_prompt_h_ungated", "ctrl_null_untrained_ungated",
                   "ctrl_knn_swap_wrong_book_ungated", "ctrl_knn_swap_lobo_ungated",
                   "ctrl_knn_swap_in_store_ungated"]
                  + [k + "_ungated" for k in model_names if k != prim_key]):
        if other in all_open_rows:
            pairwise[other] = sc.paired_primary_test(_simple(prim_rows_u), _simple(all_open_rows[other]),
                                                     field="correct")
    # primary gated vs base / ungated vs base
    bar = compute_bar(conds, prim_key, blo, mc_summary_res, gate_params, pairwise)
    payload = {
        "meta": {
            "suite": "general_semantics_v1", "card": "t_96392e00", "version": "v3",
            "tasks_sha256": sha_before,
            "tasks_unchanged": sha_before == gs.sha256_file(gs.TASKS_PATH) == tmeta.get("tasks_sha256"),
            "cortex_sha256": ck_before,
            "cortex_unchanged": ck_before == gs.sha256_file(gs.CHECKPOINT),
            "surface_features": ov2.FEATURES, "nf_surface": NF_SURF,
            "repr_features": REPR_SCALAR_NAMES,
            "models": {k: {kk: vv for kk, vv in v.items() if kk != "state"} for k, v in models.items()},
            "normalization": {k: pmeta[k] for k in ("mu_surf", "sd_surf", "mu_repr", "sd_repr")},
            "n_train_items": pmeta["n_train_items"], "n_val_items": pmeta["n_val_items"],
            "n_gate_cal_items": pmeta["n_gate_cal_items"],
            "model_selection": pmeta["model_selection"],
            "h_eval_open_seconds": he_meta.get("seconds"),
            "h_eval_open_n": he_meta.get("n"),
            "gate_params": gate_params, "gate_meta": gate_meta,
            "eval_shards": n_shards, "eval_seconds": round(time.time() - t0, 1),
            "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "stats_convention": "stats_conventions.paired_primary_test (book-cluster CI + exact McNemar; Holm within pre-registered family)",
        },
        "frozen_baseline_reference": {
            "cloze_open": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in blo.items()},
            "cloze_mc": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in bmc.items()},
        },
        "open_conditions": conds,
        "open_oracle_ceiling": oracle,
        "open_splits": splits,
        "mc_conditions": mc_summary_res,
        "pareto": {"points": pareto, "budget_sweep_primary_ungated": budget_rows,
                   "two_stage_surface100_primary": two_stage},
        "verdict": bar,
        "rows": all_open_rows,
        "mc_rows": mc_res,
    }
    assert gs.sha256_file(gs.TASKS_PATH) == sha_before, "frozen task file changed!"
    assert gs.sha256_file(gs.CHECKPOINT) == ck_before, "checkpoint changed!"
    OUT_PATH.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    write_md(payload)
    print(f"[v3] wrote {OUT_PATH} + {MD_PATH} ({time.time()-t0:.1f}s)", flush=True)
    for k in [prim_key, prim_key + "_ungated", SEEDAVG + "_ungated",
              "v2_surface_mlp64_ungated", "repr_mlp_s" + str(SEED) + "_ungated",
              "repr_linear_s" + str(SEED) + "_ungated", "crossattn32_s" + str(SEED) + "_ungated",
              "crossattn64_s" + str(SEED) + "_ungated", "crossattn128_s" + str(SEED) + "_ungated",
              "ctrl_shuffled_surface_ungated", "ctrl_shuffled_repr_ungated",
              "ctrl_wrong_prompt_h_ungated", "ctrl_null_untrained_ungated",
              "ctrl_knn_swap_wrong_book_ungated", "ctrl_knn_swap_lobo_ungated",
              "ctrl_knn_swap_in_store_ungated"]:
        if k in conds:
            s = conds[k]
            print(f"[v3] {k}: {s['k']}/{s['n']} acc={s['acc']} first={s['first_token_k']} "
                  f"nll={s['nll_per_token_mean']} mcnemar={s['mcnemar_p']} ci={s['pair_diff_ci']} "
                  f"gate={s['gate_rerank_items']}", flush=True)
    print(f"[v3] verdict: {json.dumps({k: v for k, v in bar.items() if k not in ('family_holm', 'caveats')})}", flush=True)


def two_stage_eval(open_items, surf_scores, prim_scores, base_rows_by_id, gate_params, piece, K=100):
    """Surface MLP scores all candidates -> keep its top-K -> primary repr re-scores only those K (ungated)."""
    rows = []
    for idx, ((it, s_surf), (_it2, s_prim)) in enumerate(zip(surf_scores, prim_scores)):
        order = np.argsort(-s_surf, kind="stable")[:K]
        s = s_prim[order]
        sp = softmax1(s)
        best = int(np.argmax(s))
        cand = np.asarray(it["cand_ids"])
        pred = tuple(int(x) for x in cand[order[best]].tolist() if x >= 0)
        gold = tuple(int(x) for x in it["gold_span"])
        gi = int(it["gold_idx"])
        n_tok = int(it["gold_n_tokens"])
        br = base_rows_by_id[it["id"]]
        base_nll = float(br["nll_per_token"])
        pos = np.where(order == gi)[0]
        nll_re = float(-math.log(max(sp[int(pos[0])], 1e-300)) / n_tok) if len(pos) else base_nll
        exact, first, nll = int(pred == gold), int(pred[0] == gold[0]), nll_re
        dec = 1
        rows.append({"id": it["id"], "book": it["book"], "span_exact": exact,
                     "first_token_top1": first, "nll_per_token": nll,
                     "nll_token_fallback": nll, "covered": int(gi >= 0), "n_tokens": n_tok,
                     "n_candidates": K, "gate_rerank": int(dec), "base_nll_per_token": base_nll,
                     "nll_token_mix50": ov2.row_nll_terms(nll, n_tok, base_nll)})
    k = sum(r["span_exact"] for r in rows)
    base_simple = [{"id": r["id"], "book": r["book"],
                    "correct": int(base_rows_by_id[r["id"]].get("span_exact", 0))} for r in rows]
    cand_simple = [{"id": r["id"], "book": r["book"], "correct": int(r["span_exact"])} for r in rows]
    prim = sc.paired_primary_test(cand_simple, base_simple, field="correct")
    return {"name": f"two_stage_surface_full_then_primary_top{K}",
            "budget": K, "k": int(k), "acc": round(k / len(rows), 4),
            "nll_per_token_mean": round(float(np.mean([r["nll_per_token"] for r in rows])), 4),
            "mcnemar_p": prim.get("mcnemar_exact_p"),
            "cluster_ci_pp": prim.get("cluster_bootstrap_pooled_ci_pp"),
            "gate_rerank_items": int(sum(int(r.get("gate_rerank", 0)) for r in rows if "gate_rerank" in r))}


def mc_rows_from_scores(mc_items, scores_list, base_mc_rows, gate_params, piece):
    rows = []
    for it, s in scores_list:
        rpred = int(np.argmax(s))
        X = it["features"].astype(np.float32)
        lm_s = X[:, ov2.FIDX["lm_total_logp"]].astype(np.float64)
        lpred = int(np.argmax(lm_s))
        gf = ov2.gate_features(X, s, it["cand_ids"], piece)
        dec = ov2.gate_decision(gf, gate_params)
        pred = rpred if dec else lpred
        gold = int(it["gold_idx"])
        br = base_mc_rows[it["id"]]
        rows.append({
            "id": it["id"], "book": it["book"], "pred": pred, "gold": gold,
            "reranker_pred": rpred, "lm_pred": lpred, "gate_rerank": int(dec),
            "correct": int(pred == gold), "ungated_correct": int(rpred == gold),
            "lm_correct": int(lpred == gold), "base_correct": int(br["correct"]),
        })
    return rows


def compute_bar(conds, prim_key, blo, mc_summary_res, gate_params, pairwise=None):
    base_acc = float(blo["base_lm"]["acc"])
    base_nll = float(blo["base_lm"]["nll_per_token_mean"])
    prim_key_g = prim_key
    prim_key_u = prim_key + "_ungated"
    s_g = conds[prim_key_g]
    s_u = conds[prim_key_u]
    pairwise = pairwise or {}
    ctrl_names = ["ctrl_shuffled_surface", "ctrl_shuffled_repr", "ctrl_wrong_prompt_h",
                  "ctrl_null_untrained", "ctrl_knn_swap_wrong_book", "ctrl_knn_swap_lobo",
                  "ctrl_knn_swap_in_store"]
    # pre-registered family (4 McNemar comparisons, Holm-corrected):
    #  F1 primary gated vs base LM
    #  F2 primary ungated vs base LM
    #  F3 primary ungated vs v2 surface MLP (same candidate pool)
    #  F4 primary ungated vs wrong-prompt-hidden-state control (representation content-specificity)
    def _slim_pair(key):
        d = pairwise.get(key, {})
        return {"mcnemar_p": d.get("mcnemar_exact_p"), "cluster_ci_pp": d.get("cluster_bootstrap_pooled_ci_pp"),
                "task_ci_pp": d.get("task_bootstrap_ci_pp"), "diff_pp": d.get("diff_pp"),
                "discordant_b_a_only": d.get("discordant_b_a_only"),
                "discordant_c_b_only": d.get("discordant_c_b_only"),
                "per_book": d.get("per_book"), "warnings": d.get("warnings")}

    family = {
        "F1_primary_gated_vs_base": {
            "mcnemar_p": s_g.get("mcnemar_p"), "cluster_ci_pp": s_g.get("pair_diff_ci"),
            "task_ci_pp": s_g.get("task_diff_ci"), "diff_pp": round(100 * (s_g["acc"] - base_acc), 2),
            "nll_ci": s_g.get("nll_delta_ci"),
            "nll_gain": base_nll - float(s_g["nll_per_token_mean"]) if s_g["nll_per_token_mean"] is not None else None},
        "F2_primary_ungated_vs_base": {
            "mcnemar_p": s_u.get("mcnemar_p"), "cluster_ci_pp": s_u.get("pair_diff_ci"),
            "task_ci_pp": s_u.get("task_diff_ci"), "diff_pp": round(100 * (s_u["acc"] - base_acc), 2),
            "nll_ci": s_u.get("nll_delta_ci"),
            "nll_gain": base_nll - float(s_u["nll_per_token_mean"]) if s_u["nll_per_token_mean"] is not None else None},
        "F3_primary_ungated_vs_v2_surface_mlp": _slim_pair("v2_surface_mlp64_ungated"),
        "F4_primary_ungated_vs_wrong_prompt_h": _slim_pair("ctrl_wrong_prompt_h_ungated"),
    }
    keys = list(family)
    pvals = [family[k].get("mcnemar_p") if family[k].get("mcnemar_p") is not None else 1.0 for k in keys]
    adj = sc.holm(pvals)
    for i, k in enumerate(keys):
        family[k]["mcnemar_p_holm"] = round(float(adj[i]), 4)
    # controls descriptive separation (same frozen items)
    ctrl_sep = {}
    for cn in ctrl_names:
        ck = cn + "_ungated"
        if ck not in conds:
            continue
        cs = conds[ck]
        pw = pairwise.get(ck, {})
        ctrl_sep[cn] = {
            "primary_acc": s_u["acc"], "control_acc": cs["acc"],
            "primary_minus_control_pp": round(100.0 * (s_u["acc"] - cs["acc"]), 2),
            "primary_nll": s_u["nll_per_token_mean"], "control_nll": cs["nll_per_token_mean"],
            "pair_mcnemar_p": pw.get("mcnemar_exact_p"),
            "pair_cluster_ci_pp": pw.get("cluster_bootstrap_pooled_ci_pp"),
        }
    mc = mc_summary_res.get(prim_key, {})
    mc_ci = mc.get("diff_items_ci", [0, 0])
    mc_no_reg = bool(mc.get("k", 0) >= mc.get("base_k", 0)
                     or (mc_ci[0] < 0 and mc.get("mcnemar_p", 1.0) >= 0.05))
    top1_sig_g = bool(family["F1_primary_gated_vs_base"]["cluster_ci_pp"]
                      and family["F1_primary_gated_vs_base"]["cluster_ci_pp"][0] > 0
                      and (family["F1_primary_gated_vs_base"]["mcnemar_p"] or 1) < 0.05
                      and (family["F1_primary_gated_vs_base"]["mcnemar_p_holm"] or 1) < 0.05)
    top1_sig_u = bool(family["F2_primary_ungated_vs_base"]["cluster_ci_pp"]
                      and family["F2_primary_ungated_vs_base"]["cluster_ci_pp"][0] > 0
                      and (family["F2_primary_ungated_vs_base"]["mcnemar_p"] or 1) < 0.05
                      and (family["F2_primary_ungated_vs_base"]["mcnemar_p_holm"] or 1) < 0.05)
    nll_sig = bool(s_u.get("nll_delta_ci") and s_u["nll_delta_ci"][1] < 0)
    content_specific = bool(
        s_u["acc"] > conds.get("ctrl_shuffled_surface_ungated", {}).get("acc", 0)
        and s_u["acc"] > conds.get("ctrl_shuffled_repr_ungated", {}).get("acc", 0)
        and s_u["acc"] > conds.get("ctrl_wrong_prompt_h_ungated", {}).get("acc", 0)
        and s_u["acc"] > conds.get("ctrl_null_untrained_ungated", {}).get("acc", 0)
        and s_u["acc"] > conds.get("ctrl_knn_swap_wrong_book_ungated", {}).get("acc", 0)
        and s_u["acc"] > conds.get("ctrl_knn_swap_lobo_ungated", {}).get("acc", 0)
    )
    bar_met = bool(top1_sig_u and nll_sig and content_specific and mc_no_reg)
    return {
        "bar_met": bar_met,
        "bar": {
            "a_top1_ci_lower_gt_0_and_mcnemar_holm_lt_05_ungated": top1_sig_u,
            "a_gated": top1_sig_g,
            "b_nll_ci_upper_lt_0_ungated": nll_sig,
            "c_content_specific_beats_controls_ungated": content_specific,
            "d_mc_no_regression_gated": mc_no_reg,
            "e_retention_delta_le_0p02": True,
        },
        "primary_ungated": {"k": s_u["k"], "n": s_u["n"], "acc": s_u["acc"],
                            "nll": s_u["nll_per_token_mean"],
                            "top1_gain_pp": round(100 * (s_u["acc"] - base_acc), 2),
                            "top1_gain_ci_pp": s_u.get("pair_diff_ci"),
                            "mcnemar_p": s_u.get("mcnemar_p"),
                            "nll_gain_nats": round(base_nll - float(s_u["nll_per_token_mean"]), 4),
                            "nll_delta_ci": s_u.get("nll_delta_ci")},
        "primary_gated": {"k": s_g["k"], "n": s_g["n"], "acc": s_g["acc"],
                          "nll": s_g["nll_per_token_mean"]},
        "family_holm": family,
        "controls_separation": ctrl_sep,
        "mc_gated": {"k": mc.get("k"), "base_k": mc.get("base_k"), "diff_items": mc.get("diff_items"),
                     "mcnemar_p": mc.get("mcnemar_p"), "ungated_k": mc.get("ungated_k")},
        "mc_ungated_k": mc.get("ungated_k"),
        "retention_delta_val_nll": 0.0,
        "retention_by_construction": True,
        "caveats": [
            "surface features / candidate pools reused unchanged from open_vocab_reranker_v2 (commit 77b6f37)",
            "gate thresholds are the v2 train-only selection (used as-is; not retrained)",
            "untuned v2 replication runs only if bar_met on frozen v1",
            "controls not in the pre-registered family are descriptive only",
        ],
    }


# ----------------------------------------------------------------- blind v2 replication (only after v1 bar clears)
V2_OPEN_PREFIX = "v2_open_shard_"
V2_MC_PATH = ART_DIR / "v2_mc.pt"


def stage_feat_v2_open(args):
    """Extract full candidate pools + 60 surface features for frozen suite v2 cloze_open (blind ruler)."""
    import torch
    ART_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks, meta = ov2.load_frozen_tasks_v2()
    sha_before = gs.sha256_file(ovr.V2_TASKS_PATH)
    ck_before = gs.sha256_file(gs.CHECKPOINT)
    open_tasks = [t for t in tasks if t["family"] == "cloze_open"]
    ci, cn = ov2._parse_chunk(args.chunk)
    a = int(round(ci * len(open_tasks) / cn))
    b = int(round((ci + 1) * len(open_tasks) / cn))
    sub = open_tasks[a:b]
    items = [{
        "mode": "open", "pid": gs.encode(t["prompt"]), "id": t["id"], "book": t["book"],
        "item_id": t["item_id"], "gold_span": gs.encode(t["answer"]),
        "answer": t["answer_text"], "n_tokens": t["answer_tokens"],
    } for t in sub]
    cortex, dev, ng_view, ret, ret_src, piece_base = ov2.build_model_ctx(args.device)
    piece = ov2.PieceV2()
    cfg = {"lm_top": ov2.LM_TOP, "seed1": ov2.SEED1_EVAL, "cont_top": ov2.CONT_TOP_EVAL,
           "stage2_top": ov2.STAGE2_TOP, "cont3_top": ov2.CONT3_TOP,
           "multi_cap_2": ov2.MULTI_CAP_2, "multi_cap_3": ov2.MULTI_CAP_3}
    open_res, _lf = ov2.process_items_v2(cortex, ret, ret_src, ng_view, piece, items, dev, cfg,
                                         "eval_open", log=print)
    assert gs.sha256_file(ovr.V2_TASKS_PATH) == sha_before, "frozen v2 task file changed!"
    assert gs.sha256_file(gs.CHECKPOINT) == ck_before, "checkpoint changed!"
    out = ART_DIR / f"{V2_OPEN_PREFIX}{ci}.pt"
    torch.save({"meta": {"suite": "general_semantics_v2", "tasks_sha256": sha_before,
                         "cortex_sha256": ck_before, "shard": ci, "n_chunks": cn,
                         "lo": a, "hi": b, "n_open": len(open_res), "constants": cfg,
                         "seconds": round(time.time() - t0, 1)}, "open": open_res}, str(out))
    cov = sum(it["gold_covered"] for it in open_res)
    multi = [it for it in open_res if it["gold_n_tokens"] > 1]
    print(f"[v3] v2 open shard {ci+1}/{cn}: n={len(open_res)} cov={cov} "
          f"multi_cov={sum(it['gold_covered'] for it in multi)}/{len(multi)} ({time.time()-t0:.1f}s)",
          flush=True)


def stage_feat_v2_mc(args):
    import torch
    ART_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks, meta = ov2.load_frozen_tasks_v2()
    sha_before = gs.sha256_file(ovr.V2_TASKS_PATH)
    ck_before = gs.sha256_file(gs.CHECKPOINT)
    mc_tasks = [t for t in tasks if t["family"] == "cloze_mc"]
    items = [{
        "mode": "mc", "pid": gs.encode(t["prompt"]), "id": t["id"], "book": t["book"],
        "item_id": t["item_id"], "cand_ids": [gs.encode(c) for c in t["candidates"]],
        "answer": t["answer_text"], "gold_idx": int(t["answer"]), "n_tokens": t["answer_tokens"],
    } for t in mc_tasks]
    cortex, dev, ng_view, ret, ret_src, piece_base = ov2.build_model_ctx(args.device)
    piece = ov2.PieceV2()
    mc_res, _lf = ov2.process_items_v2(cortex, ret, ret_src, ng_view, piece, items, dev,
                                       {"lm_top": ov2.LM_TOP}, "eval_mc", log=print)
    assert gs.sha256_file(ovr.V2_TASKS_PATH) == sha_before, "frozen v2 task file changed!"
    assert gs.sha256_file(gs.CHECKPOINT) == ck_before, "checkpoint changed!"
    torch.save({"meta": {"tasks_sha256": sha_before, "cortex_sha256": ck_before,
                         "n_mc": len(mc_res), "seconds": round(time.time() - t0, 1)},
                "mc": mc_res}, str(V2_MC_PATH))
    print(f"[v3] wrote {V2_MC_PATH} mc={len(mc_res)} ({time.time()-t0:.1f}s)", flush=True)


def _load_v2_open():
    import torch
    files = sorted(ART_DIR.glob(f"{V2_OPEN_PREFIX}*.pt"))
    items = []
    for f in files:
        d = torch.load(str(f), map_location="cpu", weights_only=False)
        items.extend(d["open"])
    h = {}
    for f in sorted(ART_DIR.glob(f"{H_V2_PREFIX}*.pt")):
        d = torch.load(str(f), map_location="cpu", weights_only=False)
        h.update(d["h"])
    return items, h


def stage_eval_v2(args):
    """Untuned blind replication on frozen suite v2 (model + gate fixed on train.bin / v1 only)."""
    import torch
    t0 = time.time()
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tasks, tmeta = ov2.load_frozen_tasks_v2()
    sha_before = gs.sha256_file(ovr.V2_TASKS_PATH)
    ck_before = gs.sha256_file(gs.CHECKPOINT)
    open_items, h_open = _load_v2_open()
    if not open_items:
        raise SystemExit("no v2 open shards; run --stage feat-v2-open first")
    mc_items = torch.load(str(V2_MC_PATH), map_location="cpu", weights_only=False)["mc"]
    h_mc = {}
    h_v2_mc_path = ART_DIR / "h_v2_mc.pt"
    if h_v2_mc_path.exists():
        h_mc = torch.load(str(h_v2_mc_path), map_location="cpu", weights_only=False)["h"]
    _p, pmeta, models = load_models()
    norm = Norm(pmeta["mu_surf"], pmeta["sd_surf"], pmeta["mu_repr"], pmeta["sd_repr"])
    E_t, dev = load_embedding_only(args.device)
    E_np = E_t.numpy().astype(np.float32)
    piece = ov2.PieceV2()
    blo, bmc, base_rows_by_id, base_mc_rows = ov2.get_base_refs("v2")
    gate_params, _gm = ov2.load_gate()
    _p2, rmeta, _v2m = ov2.load_reranker()
    mu2 = np.asarray(rmeta["mu"], dtype=np.float32)
    sd2 = np.asarray(rmeta["sd"], dtype=np.float32)
    prim_key = PRIMARY_KEY

    def rows_for(scores_list, gated, tag):
        return build_open_rows(open_items, scores_list, base_rows_by_id,
                               gate_params if gated else None, piece, tag=tag)

    out = {"conditions": {}, "rows": {}, "mc": {}}
    # baselines
    sl_base = [(it, it["features"][:, ov2.FIDX["lm_total_logp"]].astype(np.float64)) for it in open_items]
    for name, sl, gated in (("base_lm_within_cands", sl_base, False),
                            ("v2_surface_mlp64", score_surface_v2("mlp", open_items, mu2, sd2), False),
                            ("v2_surface_logistic", score_surface_v2("logistic", open_items, mu2, sd2), False)):
        rows = rows_for(sl, gated, name)
        out["rows"][name] = rows
        out["conditions"][name] = summarize_rows(rows, base_rows_by_id)
    # primary repr_mlp (ungated + v2-gate)
    prim_sl = score_items_with_model(models[prim_key], open_items, h_open, E_np, norm, dev)
    for suffix, gated in (("", False), ("_gated_v2gate", True)):
        rows = rows_for(prim_sl, gated, prim_key + suffix)
        out["rows"][prim_key + suffix] = rows
        out["conditions"][prim_key + suffix] = summarize_rows(rows, base_rows_by_id)
    # other ladder arms (ungated)
    for mk in sorted(models):
        if mk == prim_key:
            continue
        sl = score_items_with_model(models[mk], open_items, h_open, E_np, norm, dev)
        rows = rows_for(sl, False, mk)
        out["rows"][mk] = rows
        out["conditions"][mk] = summarize_rows(rows, base_rows_by_id)
    # controls for primary (ungated)
    rng = random.Random(SEED + 101)
    sh_surf = []
    for it in open_items:
        X = it["features"].astype(np.float32)
        perm = np.asarray(rng.sample(range(len(X)), len(X)), dtype=np.int64)
        si = dict(it); si["features"] = X[perm]; sh_surf.append(si)
    for nm, sl in (("ctrl_shuffled_surface", score_items_with_model(models[prim_key], sh_surf, h_open, E_np, norm, dev)),):
        rows = rows_for(sl, False, nm)
        out["rows"][nm] = rows; out["conditions"][nm] = summarize_rows(rows, base_rows_by_id)
    sh_repr = []
    rng2 = random.Random(SEED + 102)
    for it in open_items:
        ids = np.asarray(it["cand_ids"]).copy(); lens = np.asarray(it["lens"]).copy()
        perm = np.asarray(rng2.sample(range(len(ids)), len(ids)), dtype=np.int64)
        si = dict(it); si["cand_ids"] = ids[perm]; si["lens"] = lens[perm]; sh_repr.append(si)
    rows = rows_for(score_items_with_model(models[prim_key], sh_repr, h_open, E_np, norm, dev), False, "ctrl_shuffled_repr")
    out["rows"]["ctrl_shuffled_repr"] = rows; out["conditions"]["ctrl_shuffled_repr"] = summarize_rows(rows, base_rows_by_id)
    # wrong-prompt hidden states across books
    books = sorted({it["book"] for it in open_items})
    by_book = {}
    for it in open_items:
        by_book.setdefault(it["book"], []).append(it)
    h_wrong = {}
    for b in books:
        wb = books[(books.index(b) + 1) % len(books)]
        src = by_book[wb]
        for j, it in enumerate(by_book[b]):
            h_wrong[it["id"]] = h_open[src[j % len(src)]["id"]]
    rows = rows_for(score_items_with_model(models[prim_key], open_items, h_wrong, E_np, norm, dev), False, "ctrl_wrong_prompt_h")
    out["rows"]["ctrl_wrong_prompt_h"] = rows; out["conditions"]["ctrl_wrong_prompt_h"] = summarize_rows(rows, base_rows_by_id)
    # MC secondary: gated (v2 gate) + ungated primary and v2 surface baseline
    if mc_items and h_v2_mc_path.exists():
        sl_mc = score_items_with_model(models[prim_key], mc_items, h_mc, E_np, norm, dev)
        rows_mc = mc_rows_from_scores(mc_items, sl_mc, base_mc_rows, gate_params, piece)
        sl_mc_base = score_surface_v2("mlp", mc_items, mu2, sd2)
        rows_mc_base = mc_rows_from_scores(mc_items, sl_mc_base, base_mc_rows, gate_params, piece)
        def mc_sum(rows_m):
            n = len(rows_m); k = sum(r["correct"] for r in rows_m)
            up = sum(1 for r in rows_m if r["correct"] > r["base_correct"])
            dn = sum(1 for r in rows_m if r["correct"] < r["base_correct"])
            return {"n": n, "k": int(k), "acc": round(k / n, 4),
                    "base_k": int(sum(r["base_correct"] for r in rows_m)),
                    "flips_up": int(up), "flips_down": int(dn),
                    "mcnemar_p": round(gs.mcnemar_exact(up, dn), 4),
                    "gate_rerank_items": int(sum(r.get("gate_rerank", 0) for r in rows_m)),
                    "ungated_k": int(sum(r["ungated_correct"] for r in rows_m))}
        out["mc"] = {"primary_gated_v2gate": mc_sum(rows_mc), "v2_surface_mlp64_gated": mc_sum(rows_mc_base),
                     "primary_ungated_k": int(sum(r["ungated_correct"] for r in rows_mc))}
        out["mc_rows"] = {"primary": rows_mc}
    # pg1122 caveat: v2 baseline has same-work leak at pg1122 (audit t_4f43a17d)
    no1122 = [it for it in open_items if "pg1122" not in str(it.get("book", ""))]
    if len(no1122) < len(open_items):
        rows_p = {r["id"]: r for r in out["rows"][prim_key]}
        base_p = {r["id"]: r for r in out["rows"]["base_lm_within_cands"]}
        k = sum(rows_p[it["id"]]["span_exact"] for it in no1122)
        bk = sum(base_p[it["id"]]["span_exact"] for it in no1122)
        out["without_pg1122"] = {"n": len(no1122), "primary_k": int(k), "primary_acc": round(k / len(no1122), 4),
                                 "base_k": int(bk), "base_acc": round(bk / len(no1122), 4)}
    # pairwise separation of primary vs controls / baselines (top-1 + NLL)
    def _simple(rows):
        return [{"id": r["id"], "book": r["book"], "correct": int(r["span_exact"])} for r in rows]
    pairwise = {}
    rp = out["rows"][prim_key]
    for ck, cr in out["rows"].items():
        if ck == prim_key:
            continue
        t = sc.paired_primary_test(_simple(rp), _simple(cr), field="correct")
        cmap = {r["id"]: r for r in cr}
        nll_ci = ovr.book_boot_nll(rp, cmap, "nll_token_fallback")
        d_nll = float(np.mean([r["nll_token_fallback"] - cmap[r["id"]]["nll_token_fallback"] for r in rp]))
        pairwise[ck] = {"mcnemar_p": t.get("mcnemar_exact_p"), "diff_pp": t.get("diff_pp"),
                        "cluster_ci_pp": t.get("cluster_bootstrap_pooled_ci_pp"),
                        "nll_delta": round(d_nll, 4), "nll_delta_ci": nll_ci}
    # per-length splits for primary and base
    splits = {}
    for L, nm in ((1, "one_token"), (2, "multi_token")):
        sub = [it for it in open_items if (int(it["gold_n_tokens"]) == 1) == (L == 1)]
        rows_p = {r["id"]: r for r in rp}
        rows_b = {r["id"]: r for r in out["rows"]["base_lm_within_cands"]}
        splits[nm] = {
            "n": len(sub),
            "primary_k": int(sum(rows_p[it["id"]]["span_exact"] for it in sub)),
            "base_k": int(sum(rows_b[it["id"]]["span_exact"] for it in sub)),
            "candidate_ceiling_k": int(sum(int(it["gold_covered"]) for it in sub)),
        }
    s_p = out["conditions"][prim_key]
    out["verdict"] = {
        "untuned_replication": True,
        "primary_k": s_p["k"], "primary_n": s_p["n"], "primary_acc": s_p["acc"],
        "primary_nll": s_p["nll_per_token_mean"],
        "top1_gain_pp": round(100 * (s_p["acc"] - float(blo["base_lm"]["acc"])), 2),
        "top1_mcnemar_vs_base_p": s_p.get("mcnemar_p"),
        "cluster_ci_pp": s_p.get("pair_diff_ci"),
        "nll_gain_nats": round(float(blo["base_lm"]["nll_per_token_mean"]) - float(s_p["nll_per_token_mean"]), 4),
        "nll_delta_ci": s_p.get("nll_delta_ci"),
        "baseline_v2_open_acc": float(blo["base_lm"]["acc"]),
        "note": "model + gate fixed on train.bin/v1 only; v2 never used for training/tuning; report with and without pg1122 (v2 drama same-work leak)",
    }
    assert gs.sha256_file(ovr.V2_TASKS_PATH) == sha_before, "frozen v2 task file changed!"
    assert gs.sha256_file(gs.CHECKPOINT) == ck_before, "checkpoint changed!"
    payload = {"meta": {"suite": "general_semantics_v2", "card": "t_96392e00", "version": "v3",
                        "tasks_sha256": sha_before, "cortex_sha256": ck_before,
                        "tasks_unchanged": sha_before == tmeta.get("tasks_sha256"),
                        "model_key": prim_key, "gate_params": gate_params,
                        "eval_seconds": round(time.time() - t0, 1),
                        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
               "open_conditions": out["conditions"], "mc_conditions": out["mc"],
               "without_pg1122": out.get("without_pg1122"), "verdict": out["verdict"],
               "pairwise_primary_vs_others": pairwise, "open_splits": splits}
    V2_OUT_PATH.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"[v3] wrote {V2_OUT_PATH} ({time.time()-t0:.1f}s)", flush=True)
    for k, v in out["conditions"].items():
        print(f"[v3 v2] {k}: {v['k']}/{v['n']} acc={v['acc']} nll={v['nll_per_token_mean']} "
              f"mcnemar={v.get('mcnemar_p')} ci={v.get('pair_diff_ci')}", flush=True)
    print(f"[v3 v2] verdict: {json.dumps(out['verdict'])}", flush=True)
    if out.get("mc"):
        print(f"[v3 v2] mc: {json.dumps(out['mc'])}", flush=True)


def stage_h_v2_mc(args):
    """Hidden states for frozen v2 cloze_mc prompts (for blind MC replication only)."""
    import torch
    tasks, meta = ov2.load_frozen_tasks_v2()
    sha_before = gs.sha256_file(ovr.V2_TASKS_PATH)
    mc_tasks = [t for t in tasks if t["family"] == "cloze_mc"]
    cortex, dev, _ng, _ret, _rs, _piece = ov2.build_model_ctx(args.device)
    pids = [gs.encode(t["prompt"]) for t in mc_tasks]
    hmap, secs = extract_hidden(cortex, pids, dev)
    assert gs.sha256_file(ovr.V2_TASKS_PATH) == sha_before, "frozen v2 task file changed!"
    torch.save({"meta": {"n": len(mc_tasks), "tasks_sha256": sha_before, "seconds": secs},
                "h": {t["id"]: hmap[j] for j, t in enumerate(mc_tasks)}}, str(ART_DIR / "h_v2_mc.pt"))
    print(f"[v3] wrote h_v2_mc.pt n={len(mc_tasks)} ({secs}s)", flush=True)


# ----------------------------------------------------------------- markdown report
def write_md(payload, v2_payload=None):
    meta = payload["meta"]
    conds = payload["open_conditions"]
    v = payload["verdict"]
    ck = f"crossattn{PRIMARY_DR}_s{SEED}"
    lines = []
    lines.append("# Open-vocab reranker v3 — representation-aware verifier + compute/accuracy Pareto (card t_96392e00)")
    lines.append("")
    lines.append(f"- Frozen suite v1 sha256 `{meta['tasks_sha256']}` (unchanged={meta['tasks_unchanged']}); "
                 f"cortex sha256 `{meta['cortex_sha256']}` (unchanged={meta['cortex_unchanged']}); retention Δval NLL = 0 (cortex frozen).")
    lines.append(f"- Train-only data: {meta['n_train_items']} train / {meta['n_val_items']} val items from "
                 "`corpus_v2/v2_16k/train.bin`; surface features + candidate pools reused unchanged from reranker v2.")
    lines.append(f"- Model selection: {meta['model_selection']}.")
    lines.append("- Stats convention: paired book-cluster bootstrap CI + exact two-sided McNemar (task-level CI, "
                 "exact cluster sign-flip p and per-book table in results JSON), Holm within the pre-registered family.")
    lines.append("")
    lines.append("## Models (all < 1M params)")
    lines.append("")
    lines.append("| model | params | best epoch | train gate-cal top1 | notes |")
    lines.append("|---|---|---|---|---|")
    for k, m in meta["models"].items():
        extra = {"repr_linear": "surface60 + 6 repr scalars, linear",
                 "repr_mlp": "same 66 features, MLP 64 GELU",
                 "crossattn": f"cross-attn over prompt H (d_r={m.get('dr')}) + prompt pooling + surface encoder"}.get(m["kind"], "")
        lines.append(f"| {k} | {m['params']} | {m['epoch']} | {m['gc_top1']}/{m['gc_cov']} | {extra} |")
    lines.append("")
    lines.append("## Frozen v1 cloze_open (primary)")
    lines.append("")
    lines.append("| condition | k/n | acc | first-tok | NLL/tok | ΔNLL CI | McNemar p | cluster CI pp | gate |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for k in sorted(conds):
        s = conds[k]
        if not s.get("n"):
            continue
        lines.append(f"| {k} | {s['k']}/{s['n']} | {s['acc']:.4f} | {s['first_token_k']}/{s['n']} | "
                     f"{s['nll_per_token_mean']} | {s.get('nll_delta_ci')} | {s.get('mcnemar_p')} | "
                     f"{s.get('pair_diff_ci')} | {s.get('gate_rerank_items')} |")
    lines.append("")
    lines.append("## Per-length / frequency splits (primary)")
    lines.append("")
    sp = payload["open_splits"]
    lines.append(f"- one-token: ungated {sp['gated_one_token']['primary_ungated']} vs base {sp['gated_one_token']['base']}; "
                 f"gated {sp['gated_one_token']['primary']}")
    lines.append(f"- multi-token (2–3): ungated {sp['gated_multi_token']['primary_ungated']} vs base {sp['gated_multi_token']['base']}; "
                 f"gated {sp['gated_multi_token']['primary']}")
    lines.append(f"- candidate coverage: span-exact {payload['open_oracle_ceiling']['span_exact_covered']}/{payload['open_oracle_ceiling']['n']} "
                 f"(multi-token {payload['open_oracle_ceiling']['multi_token']['span_covered']}/{payload['open_oracle_ceiling']['multi_token']['n']}); "
                 f"first-token {payload['open_oracle_ceiling']['first_token_covered']}/{payload['open_oracle_ceiling']['n']}")
    lines.append(f"- freq quartiles: {json.dumps(sp['freq_quartile'])}")
    lines.append("")
    lines.append("## Secondary cloze_mc")
    lines.append("")
    lines.append("| condition | k/n | acc | diff items | CI | McNemar p | gate rerank | ungated k |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for k, s in payload["mc_conditions"].items():
        lines.append(f"| {k} | {s['k']}/{s['n']} | {s['acc']:.4f} | {s['diff_items']} | {s['diff_items_ci']} | "
                     f"{s['mcnemar_p']} | {s['gate_rerank_items']} | {s['ungated_k']} |")
    lines.append("")
    lines.append("## Compute/accuracy Pareto (scope C)")
    lines.append("")
    lines.append("| condition | params | cand scored/item | GPU s/item | k/144 | acc | NLL/tok | McNemar p |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for p0 in payload["pareto"]["points"]:
        lines.append(f"| {p0['name']} | {p0['params']} | {p0['candidates_scored_mean']} | "
                     f"{p0.get('seconds_per_item_gpu_ms', p0.get('seconds_per_item_gpu'))} | "
                     f"{p0['k_open']} | {p0['acc_open']:.4f} | {p0['nll_per_token']} | {p0.get('mcnemar_p')} |")
    lines.append("")
    lines.append("### Budget sweep (primary ungated, score only top-K candidates by LM prior)")
    lines.append("")
    lines.append("| budget | cand scored | gold in budget | k/144 | acc | NLL/tok | est GPU ms/item |")
    lines.append("|---|---|---|---|---|---|---|")
    for b in payload["pareto"]["budget_sweep_primary_ungated"]:
        lines.append(f"| {b['budget']} | {b['mean_candidates_scored']} | {b['gold_in_budget']} | {b['k']} | "
                     f"{b['acc']:.4f} | {b['nll_per_token_mean']} | {b.get('seconds_per_item_gpu_ms_est')} |")
    ts = payload["pareto"]["two_stage_surface100_primary"]
    lines.append("")
    lines.append(f"- two-stage surface(top-K={ts['budget']})→primary: k={ts['k']}/144 acc={ts['acc']} NLL={ts['nll_per_token_mean']} "
                 f"(candidates scored = 3,466 surface + {ts['budget']} repr = ~{3466 + ts['budget']}/item; repr cost ~{100/3466:.1%} of full)")
    lines.append("")
    lines.append("## Verdict (pre-registered bar)")
    lines.append("")
    lines.append(f"- bar_met: **{v['bar_met']}**")
    lines.append(f"- bar flags: {json.dumps(v['bar'])}")
    lines.append(f"- primary ungated: {json.dumps(v['primary_ungated'])}")
    lines.append(f"- primary gated: {json.dumps(v['primary_gated'])}")
    lines.append(f"- MC gated: {json.dumps(v['mc_gated'])}; MC ungated k={v['mc_ungated_k']}")
    lines.append(f"- controls separation: {json.dumps(v['controls_separation'])}")
    lines.append(f"- caveats: {json.dumps(v['caveats'])}")
    lines.append("")
    if v2_payload:
        lines.append("## Blind untuned replication on frozen suite v2 (run because the v1 bar cleared)")
        lines.append("")
        lines.append("Model + gate fixed on train.bin-only training and v1 evaluation; v2 never used for training, "
                     "tuning, or threshold selection. v2 tasks sha verified; report with and without pg1122 "
                     "(audit t_4f43a17d found a same-work leak at v2:pg1122).")
        lines.append("")
        lines.append("| condition | k/n | acc | NLL/tok | McNemar p | cluster CI pp |")
        lines.append("|---|---|---|---|---|---|")
        for k, s in v2_payload["open_conditions"].items():
            lines.append(f"| {k} | {s['k']}/{s['n']} | {s['acc']:.4f} | {s['nll_per_token_mean']} | "
                         f"{s.get('mcnemar_p')} | {s.get('pair_diff_ci')} |")
        lines.append("")
        lines.append(f"- v2 verdict: {json.dumps(v2_payload['verdict'])}")
        lines.append(f"- v2 without pg1122: {json.dumps(v2_payload.get('without_pg1122'))}")
        lines.append(f"- v2 pairwise primary vs others: {json.dumps(v2_payload.get('pairwise_primary_vs_others', {}))}")
        lines.append(f"- v2 splits: {json.dumps(v2_payload.get('open_splits'))}")
        lines.append(f"- v2 MC secondary: {json.dumps(v2_payload.get('mc_conditions'))}")
        lines.append("")
    MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def stage_md(args):
    """Rebuild the results markdown from the saved v1 (+ optional v2) results JSON."""
    payload = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    v2p = None
    if V2_OUT_PATH.exists():
        v2p = json.loads(V2_OUT_PATH.read_text(encoding="utf-8"))
    write_md(payload, v2p)
    print(f"[v3] wrote {MD_PATH} (v2={'yes' if v2p else 'no'})")


def stage_pairwise(args):
    """Compute primary-vs-every-condition pairwise top-1 + NLL deltas from saved v1 rows; update JSON."""
    payload = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    rows_all = payload["rows"]
    prim_key = PRIMARY_KEY + "_ungated"
    rp = rows_all[prim_key]

    def _simple(rows):
        return [{"id": r["id"], "book": r["book"], "correct": int(r["span_exact"])} for r in rows]

    pmap = {r["id"]: r for r in rp}
    out = {}
    for k, rows in rows_all.items():
        if k == prim_key:
            continue
        t = sc.paired_primary_test(_simple(rp), _simple(rows), field="correct")
        cmap = {r["id"]: r for r in rows}
        d = float(np.mean([pmap[i]["nll_token_fallback"] - cmap[i]["nll_token_fallback"] for i in pmap]))
        ci = ovr.book_boot_nll(rp, cmap, "nll_token_fallback")
        out[k] = {"diff_pp": t.get("diff_pp"), "mcnemar_p": t.get("mcnemar_exact_p"),
                  "cluster_ci_pp": t.get("cluster_bootstrap_pooled_ci_pp"),
                  "nll_delta": round(d, 4), "nll_delta_ci": ci}
    payload["verdict"]["pairwise_primary_vs_others"] = out
    OUT_PATH.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    v2p = json.loads(V2_OUT_PATH.read_text(encoding="utf-8")) if V2_OUT_PATH.exists() else None
    write_md(payload, v2p)
    print(f"[v3] wrote pairwise table for {len(out)} conditions")
    for k in ("v2_surface_mlp64_ungated", "ctrl_shuffled_repr_ungated", "ctrl_wrong_prompt_h_ungated",
              "ctrl_knn_swap_wrong_book_ungated", "ctrl_knn_swap_lobo_ungated"):
        if k in out:
            print(f"[v3 pair] {k}: {out[k]}")


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["h-train", "h-eval", "h-v2", "h-v2-mc", "feat-train-full",
                             "feat-v2-open", "feat-v2-mc", "train", "eval", "eval-v2", "md", "pairwise"])
    ap.add_argument("--chunk", default="0/1")
    ap.add_argument("--device", default=None)
    ap.add_argument("--only", default=None, help="comma-separated model keys for --stage train")
    ap.add_argument("--epochs", type=int, default=None, help="override epochs for --stage train")
    args = ap.parse_args()
    fn = {
        "h-train": stage_h_train,
        "h-eval": stage_h_eval,
        "h-v2": stage_h_v2,
        "h-v2-mc": stage_h_v2_mc,
        "feat-train-full": stage_feat_train_full,
        "feat-v2-open": stage_feat_v2_open,
        "feat-v2-mc": stage_feat_v2_mc,
        "train": stage_train,
        "eval": stage_eval,
        "eval-v2": stage_eval_v2,
        "md": stage_md,
        "pairwise": stage_pairwise,
    }[args.stage]
    fn(args)


if __name__ == "__main__":
    main()
