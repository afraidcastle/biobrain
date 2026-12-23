"""plastic_8k_ext.py — episode/objective-reform extension of the 8k plastic pilot (t_b6002d79).

Same 8k backbone / config / data / budget (280.0M tokens = 68,359 steps x 4,096 tokens:
8 NTP windows + 2 x 1,024-token episodes, seed 20261224) as the parent pilot; the ONLY change
is the episode objective mixture (see episodes_8k_ext.py):

  p1_literal_only     = parent p1 run (parent episodes.npz, 100 % literal) — reused, not retrained
  p1_mixed            = p1 architecture + mixed episodes (50 % literal / 25 % paraphrase / 25 % role-binding)
  p1_random_episodes  = p1 architecture + random-target control episodes (no in-context support)
  p2_mixed            = optional p2 (generic fast-weight) + mixed episodes

Evaluated on the 8k development ruler v2 (frozen v1 families + recall_para + recall_role;
build_gs_8k_dev_v2.py). Parent p0/p0b/p2/p1 checkpoints from the parent bundle can be evaluated
on v2 too (p0 = no-memory baseline for recall_para).

Subcommands
  train      --arm {p1_mixed,p1_random_episodes,p2_mixed} [--resume] [--max-steps N] [--max-seconds S]
  val        --arm ...        trainer-val NLL on v2_8k/val.bin (fixed grid)
  eval       --arm {p1_literal_only,p1_mixed,p1_random_episodes,p2_mixed,p0,p0b,p2} [--plug ...]
  summarize  paired stats + pre-registered bars -> plastic_8k_ext_results.json/.md
  smoke      2-step GPU smoke per extension arm (<= 3 min) -> runs/plastic_8k_ext/smoke/
  sanity     tiny-model loss-decrease + per-variant CE / gate-gradient check on ext episodes
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import build_gs_8k_dev_v2 as B2  # noqa: E402
import episodes_8k_ext as E  # noqa: E402
import plastic_8k as p8  # noqa: E402
import stats_conventions as sc  # noqa: E402

ART_EXT = ROOT / "runs" / "plastic_8k_ext"
EVALS_EXT = ART_EXT / "evals"
VAL_EXT = ART_EXT / "val"
SMOKE_EXT = ART_EXT / "smoke"
OUT_JSON = ROOT / "plastic_8k_ext_results.json"
OUT_MD = ROOT / "plastic_8k_ext_results.md"
CONFIG_EXT = ROOT / "configs" / "plastic_8k_ext.json"

CARD = "t_b6002d79"
FAMILIES_V2 = tuple(B2.FAMILIES_V2)
EXT_PRIMARY_FAMILY = "recall_para"
ABSTRACT_FAMILY = "recall_role"
PARENT_PRIMARY = "recall_far"
HARM_FAMILIES = ("cloze_open", "cloze_mc", "recall_near", "recall_far")

# extension training arms: name -> (model arm, episode plan mode)
EXT_ARMS = {
    "p1_mixed": {"model_arm": "p1", "plan": "mixed",
                 "desc": "p1 plastic architecture + literal/paraphrase/abstract episodes (50/25/25)"},
    "p1_random_episodes": {"model_arm": "p1", "plan": "random",
                           "desc": "p1 architecture + random-target control episodes (no in-context support)"},
    "p2_mixed": {"model_arm": "p2", "plan": "mixed",
                 "desc": "optional: p2 generic fast-weight ablation + mixed episodes"},
}
# eval-only aliases for checkpoints trained by the parent pilot (parent bundle, runs/plastic_8k/<arm>)
EVAL_ALIASES = {
    "p1_literal_only": {"model_arm": "p1", "ckpt_arm": "p1",
                        "desc": "parent p1 run = p1 trained on 100 % literal episodes (reused, not retrained)"},
    "p0": {"model_arm": "p0", "ckpt_arm": "p0", "desc": "parent plain baseline"},
    "p0b": {"model_arm": "p0b", "ckpt_arm": "p0b", "desc": "parent parameter-matched plain baseline"},
    "p2": {"model_arm": "p2", "ckpt_arm": "p2", "desc": "parent generic fast-weight ablation"},
}
EVAL_NAMES = tuple(list(EXT_ARMS) + list(EVAL_ALIASES))
REQUIRED_EVALS = ("p1_literal_only", "p1_mixed", "p1_random_episodes")
OPTIONAL_EVALS = ("p0", "p0b", "p2", "p2_mixed")

PLUGS_EXT = {"p1_mixed": ("gateoff", "gate1", "stateoff", "randomwrite"),
             "p2_mixed": ("stateoff", "randomwrite")}

# confirmatory comparison family (Holm m=4): (a, b, family, role)
CONFIRM_COMPARISONS = (
    ("p1_mixed", "p1_literal_only", EXT_PRIMARY_FAMILY, "c1_primary_paraphrase_vs_literal"),
    ("p1_mixed", "p1_random_episodes", EXT_PRIMARY_FAMILY, "c2_primary_paraphrase_vs_random"),
    ("p1_mixed", "p1_literal_only", ABSTRACT_FAMILY, "c3_abstract_vs_literal"),
    ("p1_mixed", "p1_literal_only", PARENT_PRIMARY, "c4_literal_recall_retention"),
)


def now_utc() -> str:
    return p8.now_utc()


def parent_ckpt_dirs(arm: str):
    """Candidate parent-checkpoint directories (merged dir, sibling parent bundle, shared root)."""
    return [p8.ART / arm,
            ROOT / "runs" / "plastic_8k" / arm,
            ROOT.parent / "plastic_8k" / "runs" / "plastic_8k" / arm,
            ROOT.parent / "runs" / "plastic_8k" / arm]


def ckpt_for(name: str):
    if name in EXT_ARMS:
        return ART_EXT / name / "ckpt.pt", EXT_ARMS[name]["model_arm"]
    if name in EVAL_ALIASES:
        al = EVAL_ALIASES[name]
        dirs = parent_ckpt_dirs(al["ckpt_arm"])
        for d in dirs:
            if (d / "ckpt.pt").exists():
                return d / "ckpt.pt", al["model_arm"]
        return dirs[0] / "ckpt.pt", al["model_arm"]
    raise ValueError(f"unknown arm/alias {name}")


def plan_path_for(plan_mode: str) -> Path:
    return E.PLAN_MIXED if plan_mode == "mixed" else E.PLAN_RANDOM


def ext_plan():
    plan = E.load_plan(E.PLAN_MIXED)
    return plan


# ====================================================================== training
def train_cmd(args):
    name = args.arm
    if name not in EXT_ARMS:
        raise ValueError(name)
    spec = EXT_ARMS[name]
    model_arm = spec["model_arm"]
    ART_EXT.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir) if args.out_dir else (ART_EXT / name)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(args.device)
    p8.seed_all(p8.SEED)
    win = p8.load_windows()
    plan = E.load_plan(plan_path_for(spec["plan"]))
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    model, cfg = p8.build_model(model_arm, tiny=bool(args.tiny), seed=p8.SEED, device=device)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied embedding/head weights expected")
    opt = torch.optim.AdamW(model.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2), weight_decay=p8.WD)
    target_steps = int(args.max_steps) if args.max_steps else int(p8.STEPS)
    state = {"arm": name, "model_arm": model_arm, "ep_plan": spec["plan"], "step": 0,
             "target_steps": target_steps, "completed": False, "history": [],
             "train_seconds": 0.0, "tokens_seen": 0, "seed": p8.SEED, "tokens_per_step": p8.TOKENS_PER_STEP,
             "n_params": model.num_params(), "n_added_params": model.n_added_params(),
             "from_scratch": True, "init": "random (seed_all(SEED) before PlasticLM construction)"}
    ckpt_path = out_dir / "ckpt.pt"
    log_path = out_dir / "train_log.jsonl"
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if ck.get("opt") is not None:
            opt.load_state_dict(ck["opt"])
        state = ck["state"]
        print(f"[p8ext-train] resumed {name} step={state['step']}/{state['target_steps']}", flush=True)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    (out_dir / "run_meta.json").write_text(json.dumps({
        "arm": name, "model_arm": model_arm, "config": cfg, "params": model.num_params(),
        "added_params": model.n_added_params(), "seed": p8.SEED, "steps": target_steps,
        "tokens_per_step": p8.TOKENS_PER_STEP, "tokens_total": target_steps * p8.TOKENS_PER_STEP,
        "lr": p8.LR, "warmup": p8.WARMUP, "wd": p8.WD, "episode_beta": p8.EP_BETA,
        "ep_plan": spec["plan"], "ep_plan_path": str(plan_path_for(spec["plan"]).relative_to(ROOT)).replace("\\", "/"),
        "ep_plan_sha256": p8.sha_or_none(plan_path_for(spec["plan"])),
        "variant_counts": plan["meta"]["variant_counts"], "from_scratch": True,
        "device": str(device), "started": now_utc()}, indent=1), encoding="utf-8")
    print(f"[p8ext-train] arm={name} model_arm={model_arm} plan={spec['plan']} params={model.num_params()} "
          f"added={model.n_added_params()} steps={state['target_steps']} device={device} "
          f"max_seconds={args.max_seconds} tiny={bool(args.tiny)}", flush=True)
    val_mm = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    val_starts = p8.val_starts_grid(len(val_mm))
    steps_data = win["steps_data"]
    t0 = time.time()
    run_t0 = t0
    log_every = int(args.log_every)
    val_every = int(args.val_every)
    while state["step"] < state["target_steps"]:
        if args.max_seconds and (time.time() - run_t0) >= float(args.max_seconds):
            break
        s = int(state["step"])
        lr = p8.lr_at_step(s) if not args.tiny else p8.LR
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        ep_streams = E.episodes_for_step(mm, plan, s % int(plan["meta"]["steps"]))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, info = p8.train_step_loss(model, mm, steps_data[s % len(steps_data)], None, s, device,
                                            ep_streams=ep_streams)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
        opt.step()
        state["step"] = s + 1
        state["tokens_seen"] = int(state["step"]) * p8.TOKENS_PER_STEP
        if not math.isfinite(float(info["loss"])):
            (out_dir / "train.json").write_text(json.dumps({**state, "diverged_at": state["step"]}), encoding="utf-8")
            raise RuntimeError(f"non-finite loss at step {state['step']}")
        if state["step"] % log_every == 0 or state["step"] == 1 or state["step"] == state["target_steps"]:
            rec = {"step": state["step"], "lr": round(lr, 7), "elapsed_s": round(time.time() - t0, 1),
                   "tok_per_s": round(state["tokens_seen"] / max(time.time() - run_t0, 1e-6), 1), **info}
            state["history"].append(rec)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[p8ext-train] {name} step={state['step']}/{state['target_steps']} loss={info['loss']:.4f} "
                  f"ntp={info['ce_ntp']:.4f} ep={info['ce_ep']:.4f} kinds={info.get('per_kind')} "
                  f"({rec['elapsed_s']}s)", flush=True)
        if val_every > 0 and state["step"] % val_every == 0 and state["step"] < state["target_steps"]:
            ev = p8.eval_val_nll(model, val_mm, val_starts, device)
            rec = {"type": "val", "step": state["step"], **ev, "elapsed_s": round(time.time() - t0, 1)}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[p8ext-val] {name} step={state['step']} val_nll={ev['val_nll']:.4f} top1={ev['val_top1']:.4f}", flush=True)
        if state["step"] % p8.CKPT_EVERY == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            p8.save_ckpt(ckpt_path, model, opt, state)
            t0 = time.time()
            print(f"[p8ext-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    p8.save_ckpt(ckpt_path, model, opt, state if not state["completed"] else {**state, "opt_saved": False})
    out = {
        "created_utc": now_utc(), "arm": name, "model_arm": model_arm, "ep_plan": spec["plan"],
        "config": cfg, "completed": bool(state["completed"]), "step": int(state["step"]),
        "target_steps": int(state["target_steps"]), "tokens_seen": int(state["tokens_seen"]),
        "tokens_target": int(state["target_steps"]) * p8.TOKENS_PER_STEP,
        "train_seconds": round(float(state["train_seconds"]), 2),
        "tok_per_s": round(float(state["tokens_seen"]) / max(float(state["train_seconds"]), 1e-9), 1),
        "n_params": model.num_params(), "n_added_params": model.n_added_params(),
        "seed": p8.SEED, "lr": p8.LR, "warmup": p8.WARMUP, "episode_beta": p8.EP_BETA,
        "from_scratch": True, "history": state["history"], "ckpt_sha256": p8.sha_or_none(ckpt_path),
        "train_bin_sha256": p8.sha_or_none(p8.TRAIN_BIN), "windows_sha256": p8.sha_or_none(p8.WINDOWS_PATH),
        "ep_plan_sha256": p8.sha_or_none(plan_path_for(spec["plan"])),
    }
    (out_dir / "train.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8ext-train] {name} step={state['step']}/{state['target_steps']} completed={out['completed']} "
          f"tok/s={out['tok_per_s']} wrote {out_dir / 'train.json'}", flush=True)
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ====================================================================== eval / val
def eval_tag_v2(name: str, plug=None):
    return f"eval_v2_{name}" + (f"__plug_{plug}" if plug else "")


def load_ckpt_model(name: str, device):
    ckpt_path, model_arm = ckpt_for(name)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"missing checkpoint {ckpt_path}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not ck["state"].get("completed", False):
        raise RuntimeError(f"{name} training not completed at step {ck['state'].get('step')}")
    cfg = ck["config"]
    model = p8.PlasticLM(cfg)
    model.load_state_dict(ck["model"])
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    model = model.to(device).eval()
    return model, cfg, ck, ckpt_path


def eval_cmd(args):
    name = args.name
    if name not in EVAL_NAMES:
        raise ValueError(name)
    plug = args.plug
    if plug is not None:
        mname = EXT_ARMS[name]["model_arm"] if name in EXT_ARMS else EVAL_ALIASES[name]["model_arm"]
        if plug not in p8.PLUGS.get(mname, ()):
            raise ValueError(f"plug {plug} not registered for arm {mname}")
    EVALS_EXT.mkdir(parents=True, exist_ok=True)
    out_path = EVALS_EXT / f"{eval_tag_v2(name, plug)}.json"
    if out_path.exists() and not args.force:
        print(f"[p8ext-eval] exists, skipping {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))
    device = p8.device_of(args.device)
    model, cfg, ck, ckpt_path = load_ckpt_model(name, device)
    tasks, meta, by_fam, tsha = B2.load_v2()
    scorer = p8.StreamScorer(model, device, plug=plug, use_amp=not bool(args.no_amp))
    t0 = time.time()
    fams = {}
    for fam in FAMILIES_V2:
        fams[fam] = p8.eval_family(scorer, by_fam[fam], fam)
        print(f"[p8ext-eval] {name}{'@' + plug if plug else ''} {fam}: {fams[fam]['summary']} "
              f"({fams[fam]['elapsed_s']}s)", flush=True)
    out = {
        "schema": "plastic_8k_ext_eval_v2", "created_utc": now_utc(), "arm": name,
        "model_arm": EXT_ARMS[name]["model_arm"] if name in EXT_ARMS else EVAL_ALIASES[name]["model_arm"],
        "plug": plug, "config": cfg, "params": model.num_params(), "added_params": model.n_added_params(),
        "checkpoint": str(ckpt_path), "checkpoint_sha256": p8.sha_or_none(ckpt_path),
        "train_step": int(ck["state"].get("step", -1)),
        "tasks_sha256": tsha, "dev_meta_schema": meta["schema"], "v1_tasks_sha256": meta["v1_tasks_sha256"],
        "families": fams, "elapsed_s": round(time.time() - t0, 1), "device": str(device),
        "amp": not bool(args.no_amp) and device.type == "cuda",
        "plug_description": {"gateoff": "P1 coincidence gate eta := 0 (no writes, state stays zero)",
                             "gate1": "P1 coincidence gate eta := 1",
                             "stateoff": "streaming state reset to zero at every 256-token chunk boundary",
                             "randomwrite": "learned gates, v vectors permuted within each chunk (rw seed 777+chunk)",
                             }.get(plug, "learned"),
    }
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8ext-eval] wrote {out_path} ({out['elapsed_s']}s)", flush=True)
    return out


def val_cmd(args):
    name = args.arm
    VAL_EXT.mkdir(parents=True, exist_ok=True)
    out_path = VAL_EXT / f"val_{name}.json"
    if out_path.exists() and not args.force:
        print(f"[p8ext-val] exists, skipping {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))
    device = p8.device_of(args.device)
    model, cfg, ck, ckpt_path = load_ckpt_model(name, device)
    val_mm = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    starts = p8.val_starts_grid(len(val_mm))
    t0 = time.time()
    ev = p8.eval_val_nll(model, val_mm, starts, device)
    bpt = float(json.loads(p8.CORPUS_META.read_text(encoding="utf-8")).get("bytes_per_token", 3.705))
    out = {"schema": "plastic_8k_ext_val_v1", "created_utc": now_utc(), "arm": name,
           "step": int(ck["state"].get("step", -1)), "checkpoint_sha256": p8.sha_or_none(ckpt_path),
           "val_nll": round(ev["val_nll"], 6), "val_top1": round(ev["val_top1"], 5),
           "val_bpb": round(ev["val_nll"] / math.log(2) / bpt, 5), "n_tokens": ev["n_tokens"],
           "val_eval_batches": p8.VAL_EVAL_BATCHES, "val_batch": p8.VAL_BATCH, "val_ctx": p8.CTX,
           "val_bin_sha256": p8.sha_or_none(p8.VAL_BIN), "elapsed_s": round(time.time() - t0, 1)}
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8ext-val] {name} val_nll={out['val_nll']:.5f} bpb={out['val_bpb']:.4f} ({out['elapsed_s']}s)", flush=True)
    return out


# ======================================================================== stats
def _rows(ev, fam):
    return ev["families"][fam]["rows"]


def _cleared(pt, ci_cl, ci_task, p_adj, improving):
    ci_cl_excl = (ci_cl[0] > 0) if improving else (ci_cl[1] < 0)
    ci_task_excl = (ci_task[0] > 0) if improving else (ci_task[1] < 0)
    return bool(improving and ci_cl_excl and ci_task_excl and p_adj < 0.05), bool(ci_cl_excl), bool(ci_task_excl)


def summarize_cmd(args=None):
    evs = {}
    for name in EVAL_NAMES:
        p = EVALS_EXT / f"{eval_tag_v2(name)}.json"
        if p.exists():
            evs[name] = json.loads(p.read_text(encoding="utf-8"))
    missing = [n for n in REQUIRED_EVALS if n not in evs]
    if missing:
        raise FileNotFoundError(f"missing required v2 evals: {missing}")
    plug_evs = {}
    for name, plugs in PLUGS_EXT.items():
        for plug in plugs:
            p = EVALS_EXT / f"{eval_tag_v2(name, plug)}.json"
            if p.exists():
                plug_evs[(name, plug)] = json.loads(p.read_text(encoding="utf-8"))
    tasks, meta, by_fam, tsha = B2.load_v2()
    rel_by_id = {t["id"]: t.get("relation", "n/a") for t in by_fam[EXT_PRIMARY_FAMILY]}

    res = {"schema": "plastic_8k_ext_results_v1", "created_utc": now_utc(), "card": CARD,
           "seed": p8.SEED, "single_seed_pilot": True, "protocol": "plastic_8k_ext_protocol.md",
           "parent_protocol": "plastic_8k_protocol.md",
           "v2_tasks_sha256": tsha, "v1_tasks_sha256": meta["v1_tasks_sha256"],
           "extension_primary_family": EXT_PRIMARY_FAMILY, "abstract_family": ABSTRACT_FAMILY,
           "reused_parent_arms": {"p1_literal_only": "parent p1 (100% literal episodes, same architecture/budget)"},
           "arms_present": sorted(evs.keys()), "arms": {}}
    for name, ev in evs.items():
        vp = VAL_EXT / f"val_{name}.json"
        res["arms"][name] = {
            "config": ev["config"], "params": ev["params"], "added_params": ev["added_params"],
            "checkpoint_sha256": ev.get("checkpoint_sha256"), "train_step": ev.get("train_step"),
            "val": (json.loads(vp.read_text(encoding="utf-8")) if vp.exists() else None),
            "summaries": {fam: ev["families"][fam]["summary"] for fam in FAMILIES_V2},
            "ep_plan": EXT_ARMS[name]["plan"] if name in EXT_ARMS else None,
        }

    # ---- confirmatory family (Holm m = 4)
    comp = {}
    raw_ps = []
    for a, b, fam, role in CONFIRM_COMPARISONS:
        if a not in evs or b not in evs:
            continue
        pt = sc.paired_primary_test(_rows(evs[a], fam), _rows(evs[b], fam), field="correct",
                                    cluster_key="book", n_boot=4000, seed=1234)
        ct = p8.cont_pair_test(_rows(evs[a], fam), _rows(evs[b], fam), field="nll_per_token")
        comp[f"{a}_vs_{b}_{fam}"] = {"role": role, "a": a, "b": b, "family": fam, "top1": pt, "nll": ct}
        raw_ps.append(pt["mcnemar_exact_p"])
    adjs = sc.holm(raw_ps)
    for key, p_adj in zip(list(comp.keys()), adjs):
        rec = comp[key]
        pt = rec["top1"]
        improving = pt["diff_pp"] > 0
        cleared, cl_excl, tk_excl = _cleared(pt, pt["cluster_bootstrap_pooled_ci_pp"],
                                             pt["task_bootstrap_ci_pp"], float(p_adj), improving)
        rec["holm_adjusted_p"] = round(float(p_adj), 6)
        rec["ci_cluster_excludes_zero"] = cl_excl
        rec["ci_task_excludes_zero"] = tk_excl
        rec["cleared_gain"] = cleared
        rec["direction"] = "gain" if improving else ("loss" if pt["diff_pp"] < 0 else "tie")
    res["confirmatory"] = {"comparisons": comp, "holm_m": len(comp),
                           "endpoint": "top-1 paired: book-cluster + task bootstrap 95% CI, exact two-sided McNemar, Holm"}

    # ---- paraphrase breakdown by relation type (morphological / orthographic / synonym)
    rel_out = {}
    for name, ev in evs.items():
        by_rel = {}
        for r in _rows(ev, EXT_PRIMARY_FAMILY):
            k = rel_by_id.get(r["id"], "n/a")
            d = by_rel.setdefault(k, {"n": 0, "correct": 0})
            d["n"] += 1
            d["correct"] += int(r["correct"])
        for k, d in by_rel.items():
            d["acc"] = round(d["correct"] / max(d["n"], 1), 4)
        rel_out[name] = by_rel
    res["recall_para_by_relation"] = rel_out

    # ---- no-harm checks: p1_mixed vs p1_literal_only and vs p1_random_episodes, Holm m=2 per family
    harms = {}
    for fam in HARM_FAMILIES:
        fr = {}
        ps = []
        keys = []
        for b in ("p1_literal_only", "p1_random_episodes"):
            if b not in evs:
                continue
            pt = sc.paired_primary_test(_rows(evs["p1_mixed"], fam), _rows(evs[b], fam), field="correct",
                                        cluster_key="book", n_boot=4000, seed=1234)
            ct = p8.cont_pair_test(_rows(evs["p1_mixed"], fam), _rows(evs[b], fam), field="nll_per_token")
            fr[b] = {"top1": pt, "nll": ct}
            ps.append(pt["mcnemar_exact_p"])
            keys.append(b)
        adjs = sc.holm(ps) if ps else []
        for b, pa in zip(keys, adjs):
            ci = fr[b]["top1"]["cluster_bootstrap_pooled_ci_pp"]
            fr[b]["holm_mcnemar_p"] = round(float(pa), 6)
            fr[b]["harm"] = bool(ci[1] < 0 and pa < 0.05)
            fr[b]["gain"] = bool(ci[0] > 0 and pa < 0.05)
        harms[fam] = fr
    # lm_block BPB
    lm = {}
    for b in ("p1_literal_only", "p1_random_episodes"):
        if b not in evs:
            continue
        ct = p8.cont_pair_test(_rows(evs["p1_mixed"], "lm_block"), _rows(evs[b], "lm_block"), field="bpb")
        ma = {r["id"]: r for r in _rows(evs["p1_mixed"], "lm_block")}
        mb = {r["id"]: r for r in _rows(evs[b], "lm_block")}
        ids = sorted(i for i in ma if i in mb)
        nt = sum(ma[i]["n_tokens"] for i in ids)
        pooled = sum(ma[i]["nll"] - mb[i]["nll"] for i in ids) / max(nt, 1)
        ci = ct["cluster_bootstrap_ci"]
        lm[b] = {"bpb_diff_mean_block": ct["mean_diff"],
                 "bpb_diff_pooled": round(pooled / math.log(2) / meta["bytes_per_token"], 6),
                 "ci_block_bootstrap": ci, "n_blocks": ct["n"],
                 "harm": bool(ci[0] > 0), "gain": bool(ci[1] < 0)}
    res["mixed_no_harm"] = {"families": harms, "lm_block": lm,
                            "convention": "harm iff cluster-CI entirely < 0 and Holm(m=2) McNemar p<.05 (lm_block: block-bootstrap CI lower bound > 0)"}

    # ---- MDE at observed p1_literal_only rates
    mde_obs = {}
    base_name = "p1_literal_only"
    for fam in FAMILIES_V2:
        if fam == "lm_block":
            continue
        sm = evs[base_name]["families"][fam]["summary"]
        p = sm.get("acc", 0.0)
        mde_obs[fam] = {"base_arm": base_name, "base_acc": p, "n": sm["n"], "mde_pp": sc.mde_pp(p, sm["n"])}
    res["mde_observed_literal_only"] = mde_obs

    # ---- plug-in controls
    plugs_out = {}
    for (name, plug), pev in plug_evs.items():
        rec = {"summaries": {fam: pev["families"][fam]["summary"] for fam in FAMILIES_V2}}
        for fam in (EXT_PRIMARY_FAMILY, ABSTRACT_FAMILY, PARENT_PRIMARY, "cloze_open", "cloze_mc", "recall_near"):
            pt = sc.paired_primary_test(_rows(evs[name], fam), _rows(pev, fam), field="correct",
                                        cluster_key="book", n_boot=4000, seed=1234)
            ct = p8.cont_pair_test(_rows(evs[name], fam), _rows(pev, fam), field="nll_per_token")
            rec[f"{fam}_learned_vs_plug"] = {"top1": pt, "nll": ct}
        ct = p8.cont_pair_test(_rows(evs[name], "lm_block"), _rows(pev, "lm_block"), field="bpb")
        rec["lm_block_learned_vs_plug"] = ct
        plugs_out[f"{name}@{plug}"] = rec
    res["plugs"] = plugs_out

    # ---- bars / verdict
    c1 = comp.get("p1_mixed_vs_p1_literal_only_recall_para", {})
    c2 = comp.get("p1_mixed_vs_p1_random_episodes_recall_para", {})
    c3 = comp.get("p1_mixed_vs_p1_literal_only_recall_role", {})
    c4 = comp.get("p1_mixed_vs_p1_literal_only_recall_far", {})
    h1 = bool(c1.get("cleared_gain") and c2.get("cleared_gain"))
    role_learned = bool(c3.get("cleared_gain"))
    harm_fams = []
    for fam, fr in harms.items():
        for b, rec in fr.items():
            if rec.get("harm"):
                harm_fams.append(f"{fam} vs {b}")
    harm_lm = [f"lm_block vs {b}" for b, rec in lm.items() if rec.get("harm")]
    harm_present = bool(harm_fams or harm_lm)
    if h1 and not harm_present:
        verdict = "PILOT_POSITIVE_PENDING_REPLICATION"
    elif h1 and harm_present:
        verdict = "PILOT_POSITIVE_WITH_HARM"
    elif harm_present:
        verdict = "HARM"
    else:
        verdict = "NULL"
    bars = {
        "primary_comparison": "p1_mixed vs p1_literal_only on recall_para top-1 (+ vs p1_random_episodes)",
        "h1_paraphrase_reform_beats_literal": h1,
        "c1_cleared": bool(c1.get("cleared_gain")),
        "c2_cleared": bool(c2.get("cleared_gain")),
        "abstract_mechanism_learned_c3": role_learned,
        "c3_cleared": bool(c3.get("cleared_gain")),
        "literal_recall_retention_c4_cleared": bool(c4.get("cleared_gain")),
        "harm_present": harm_present, "harm_families": harm_fams + harm_lm,
        "verdict": verdict,
        "verdict_note": ("single-seed pilot (seed 20261224): a positive must replicate at seed 20261225 with the "
                         "frozen v2 ruler and code before any claim; honest negative is accepted"),
    }
    res["bars"] = bars
    OUT_JSON.write_text(json.dumps(res, indent=1), encoding="utf-8")
    OUT_MD.write_text(render_results_md(res, evs, meta), encoding="utf-8")
    print(f"[p8ext-sum] verdict={verdict} h1={h1} c3={c3.get('cleared_gain')} "
          f"p1_mixed-p1_literal_only recall_para={c1.get('top1', {}).get('diff_pp')}pp wrote {OUT_JSON.name}", flush=True)
    return res


def render_results_md(res, evs, meta):
    L = []
    L.append("# Plastic 8k extension results — paraphrased/abstract episodes (card t_b6002d79)\n")
    L.append(f"_created {res['created_utc']} · single seed {res['seed']} · 8k development ruler v2 "
             f"({meta['n_tasks']} tasks, sha `{meta['tasks_sha256'][:16]}`; v1 subset sha "
             f"`{meta['v1_tasks_sha256'][:16]}`) — NOT the frozen 16k suite_\n")
    b = res["bars"]
    L.append("## Verdict\n")
    L.append(f"- verdict: **{b['verdict']}** — {b['verdict_note']}")
    L.append(f"- H1 (p1_mixed beats p1_literal_only on `recall_para`, also beats p1_random_episodes): {b['h1_paraphrase_reform_beats_literal']} "
             f"(c1={b['c1_cleared']}, c2={b['c2_cleared']})")
    L.append(f"- abstract/role-binding mechanism learned (c3): {b['abstract_mechanism_learned_c3']}")
    L.append(f"- literal recall retention (c4): {b['literal_recall_retention_c4_cleared']}")
    L.append(f"- no-harm (cloze_open/cloze_mc/recall_near/recall_far/lm_block): {not b['harm_present']} "
             f"(harm: {b['harm_families']})\n")
    L.append("## Arm summaries\n")
    L.append("| arm | params | cloze_open | cloze_mc | recall_far | recall_near | recall_para | recall_role | lm_block BPB | val NLL |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for name in res["arms_present"]:
        s = res["arms"][name]["summaries"]
        v = res["arms"][name]["val"]

        def cn(f, k="correct"):
            return f"{s[f].get(k, 0)}/{s[f].get('n', 0)}"
        L.append(f"| {name} | {res['arms'][name]['params']:,} | {cn('cloze_open')} | "
                 f"{cn('cloze_mc')} | {cn('recall_far')} | "
                 f"{cn('recall_near')} | "
                 f"{cn('recall_para')} | "
                 f"{cn('recall_role')} | {float(s['lm_block'].get('bpb', float('nan'))):.4f} | "
                 f"{('%.4f' % v['val_nll']) if v else 'n/a'} |")
    L.append("\n## Confirmatory comparisons (Holm m=%d)\n" % res["confirmatory"]["holm_m"])
    L.append("| test | family | a | b | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for key, r in res["confirmatory"]["comparisons"].items():
        pt = r["top1"]
        L.append(f"| {r['role']} | {r['family']} | {pt['a_acc']*100:.1f}% | {pt['b_acc']*100:.1f}% | "
                 f"{pt['diff_pp']:+.2f} | {pt['cluster_bootstrap_pooled_ci_pp']} | {pt['task_bootstrap_ci_pp']} | "
                 f"{pt['mcnemar_exact_p']:.4g} | {r['holm_adjusted_p']:.4g} | {r['cleared_gain']} |")
    L.append("\n### recall_para accuracy by paraphrase relation\n")
    rels = sorted({k for d in res["recall_para_by_relation"].values() for k in d})
    L.append("| arm | " + " | ".join(rels) + " |")
    L.append("|---|" + "---|" * len(rels))
    for name, d in res["recall_para_by_relation"].items():
        L.append(f"| {name} | " + " | ".join(f"{d.get(k, {}).get('correct', 0)}/{d.get(k, {}).get('n', 0)}" for k in rels) + " |")
    L.append("\n## No-harm checks for p1_mixed\n")
    L.append("| family | vs | diff pp | cluster CI pp | Holm p | harm |")
    L.append("|---|---|---|---|---|---|")
    for fam, fr in res["mixed_no_harm"]["families"].items():
        for bname, rec in fr.items():
            pt = rec["top1"]
            L.append(f"| {fam} | {bname} | {pt['diff_pp']:+.2f} | {pt['cluster_bootstrap_pooled_ci_pp']} | "
                     f"{rec['holm_mcnemar_p']} | {rec['harm']} |")
    for bname, rec in res["mixed_no_harm"]["lm_block"].items():
        L.append(f"| lm_block BPB | {bname} | {rec['bpb_diff_mean_block']:+.4f} | {rec['ci_block_bootstrap']} | — | {rec['harm']} |")
    if res.get("plugs"):
        L.append("\n## Plug-in controls (learned minus plug)\n")
        L.append("| arm@plug | recall_para diff pp | cluster CI | recall_role diff pp | cluster CI | lm_block BPB diff | CI |")
        L.append("|---|---|---|---|---|---|---|")
        for key, pr in res["plugs"].items():
            pp = pr[f"{EXT_PRIMARY_FAMILY}_learned_vs_plug"]["top1"]
            pr2 = pr[f"{ABSTRACT_FAMILY}_learned_vs_plug"]["top1"]
            lb = pr["lm_block_learned_vs_plug"]
            L.append(f"| {key} | {pp['diff_pp']:+.2f} | {pp['cluster_bootstrap_pooled_ci_pp']} | "
                     f"{pr2['diff_pp']:+.2f} | {pr2['cluster_bootstrap_pooled_ci_pp']} | "
                     f"{lb['mean_diff']:+.4f} | {lb['cluster_bootstrap_ci']} |")
    L.append("\n## MDE at observed p1_literal_only rates\n")
    for fam, r in res["mde_observed_literal_only"].items():
        L.append(f"- {fam}: base {r['base_acc']:.3f} (n={r['n']}), MDE ~{r['mde_pp']} pp")
    L.append("\nHonest negative accepted; see `plastic_8k_ext_protocol.md` for pre-registered bars and caveats.")
    return "\n".join(L) + "\n"


# ================================================================== smoke / sanity
def smoke_cmd(args):
    SMOKE_EXT.mkdir(parents=True, exist_ok=True)
    win = p8.load_windows()
    device = p8.device_of(args.device)
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    out = {}
    for name, spec in EXT_ARMS.items():
        if device.type == "cuda":
            torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
        t0 = time.time()
        p8.seed_all(p8.SEED)
        model, cfg = p8.build_model(spec["model_arm"], tiny=False, seed=p8.SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2), weight_decay=p8.WD)
        plan = E.load_plan(plan_path_for(spec["plan"]))
        peak_mb = 0.0
        step_times = []
        losses = []
        per_kind = {}
        grad_stat = {}
        for s in range(int(args.steps)):
            ts = time.time()
            opt.zero_grad(set_to_none=True)
            ep_streams = E.episodes_for_step(mm, plan, s)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, info = p8.train_step_loss(model, mm, win["steps_data"][s], None, s, device, ep_streams=ep_streams)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
            opt.step()
            if device.type == "cuda":
                peak_mb = max(peak_mb, torch.cuda.max_memory_allocated() / 1e6)
            step_times.append(time.time() - ts)
            losses.append(info["loss"])
            per_kind[f"step{s}"] = {**info.get("per_kind", {}), "ep_types": info.get("ep_types"),
                                    "ce_ep": round(info["ce_ep"], 5)}
            if s == 0:
                grad_stat = {"grad_norm_total": float(gn)}
                for pname, prm in model.named_parameters():
                    if prm.grad is not None and any(k in pname for k in
                                                    ("gate_a", "gate_b", "lam_logit", "step_logit", "w_q", "w_k", "w_v", "w_o")):
                        grad_stat[pname] = float(prm.grad.abs().max()) if prm.grad.abs().max() > 0 else 0.0
            if not math.isfinite(float(info["loss"])):
                raise RuntimeError(f"non-finite loss in smoke {name}")
        rec = {"schema": "plastic_8k_ext_smoke_v1", "created_utc": now_utc(), "arm": name,
               "model_arm": spec["model_arm"], "ep_plan": spec["plan"], "config": cfg,
               "params": model.num_params(), "added_params": model.n_added_params(),
               "device": str(device), "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
               "steps": int(args.steps), "losses": [round(x, 5) for x in losses],
               "step_seconds": [round(x, 3) for x in step_times],
               "peak_vram_mb": round(peak_mb, 1), "elapsed_s": round(time.time() - t0, 2),
               "per_kind": per_kind, "grad_stats_step0": grad_stat,
               "from_scratch": True, "loaded_existing_checkpoint": False,
               "tokens_per_step": p8.TOKENS_PER_STEP}
        (SMOKE_EXT / f"smoke_ext_{name}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        out[name] = rec
        print(f"[p8ext-smoke] {name} params={rec['params']} losses={rec['losses']} step_s={rec['step_seconds']} "
              f"peak_vram={rec['peak_vram_mb']}MB ({rec['elapsed_s']}s)", flush=True)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def sanity_cmd(args):
    """Tiny-model sanity on extension episodes: loss decreases, all variants finite, gate grads flow."""
    ART_EXT.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(args.device)
    win = p8.load_windows()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    plan = E.load_plan(E.PLAN_MIXED)
    out = {}
    for mname in ("p1_mixed",):
        p8.seed_all(p8.SEED)
        model, cfg = p8.build_model("p1", tiny=True, seed=p8.SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.0)
        losses = []
        gate_grads = {}
        kinds_seen = {}
        fixed_steps = [s for s in range(12)]
        for step in range(int(args.steps)):
            s = fixed_steps[step % len(fixed_steps)]
            opt.zero_grad(set_to_none=True)
            ep_streams = E.episodes_for_step(mm, plan, s)
            loss, info = p8.train_step_loss(model, mm, win["steps_data"][s], None, s, device, ep_streams=ep_streams)
            loss.backward()
            kinds_seen[str(info.get("ep_types"))] = kinds_seen.get(str(info.get("ep_types")), 0) + 1
            if step == 0:
                for name, prm in model.named_parameters():
                    if prm.grad is not None and any(k in name for k in ("gate_a", "gate_b", "lam_logit", "step_logit")):
                        gate_grads[name] = float(prm.grad.abs().max())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        rec = {"schema": "plastic_8k_ext_sanity_v1", "created_utc": now_utc(), "arm": mname,
               "tiny_cfg": cfg, "params": model.num_params(), "steps": int(args.steps),
               "loss_start": round(losses[0], 5), "loss_end": round(losses[-1], 5),
               "loss_min": round(min(losses), 5),
               "losses": [round(x, 5) for x in losses[:5]] + ["..."] + [round(x, 5) for x in losses[-3:]],
               "decreased": bool(losses[-1] < losses[0]), "gate_grads_step0": gate_grads,
               "final_stats": info["stats"], "ep_types_seen": kinds_seen, "device": str(device)}
        for name, g in gate_grads.items():
            if g <= 0:
                raise RuntimeError(f"zero gate gradient for {mname} {name}")
        if not rec["decreased"]:
            raise RuntimeError(f"tiny ext sanity loss did not decrease: {losses[0]} -> {losses[-1]}")
        out[mname] = rec
        print(f"[p8ext-sanity] {mname} loss {rec['loss_start']} -> {rec['loss_end']} "
              f"gate_grads={ {k: round(v, 6) for k, v in gate_grads.items()} }", flush=True)
        del model, opt
    (ART_EXT / "sanity.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# ========================================================================== CLI
def main():
    ap = argparse.ArgumentParser(description="8k plastic pilot extension (paraphrase/abstract episodes)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--arm", required=True, choices=list(EXT_ARMS))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--log-every", type=int, default=p8.LOG_EVERY_DEFAULT)
    p.add_argument("--val-every", type=int, default=p8.VAL_EVERY_DEFAULT)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--tiny", action="store_true")
    p = sub.add_parser("val")
    p.add_argument("--arm", required=True, choices=list(EXT_ARMS))
    p.add_argument("--force", action="store_true")
    p.add_argument("--device", default=None)
    p = sub.add_parser("eval")
    p.add_argument("--arm", required=True, choices=list(EVAL_NAMES))
    p.add_argument("--plug", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--device", default=None)
    sub.add_parser("summarize")
    p = sub.add_parser("smoke")
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--device", default=None)
    p = sub.add_parser("sanity")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--device", default=None)
    args = ap.parse_args()
    if args.cmd == "train":
        train_cmd(args)
    elif args.cmd == "val":
        val_cmd(args)
    elif args.cmd == "eval":
        eval_cmd(args)
    elif args.cmd == "summarize":
        summarize_cmd(args)
    elif args.cmd == "smoke":
        smoke_cmd(args)
    elif args.cmd == "sanity":
        sanity_cmd(args)


if __name__ == "__main__":
    main()
