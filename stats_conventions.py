"""stats_conventions.py — recommended primary-test convention for BioBrain experiment cards.

Card t_4f43a17d (benchmark audit & controls hardening). Dependency-free helpers
(standard library + math only) so audit scripts and tests can import them cheaply.

Recommended convention (see stats_conventions.md):
  * Primary endpoint = top-1 difference on the frozen suite vs the pre-registered baseline.
  * Report BOTH:
      1) paired book-cluster bootstrap 95% CI on the top-1 difference
         (resample books with replacement; pooled accuracy difference over tasks in
         resampled books, deterministic seed, n_boot=2000-10000), and
      2) exact two-sided McNemar p-value on the paired discordant counts.
  * Adjudication: claim a gain only when (a) the paired book-cluster CI excludes 0 in
    the improving direction AND (b) exact McNemar p < 0.05 after Holm correction within
    the card's pre-registered family of comparisons. If (a) and (b) disagree, report the
    result as MARGINAL / not cleared (never switch tests after seeing p-values).
  * Small cluster counts (v1 has G=6 books): the book-cluster bootstrap is fragile
    (few clusters -> discrete, often anti-conservative CI and unstable tails). Always
    also report: task-level paired bootstrap CI, exact cluster sign-flip permutation
    p (2^G sign patterns; for G=6 the smallest attainable two-sided p is 2/64 = 0.03125),
    and per-book counts in a table. Treat the cluster CI as sensitivity evidence, not
    the sole gate; never claim significance from the cluster CI alone when G < 8.
  * Report MDE (minimum detectable effect) for the chosen n and base rate:
       MDE_pp = 2.8 * sqrt(2 p (1-p) / n) * 100   (approximate two-proportion formula)
    plus the exact paired McNemar power depends on the discordant rate, so report the
    observed discordant counts (b, c) too.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

Z95 = 1.959963984540054
Z_MDE = 2.8  # approximate 80% power, two-sided alpha .05


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value (binomial test on discordant pairs)."""
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    k = min(int(b), int(c))
    # two-sided exact binomial with p=0.5
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return float(min(1.0, 2.0 * tail))


def holm(pvals):
    """Holm-Bonferroni step-down adjusted p-values (order preserved)."""
    ps = [float(p) for p in pvals]
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * ps[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj


def wilson(k: int, n: int, z: float = Z95):
    if n <= 0:
        return [0.0, 1.0]
    p = k / n
    den = 1.0 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [max(0.0, (centre - half) / den), min(1.0, (centre + half) / den)]


def mde_pp(p: float, n: int, z: float = Z_MDE) -> float:
    """Approximate minimum detectable effect in percentage points (two-proportion)."""
    if n <= 0:
        return float("inf")
    return round(float(z * math.sqrt(max(2.0 * p * (1.0 - p), 0.0) / n) * 100.0), 2)


def _paired_arrays(rows_a, rows_b, field="correct"):
    """Rows may be lists of dicts or dicts id->row. Return aligned (id, cluster, a, b)."""
    def as_map(rows):
        if isinstance(rows, dict):
            return rows
        return {str(r.get("id")): r for r in rows}
    ma, mb = as_map(rows_a), as_map(rows_b)
    ids = [i for i in ma if i in mb]
    ids.sort()
    out = []
    for i in ids:
        ra, rb = ma[i], mb[i]
        a = float(ra.get(field, 0) or 0)
        b = float(rb.get(field, 0) or 0)
        cl = ra.get("book", ra.get("cluster", "all"))
        out.append((i, str(cl), a, b))
    return out


def _pct(sorted_vals, q):
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] * (hi - pos) + sorted_vals[hi] * (pos - lo)


def cluster_signflip_exact(diffs_by_cluster, max_clusters=14):
    """Exact two-sided sign-flip permutation p over cluster-level mean diffs."""
    vals = [float(v) for v in diffs_by_cluster]
    G = len(vals)
    if G == 0:
        return None
    if G > max_clusters:
        return None  # use bootstrap instead
    obs = abs(sum(vals))
    ge = 0
    total = 1 << G
    for mask in range(total):
        s = 0.0
        for gi in range(G):
            s += vals[gi] if (mask >> gi) & 1 else -vals[gi]
        if abs(s) >= obs - 1e-12:
            ge += 1
    return float(ge / total)


def paired_primary_test(rows_a, rows_b, field="correct", cluster_key="book",
                        n_boot=4000, seed=1234, alpha=0.05):
    """Paired top-1 difference test: exact McNemar + task & book-cluster bootstrap CIs.

    Returns a JSON-serializable dict with per-book counts, discordant pairs, CIs
    (percentage-point units for readability), exact cluster sign-flip p and warnings.
    """
    pairs = _paired_arrays(rows_a, rows_b, field)
    n = len(pairs)
    if n == 0:
        return {"n": 0, "error": "no paired rows"}
    k_a = sum(1 for _, _, a, _ in pairs if a > 0.5)
    k_b = sum(1 for _, _, _, b in pairs if b > 0.5)
    b_cnt = sum(1 for _, _, a, b in pairs if a > 0.5 and b <= 0.5)  # a right, b wrong
    c_cnt = sum(1 for _, _, a, b in pairs if a <= 0.5 and b > 0.5)
    diff = (k_a - k_b) / n
    p_mc = mcnemar_exact(b_cnt, c_cnt)
    by_cluster = defaultdict(list)
    for _, cl, a, b in pairs:
        by_cluster[cl].append((a, b))
    clusters = sorted(by_cluster)
    G = len(clusters)
    rng = random.Random(seed)
    task_boots, cl_pooled_boots, cl_macro_boots = [], [], []
    for _ in range(n_boot):
        # task-level paired bootstrap
        idx = [rng.randrange(n) for _ in range(n)]
        da = sum(pairs[i][2] - pairs[i][3] for i in idx) / n
        task_boots.append(da)
        # book-cluster bootstrap: resample clusters with replacement
        samp = [clusters[rng.randrange(G)] for _ in range(G)]
        tot = 0.0
        ntot = 0
        per_cl = []
        for cl in samp:
            rows = by_cluster[cl]
            s = sum(a - b for a, b in rows)
            tot += s
            ntot += len(rows)
            per_cl.append(s / len(rows))
        cl_pooled_boots.append(tot / ntot if ntot else 0.0)
        cl_macro_boots.append(sum(per_cl) / len(per_cl))
    task_boots.sort(); cl_pooled_boots.sort(); cl_macro_boots.sort()
    per_book = {}
    for cl in clusters:
        rows = by_cluster[cl]
        ka = sum(1 for a, b in rows if a > 0.5)
        kb = sum(1 for a, b in rows if b > 0.5)
        per_book[cl] = {"n": len(rows), "a_k": ka, "b_k": kb,
                        "a_acc": round(ka / len(rows), 4), "b_acc": round(kb / len(rows), 4),
                        "diff_pp": round(100.0 * (ka - kb) / len(rows), 2)}
    cl_diffs = [sum(a - b for a, b in by_cluster[cl]) / len(by_cluster[cl]) for cl in clusters]
    p_sign = cluster_signflip_exact(cl_diffs)
    ci_task = [round(100 * _pct(task_boots, .025), 3), round(100 * _pct(task_boots, .975), 3)]
    ci_cl_pool = [round(100 * _pct(cl_pooled_boots, .025), 3), round(100 * _pct(cl_pooled_boots, .975), 3)]
    ci_cl_macro = [round(100 * _pct(cl_macro_boots, .025), 3), round(100 * _pct(cl_macro_boots, .975), 3)]
    warnings = []
    if G < 8:
        warnings.append(f"only {G} clusters: book-cluster bootstrap is fragile and exact sign-flip p has minimum two-sided value {min(1.0, 2.0/(2**G)):.4f}")
    ci_task_excl = not (ci_task[0] <= 0 <= ci_task[1])
    ci_cl_excl = not (ci_cl_pool[0] <= 0 <= ci_cl_pool[1])
    sig = p_mc < alpha
    if ci_task_excl != sig:
        warnings.append("task bootstrap CI and exact McNemar disagree at alpha")
    if ci_cl_excl != sig:
        warnings.append("book-cluster CI and exact McNemar disagree at alpha -> label marginal, do not claim")
    return {
        "n": n, "n_clusters": G,
        "a_k": k_a, "a_acc": round(k_a / n, 4),
        "b_k": k_b, "b_acc": round(k_b / n, 4),
        "diff_k": k_a - k_b, "diff_pp": round(100 * diff, 2),
        "discordant_b_a_only": b_cnt, "discordant_c_b_only": c_cnt,
        "mcnemar_exact_p": round(p_mc, 6),
        "task_bootstrap_ci_pp": ci_task,
        "cluster_bootstrap_pooled_ci_pp": ci_cl_pool,
        "cluster_bootstrap_macro_ci_pp": ci_cl_macro,
        "cluster_signflip_exact_p": None if p_sign is None else round(p_sign, 6),
        "per_book": per_book,
        "warnings": warnings,
        "convention": "claim gain iff direction-appropriate CI excludes 0 AND McNemar p<alpha after Holm; disagreement => marginal",
    }


def annotate_mde_table(entries, out_path=None):
    """entries: list of dicts with name, n, k (base hits). Returns/writes table."""
    table = []
    for e in entries:
        n, k = int(e["n"]), int(e["k"])
        p = k / n
        table.append({
            "name": e.get("name", ""), "n": n, "k": k, "p": round(p, 4),
            "mde_pp_approx": mde_pp(p, n),
            "wilson": [round(x, 4) for x in wilson(k, n)],
            "note": e.get("note", ""),
        })
    out = {"formula": "MDE_pp = 2.8*sqrt(2*p*(1-p)/n)*100 (approx. 80% power, alpha=.05 two-sided)",
           "table": table,
           "paired_note": "paired McNemar power depends on discordant counts (b,c); report them too"}
    if out_path:
        Path(out_path).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser(description="Stats conventions helper / annotate MDE table")
    sub = ap.add_subparsers(dest="cmd")
    a = sub.add_parser("annotate")
    a.add_argument("--out", default=str(Path(__file__).resolve().parent / "stats_conventions_results.json"))
    args = ap.parse_args()
    if args.cmd == "annotate":
        entries = [
            {"name": "v1 cloze_open base (span-exact)", "n": 144, "k": 4},
            {"name": "v1 cloze_mc base (acc)", "n": 144, "k": 104},
            {"name": "v2 cloze_open base (span-exact)", "n": 432, "k": 13},
            {"name": "v2 cloze_mc base (acc)", "n": 432, "k": 290},
        ]
        out = annotate_mde_table(entries, args.out)
        print(json.dumps(out["table"], indent=1))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
