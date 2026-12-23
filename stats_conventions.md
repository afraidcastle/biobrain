# Statistics convention note — BioBrain experiment cards

Card t_4f43a17d (benchmark audit). Applies to every future card evaluated on a frozen
general-semantics suite (v1 primary, v2 blind replication). Helper implementation:
`stats_conventions.py` (`mcnemar_exact`, `holm`, `paired_primary_test`, `mde_pp`,
`annotate_mde_table`); tests in `tests/test_benchmark_audit.py`.

## Recommended primary convention (single, pre-registered)

1. **Primary endpoint**: top-1 difference vs the pre-registered frozen baseline
   (cloze_open span-exact for open-vocab claims; cloze_mc accuracy for MC claims).
2. **Report both of these for the primary endpoint**:
   - **paired book-cluster bootstrap 95% CI** on the top-1 difference: resample the
     *books* with replacement (pooled accuracy difference over the tasks contained in the
     resampled books), deterministic seed, `n_boot >= 2000` (use 4000-10000 when cheap).
   - **exact two-sided McNemar p-value** on the paired discordant counts `(b, c)`
     (tasks where method is right/base wrong vs method wrong/base right).
3. **Adjudication rule (do not switch post hoc)**: claim a top-1 gain only when both
   (a) the paired book-cluster CI excludes 0 in the improving direction **and**
   (b) exact McNemar p < 0.05 after **Holm** correction within the card's pre-registered
   comparison family. If (a) and (b) disagree, label the result **MARGINAL / not cleared**
   and report both. (Example: v1 reranker passed the paired top-1 CI [2.78, 6.94] pp but
   exact McNemar was p = 0.092 -> marginal, not cleared.)
4. **Report alongside (not for p-hacking)**: Wilson CI, per-book counts/accuracy table,
   NLL/token paired bootstrap CI and per-task median sign, and the discordant counts.
5. **Holm family**: apply Holm-Bonferroni within the pre-registered family of comparisons
   for a card (e.g., mechanism vs base + vs shuffled + vs wrong-book + vs null/LOBO).
   Report raw and Holm-adjusted p. Do not add extra controls after seeing p-values.
6. **Retention + content specificity**: a semantic claim also requires retention val
   ΔNLL ≤ +0.02 and a content-specific gain that beats the pre-registered controls
   (shuffled / wrong-book / null / frequency-matched random-token / same-book-other-position).

## Small cluster counts (v1 has G = 6 books) — fragility warning

The book-cluster bootstrap with 6 clusters is **fragile**: the bootstrap distribution is
discrete, tails are unstable, and it can be anti-conservative (e.g. reranker v1 trained
11/144 vs wrong-book 8/144 gave a cluster CI [0.69, 3.47] pp excluding 0 while the exact
paired task-level tests were clearly non-significant: exact McNemar p = 0.508, cluster
sign-flip p = 0.25). Therefore, whenever G < 8:

- also report the **task-level paired bootstrap CI** and the **exact cluster sign-flip
  permutation p** over the 2^G sign patterns (at G=6 the minimum attainable two-sided
  p is 2/64 = 0.03125),
- report the per-book table (counts + differences) so reviewers can see whether the
  effect is driven by one book,
- treat the cluster CI as **sensitivity evidence, not the sole gate**; the pre-registered
  convention above (both cluster CI AND McNemar/Holm) already blocks claiming a gain from
  a fragile cluster CI alone.

`stats_conventions.paired_primary_test()` encodes all of this and emits `warnings` when
G < 8, when task/cluster CI and McNemar disagree at alpha, etc.

## MDE annotations (frozen suite v1 / v2)

Approximate two-proportion MDE (80% power, two-sided alpha .05):
`MDE_pp = 2.8 * sqrt(2 p (1-p) / n) * 100`. Paired McNemar power also depends on the
discordant rate, so report the observed discordant counts `(b, c)`.

| estimate | n | base k | base p | MDE (pp) | Wilson 95% |
|---|---|---|---|---|---|
| v1 cloze_open (span-exact) | 144 | 4 | 0.0278 | 5.42 | [0.0109, 0.0692] |
| v1 cloze_mc | 144 | 104 | 0.7222 | 14.78 | [0.6440, 0.7889] |
| v2 cloze_open (span-exact) | 432 | 13 | 0.0301 | 3.25 | [0.0177, 0.0508] |
| v2 cloze_mc | 432 | 290 | 0.6713 | 8.95 | [0.6257, 0.7139] |

(v1/v2 baseline files use the same `2.8*sqrt(2p(1-p)/n)` MDE; v2's reported ≈3.1-3.3 pp
open and ≈8.5-9.0 pp MC match these recomputed values. v1 nulls with n=144 rule out only
effects larger than the MDE, not small ones.)

## Why both tests

- McNemar ignores within-book correlation but is exact on the paired discordant pairs and
  has no Monte Carlo noise; it can be underpowered when few tasks flip.
- Book-cluster bootstrap respects within-book correlation but at G=6 is noisy/discrete.
- Reporting both, plus the cluster sign-flip and per-book table, prevents the known
  failure mode where only one test is quoted after seeing p-values (forking paths).
