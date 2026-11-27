# Analysis plan: error detection under spatially disjoint splits (hyperspectral paper)

Written 2026-11-27, before `code/analyze_hsi.py` was first run. Frozen with SHA-256 in `ANALYSIS_PLAN.md.sha256`.

## Status of the analyses

- **Inputs, read only:** the 70 stored test-pixel outputs `nsdof/q1/hsi/*.npz`. These are public as
  `hsi_outputs_q1/` in Zenodo 10.5281/zenodo.23726966.
- **No network is trained.** The analysis runs on CPU only.
- **Already seen (2026-10-03, `nsdof/q4a/`):** the raw-score comparison (AUC, AURC, E-AURC, ECE, Brier, untrained-class
  separation). This part is not prespecified. Section A only recomputes it, as a reproducibility check.
- **Defined here, before being computed:** sections B–E. They are written after the Q4a results were seen, so in the
  manuscript they are additional analyses. Their time-stamp is the hash of this file.

## A. Recompute the Q4a numbers (reproducibility check)

- **Scope:** for every scene (pavia_u, salinas), model, split s ∈ {0,1,2} and seed t ∈ {0,1,2}, plus the ensemble
  (softmax s0, t = 0..4).
- **Recompute:** error rate, AUC of each score for the model's own errors, AURC, oracle AURC, E-AURC, risk at 90%
  coverage, ECE (15 bins), Brier.
- **Check:** compare with `nsdof/q4a/tables/Q4a_1_2_auc_riskcoverage.csv` and `Q4a_3_calibration.csv`. Pass if the
  maximum absolute difference is ≤ 1e-4 for 4-decimal columns and ≤ 1e-5 for 5-decimal columns.

## B. Exact decomposition of error-detection AUC (theory check)

On a run where some classes have no training pixels, let:

- U = errors on pixels of untrained classes;
- E = errors on pixels of trained classes;
- C = correct pixels;
- π = |U| / (|U| + |E|).

Then, with ties counted as 1/2,

    AUC(errors vs C) = π · AUC(U vs C) + (1 − π) · AUC(E vs C).

This identity is exact. The script reports, for every run and score:

- π, AUC_open = AUC(U vs C) and AUC_closed = AUC(E vs C);
- the residual. Pass if |residual| < 1e-9.

Precondition: every untrained-class pixel is misclassified. The script asserts this.

## C. Closed-set comparison

AUC_closed is defined on every run. On splits without untrained classes it equals the AUC. Report:

- the mean (SD) over runs of AUC_closed per model, primary score, scene and split type ("all trained" or "problem").

Primary scores:

| Model | Primary score |
|---|---|
| softmax | 1 − p_max |
| MC dropout | 1 − mean p_max |
| evidential | 1 − b_max |
| one-vs-rest (NS-U) | 1 − T at the predicted class |
| ensemble | MI |

Secondary scores: MC MI and evidential u = K/S.

## D. Paired, spatially blocked bootstrap

- **Unit of resampling:** the 16 × 16 block of the split grid, with block id = (ys // 16) · ceil(W / 16) + xs // 16.
  Blocks are drawn with replacement, as many as there are test blocks. A pixel's weight is the number of times its
  block is drawn.
- **Settings:** B = 3000, seed 1337. The same resamples are used for every contrast in a run.
- **Contrasts per run** (models trained on the same split and seed, evaluated on the same test pixels):
  - one-vs-rest − softmax, on AUC and on AUC_closed; on problem splits also on AUC_open;
  - evidential − softmax and MC dropout − softmax, on the same quantities.
- **Report per contrast:**
  - the point Δ, the bootstrap mean, the 95% percentile interval;
  - the two-sided p-value 2 · min(P(Δ* ≤ 0), P(Δ* ≥ 0));
  - a count over runs of intervals above 0, below 0, and containing 0.
- **Multiplicity:** Benjamini–Hochberg at q = 0.05 over all per-run contrasts of section D (one family).
- **Thresholds:** for 0.01 / 0.02 / 0.03 / 0.05, the count of runs with Δ > threshold and CI_low > 0, and with
  Δ < −threshold and CI_high < 0.
- **No decision rule is prespecified for the paper.** Intervals and counts are descriptive.

## E. Supplementary descriptive tables

- **E1. Coverage:** training and test pixel count per class × split, from `train_counts` and `y`.
- **E2. AUPRC:** for errors as positives, per run and primary score; mean (SD) per model, scene and split type.
- **E3. Within-class AUC:** for trained classes. Skipped when a class has fewer than 10 errors or fewer than 10 correct
  pixels; mean over classes and runs.
- **E4. Degenerate runs:** runs with AUC < 0.5 for any primary score, listed with π.

## Outputs

- `results/runs.csv`: per run and score, with sections A, B, C and E2.
- `results/boot.csv`: section D per run and contrast, with BH q.
- `results/coverage.csv`: E1. `results/withinclass.csv`: E3.
- `results/check_q4a.txt`: the result of the section A check.
- `results/numbers.json`: every number quoted in the manuscript, with the file and filter it comes from.

The environment is recorded in `results/environment.txt`:

- `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`;
- the Python, numpy and sklearn versions.
