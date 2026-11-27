# Code map

All result files are written by `code/analyze_hsi.py` from the stored outputs. Tables are built from those files by
`code/tables.py`. No number is typed by hand.

## Tables

| Article | Function in `code/tables.py` | Source |
|---|---|---|
| Table 1, score properties (Proposition 2) | `t1` | fixed text, no data |
| Table 2, averaged comparison | `t2` | `results/runs.csv` |
| Table 3, AUC decomposition on the problem splits | `t3` | `results/runs.csv` |
| Table 4, paired contrasts with softmax | `t4` | `results/boot.csv` |
| Table S1, split coverage | `s1` | `results/coverage.csv` |
| Table S2, all scores | `s2` | `results/runs.csv` |
| Table S3, per-run decomposition | `s3` | `results/runs.csv` |
| Table S4, every contrast with BH q | `s4` | `results/boot.csv` |
| Table S5, threshold sensitivity | `s5` | `results/boot.csv` |
| Table S6, AUPRC | `s6` | `results/runs.csv` |
| Table S7, within-class AUC | `s7` | `results/withinclass.csv` |

## Figures

| Article | Script | Source |
|---|---|---|
| Fig. 1, AUC decomposition per model | `code/figures.py`, `fig1` | `results/runs.csv` |
| Fig. S1, risk–coverage curves, Pavia University split 0 seed 1 | `code/figures.py`, `figS1` | `outputs/hsi_outputs_q1/*.npz` |

## Result files

| File | One row per | Main columns |
|---|---|---|
| `results/runs.csv` (186 rows) | scene × model × score × split × seed | `error_rate`, `auc`, `auc_closed`, `auc_open`, `share_open` (π), `decomp_resid`, `aurc`, `e_aurc`, `risk90`, `ece15`, `brier`, `auprc` |
| `results/boot.csv` (126 rows) | scene × split × seed × contrast × quantity | `delta`, `lo`, `hi` (95 % interval), `p_two`, `q_bh`, `B_eff` |
| `results/coverage.csv` | scene × split × class | `train_px`, `test_px` |
| `results/withinclass.csv` | scene × model × run × trained class | `within_class_auc` |
| `results/check_q4a.txt` | | the two checks described in the README |

## Settings

These are fixed in `code/analyze_hsi.py`:
- block bootstrap over 16 × 16-pixel blocks, B = 3000, seed 1337;
- Benjamini–Hochberg correction over all 126 contrasts;
- classes without training pixels: Pavia University split 0, class 5; Salinas split 1, classes 14 and 16.

`plan/ANALYSIS_PLAN.md` gives the plan. Its SHA-256 hash, in `plan/ANALYSIS_PLAN.md.sha256`, was recorded before the
first analysis run.
