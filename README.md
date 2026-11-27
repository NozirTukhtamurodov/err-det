# Open-set errors and the ranking of uncertainty scores in hyperspectral image classification

Code, analysis plan and result tables for the article

> Nozir Tukhtamurodov. *Open-set errors and the ranking of uncertainty scores in hyperspectral image
> classification with spatially disjoint splits.* Manuscript in preparation.

The article trains no new networks. It reanalyses the stored test-pixel outputs of 58 convolutional networks:
- softmax, Monte Carlo dropout, evidential and one-vs-rest sigmoid outputs;
- three spatially disjoint splits × three seeds on Pavia University and Salinas;
- plus a deep ensemble.

These outputs were produced for an earlier study and are archived with it on Zenodo:
**[10.5281/zenodo.23726966](https://doi.org/10.5281/zenodo.23726966)**, folder `hsi_outputs_q1/` (CC BY 4.0).
Everything here runs on a CPU.

## What is here

| Path | Contents |
|---|---|
| `code/analyze_hsi.py` | all quantities and their outputs:<br>• scores, AUC with its exact open-set / closed-set decomposition, risk–coverage, calibration, AUPRC, within-class AUC → `runs.csv`, `withinclass.csv`;<br>• paired blocked bootstrap with Benjamini–Hochberg → `boot.csv`;<br>• split coverage → `coverage.csv` |
| `code/tables.py` | Tables 1–4 and S1–S7, written to `results/tables/` exactly as printed in the article |
| `code/figures.py`, `code/style.py` | Fig. 1 (AUC decomposition) and Fig. S1 (risk–coverage curves of one run) |
| `code/check_q4a.py` | two checks:<br>• the recomputed values against an earlier, independent computation of the same quantities (`reference/`);<br>• the decomposition residual (Proposition 1) |
| `results/` | per-run tables, bootstrap contrasts, logs and the run environment |
| `figures/` | Fig. 1 and Fig. S1 (PNG and PDF) |
| `plan/` | the analysis plan with the SHA-256 hash recorded before the first analysis run |
| `reference/` | the earlier computation used by `check_q4a.py` |
| `CODE_MAP.md` | which script and which file give each table, figure and number |
| `ENVIRONMENT.md` | versions, thread settings, run time |

## Quick start

```bash
pip install -r requirements.txt
# download nsdof_outputs_v1.0.zip from https://doi.org/10.5281/zenodo.23726966
# and unzip it into outputs/ so that outputs/hsi_outputs_q1/*.npz exists
# (or point HSI_OUTPUTS at any folder that holds the .npz files)
python code/analyze_hsi.py     # results/*.csv, about 3 min on one CPU thread
python code/check_q4a.py       # results/check_q4a.txt
python code/tables.py          # results/tables/*.md
python code/figures.py         # figures/
```

`analyze_hsi.py` sets `OMP_NUM_THREADS = MKL_NUM_THREADS = OPENBLAS_NUM_THREADS = 1` itself. With the versions in
`requirements.txt` the CSV files are reproduced byte for byte (`RELEASE_NOTES.md`).

## Data sources

| Data | Source | Terms |
|---|---|---|
| Pavia University, Salinas scenes | Grupo de Inteligencia Computacional, Universidad del País Vasco, hyperspectral remote sensing scenes | public research data |
| Stored network outputs | Zenodo 10.5281/zenodo.23726966, `hsi_outputs_q1/` | CC BY 4.0 |

## Licence and citation

Code is under MIT (`LICENSE`). Results and figures are under CC BY 4.0. Please cite the article; `CITATION.cff` gives the
metadata. If you use the stored outputs, please also cite the Zenodo record.
