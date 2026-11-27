# Release notes

## 1.0.0 (2026-11-27)

This is the first public version, released with the submitted manuscript.

### Contents

- Analysis code (`code/`).
- The analysis plan with its SHA-256 hash (`plan/`).
- All per-run results (`results/`).
- Tables 1–4 and S1–S7 (`results/tables/`).
- Figs. 1 and S1 (`figures/`).

The stored network outputs are not copied here. They are in Zenodo 10.5281/zenodo.23726966, folder
`hsi_outputs_q1/`.

### Reproduction check

The repository was copied to an empty folder and the result files were deleted. The code was then run from the copy
against the archived outputs:

```bash
python code/analyze_hsi.py && python code/check_q4a.py && python code/figures.py
```

| File | Result |
|---|---|
| `results/runs.csv`, `boot.csv`, `coverage.csv`, `withinclass.csv`, `check_q4a.txt` | byte-identical to the files in this repository (SHA-256 equal) |
| Tables 1–4, S1–S7 from `code/tables.py` | identical to the tables in the manuscript and supplement |
| `check_q4a.py`, check of recomputed values against `reference/` | 323 values compared; largest difference 5·10⁻⁵, from the rounding of the reference tables |
| `check_q4a.py`, decomposition residual (Proposition 1) | largest residual 2.2·10⁻¹⁶ |
| `pytest tests` | 4 passed |
| `ruff check .` | no findings |

Run time of `analyze_hsi.py`: 156 s on one CPU thread (Python 3.12.6, Windows 11).

### Known limitations

- `analyze_hsi.py` reads the `.npz` files of the Zenodo archive. Without them, only the published result files can be
  checked (`pytest tests`).
- The figures use Times New Roman when it is installed; otherwise DejaVu Serif. The image files can therefore differ
  slightly between machines, although the numbers behind them do not.
