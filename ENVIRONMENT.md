# Environment

The results in `results/` were produced with:

| Component | Version |
|---|---|
| Python | 3.12.6 |
| numpy | 2.5.2 |
| pandas | 3.0.5 |
| scikit-learn | 1.9.0 |
| scipy | 1.18.1 |
| matplotlib | 3.11.1 |
| OS | Windows 11 (10.0.22631) |

- **Threads.** `OMP_NUM_THREADS = MKL_NUM_THREADS = OPENBLAS_NUM_THREADS = 1`. `analyze_hsi.py` sets them before
  importing numpy.
- **Run time.** `analyze_hsi.py` takes 156 s on one CPU thread. The other scripts take seconds.
- **No GPU.** None is needed, and no network is trained.
- **Randomness.** The bootstrap is the only random step. For each run it starts a new generator,
  `numpy.random.default_rng(1337)`, so every run's resamples can be reproduced on their own.

`results/environment.txt` is written by the analysis run itself.
