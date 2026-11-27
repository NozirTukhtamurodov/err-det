"""Анализ ошибок по сохранённым выходам гиперспектральных сетей (разделы A–E плана plan/ANALYSIS_PLAN.md).

Вход (только чтение): outputs/hsi_outputs_q1/*.npz (Zenodo 10.5281/zenodo.23726966) или $HSI_OUTPUTS.
Выход: results/{runs.csv, boot.csv, coverage.csv, withinclass.csv, environment.txt}.
Только CPU. Запуск из корня репозитория:
    python code/analyze_hsi.py
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import csv  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import sklearn  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.dirname(HERE)
# выходы сетей NS-DOF: папка hsi_outputs_q1/ из архива Zenodo 10.5281/zenodo.23726966
IN = os.environ.get("HSI_OUTPUTS", os.path.join(ART, "outputs", "hsi_outputs_q1"))
OUT = os.path.join(ART, "results")
os.makedirs(OUT, exist_ok=True)

SCENES = {"pavia_u": (610, 340), "salinas": (512, 217)}   # высота, ширина сцены
UNSEEN = {("pavia_u", 0): [5], ("salinas", 1): [14, 16]}    # классы без обучающих пикселей (номера с 1)
BLOCK, B, SEED = 16, 3000, 1337
COVS = (0.90,)
PRIMARY = {"softmax": "1-p_max", "mc_dropout": "1-mean_p_max", "evidential": "1-b_max", "nsu": "1-T",
           "ensemble": "MI"}
BOOT_MODELS = ("softmax", "mc_dropout", "evidential", "nsu")


# ---------- оценки (те же формулы, что в nsdof/q4a/analyze_q4a.py) ----------
def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ent(p):
    return -(p * np.log(p + 1e-12)).sum(1)


def load(sc, model, s, t):
    return np.load(os.path.join(IN, f"{sc}_{model}_s{s}_t{t}.npz"))


def methods_of(sc, s, t):
    """-> y, ys, xs, train_counts, {метод: (pred, P, {оценка: массив})}"""
    out = {}
    d = load(sc, "softmax", s, t)
    y = d["y"].astype(int)
    ys, xs, tc = d["ys"].astype(int), d["xs"].astype(int), d["train_counts"].astype(int)
    p = softmax(d["logits"].astype(float))
    out["softmax"] = (p.argmax(1), p, {"H": ent(p), "1-p_max": 1 - p.max(1)})
    mp = d["mc_mean_p"].astype(float)
    mp = mp / mp.sum(1, keepdims=True)
    out["mc_dropout"] = (mp.argmax(1), mp, {"PE": d["mc_pe"], "MI": d["mc_mi"], "1-mean_p_max": 1 - mp.max(1)})
    d = load(sc, "evidential", s, t)
    assert (d["y"] == y).all() and (d["ys"] == ys).all()
    ev = np.logaddexp(0, d["logits"].astype(float))
    al = ev + 1
    S = al.sum(1)
    K = al.shape[1]
    pa = al / S[:, None]
    b = ev / S[:, None]
    out["evidential"] = (al.argmax(1), pa, {"H(alpha/S)": ent(pa), "u=K/S": K / S, "1-b_max": 1 - b.max(1)})
    d = load(sc, "nsu", s, t)
    assert (d["y"] == y).all() and (d["ys"] == ys).all()
    Ta = 1 / (1 + np.exp(-d["zT"].astype(float)))
    Fa = 1 / (1 + np.exp(-d["zF"].astype(float)))
    k = (Ta - Fa).argmax(1)
    r = np.arange(len(k))
    q = Ta / Ta.sum(1, keepdims=True)
    out["nsu"] = (k, q, {"1-T": 1 - Ta[r, k], "-(T-F)": -(Ta[r, k] - Fa[r, k])})
    return y, ys, xs, tc, out


def ensemble(sc):
    ds = [load(sc, "softmax", 0, t) for t in range(5)]
    for d in ds[1:]:
        assert (d["y"] == ds[0]["y"]).all()
    P = np.stack([softmax(d["logits"].astype(float)) for d in ds])
    pm = P.mean(0)
    mi = ent(pm) - np.mean([ent(x) for x in P], 0)
    d = ds[0]
    return (d["y"].astype(int), d["ys"].astype(int), d["xs"].astype(int), d["train_counts"].astype(int),
            {"ensemble": (pm.argmax(1), pm, {"H(mean)": ent(pm), "MI": mi, "1-mean_p_max": 1 - pm.max(1)})})


def rc(err, score):
    n = len(err)
    o = np.argsort(score, kind="mergesort")
    ce = np.cumsum(err[o])
    i = np.arange(1, n + 1)
    risk, cov = ce / i, i / n
    at = {c: float(risk[int(np.ceil(c * n)) - 1]) for c in COVS}
    aurc = float(np.trapezoid(risk, cov))
    e = int(err.sum())
    orisk = np.maximum(0, i - (n - e)) / i
    oaurc = float(np.trapezoid(orisk, cov))
    return at, aurc, oaurc


def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(tot)


# ---------- взвешенный AUC за O(n) после одной сортировки (как nsdof/q1/fastboot.py) ----------
class Sorted:
    def __init__(self, s):
        o = np.argsort(s, kind="mergesort")
        ss = s[o]
        self.o, self.starts = o, np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]])


def wauc(srt, wp, wn):
    P = np.add.reduceat(wp[srt.o], srt.starts)
    N = np.add.reduceat(wn[srt.o], srt.starts)
    tp, tn = P.sum(), N.sum()
    if tp == 0 or tn == 0:
        return np.nan
    below = np.cumsum(N) - N
    return float((P * (below + 0.5 * N)).sum() / (tp * tn))


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1)
    return out


def all_aucs(c, info, prim, U):
    """AUC основных оценок четырёх моделей при весах пикселей c: все ошибки, closed-set, open-set."""
    r = {}
    for m in BOOT_MODELS:
        err, Em, Cm = info[m]
        r[(m, "auc")] = wauc(prim[m], c * err, c * (1 - err))
        r[(m, "auc_closed")] = wauc(prim[m], c * Em, c * Cm)
        if U.any():
            r[(m, "auc_open")] = wauc(prim[m], c * U, c * Cm)
    return r


def main():
    t0 = time.time()
    RUNS, BOOT, COV, WC = [], [], [], []
    for sc, (H, W) in SCENES.items():
        bw = (W + BLOCK - 1) // BLOCK
        jobs = [((s, t), *methods_of(sc, s, t)) for s in (0, 1, 2) for t in (0, 1, 2)]
        jobs.append((("0", "0-4"), *ensemble(sc)))
        for (s, t), y, ys, xs, tc, meths in jobs:
            assert ys.max() < H and xs.max() < W
            uns = UNSEEN.get((sc, int(s)), [])
            assert set(uns) == {c + 1 for c in np.flatnonzero(tc == 0)}, (sc, s, tc)
            U = np.isin(y, [c - 1 for c in uns])
            if t == 0:
                tec = np.bincount(y, minlength=len(tc))
                COV += [[sc, s, c + 1, int(tc[c]), int(tec[c])] for c in range(len(tc))]
            n = len(y)
            info = {}
            for meth, (pred, P, scores) in meths.items():
                err = (pred != y).astype(int)
                if U.any():
                    assert err[U].all(), "пиксель необученного класса классифицирован верно"
                Em, Cm = (~U) & (err == 1), err == 0
                pi = U.sum() / err.sum()
                onehot = np.eye(P.shape[1])[y]
                conf = P[np.arange(n), pred]
                e15 = ece(conf, 1 - err)
                brier = float(((P - onehot) ** 2).sum(1).mean())
                info[meth] = (err, Em, Cm)
                for sn, sv in scores.items():
                    sv = np.asarray(sv, float)
                    at, aurc, oa = rc(err, sv)
                    auc = float(roc_auc_score(err, sv))
                    srt = Sorted(sv)
                    one = np.ones(n)
                    a_cl = wauc(srt, one * Em, one * Cm)
                    a_op = wauc(srt, one * U, one * Cm) if U.any() else np.nan
                    resid = auc - (pi * a_op + (1 - pi) * a_cl) if U.any() else auc - a_cl
                    RUNS.append(dict(scene=sc, model=meth, score=sn, primary=int(PRIMARY[meth] == sn), split=s,
                                     seed=t, problem=int(bool(uns)), n=n, errors=int(err.sum()),
                                     error_rate=err.mean(), auc=auc, auc_closed=a_cl, auc_open=a_op,
                                     share_open=pi, n_open=int(U.sum()), decomp_resid=resid,
                                     auprc=float(average_precision_score(err, sv)), aurc=aurc, aurc_oracle=oa,
                                     e_aurc=aurc - oa, risk90=at[0.90], ece15=e15, brier=brier,
                                     mean_open=float(sv[U].mean()) if U.any() else np.nan,
                                     mean_correct=float(sv[Cm].mean())))
                    if PRIMARY[meth] == sn and t != "0-4":
                        for c in range(P.shape[1]):
                            m = y == c
                            nc, ne = int(m.sum()), int(err[m].sum())
                            if nc and ne >= 10 and nc - ne >= 10 and c + 1 not in uns:
                                WC.append([sc, meth, sn, s, t, c + 1, nc, ne,
                                           f"{roc_auc_score(err[m], sv[m]):.4f}"])
            if t == "0-4":
                continue
            # ---- раздел D: парный блочный бутстреп ----
            bid = (ys // BLOCK) * bw + xs // BLOCK
            _, inv = np.unique(bid, return_inverse=True)
            G = inv.max() + 1
            prim = {m: Sorted(np.asarray(meths[m][2][PRIMARY[m]], float)) for m in BOOT_MODELS}
            qty = ["auc", "auc_closed"] + (["auc_open"] if U.any() else [])

            pt = all_aucs(np.ones(n), info, prim, U)
            rng = np.random.default_rng(SEED)
            D = {(m, q): [] for m in BOOT_MODELS[1:] for q in qty}
            for _ in range(B):
                cb = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
                r = all_aucs(cb[inv], info, prim, U)
                for (m, q) in D:
                    D[(m, q)].append(r[(m, q)] - r[("softmax", q)])
            for (m, q), d in D.items():
                d = np.array(d)
                d = d[np.isfinite(d)]
                lo, hi = np.percentile(d, [2.5, 97.5])
                p2 = min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))
                BOOT.append(dict(scene=sc, split=s, seed=t, problem=int(bool(uns)), contrast=f"{m}-softmax",
                                 quantity=q, delta=pt[(m, q)] - pt[("softmax", q)], boot_mean=float(d.mean()),
                                 lo=float(lo), hi=float(hi), p_two=p2, B_eff=len(d)))
            print(f"  {sc} s{s} t{t}: блоков {G}, пикселей {n}, {time.time() - t0:.0f} с", flush=True)
    q = bh([r["p_two"] for r in BOOT])
    for r, qq in zip(BOOT, q, strict=True):
        r["q_bh"] = qq

    def dump(name, rows):
        with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.3e}" if k == "decomp_resid" else f"{v:.6f}" if isinstance(v, float) else v)
                            for k, v in r.items()})

    dump("runs.csv", RUNS)
    dump("boot.csv", BOOT)
    with open(os.path.join(OUT, "coverage.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scene", "split", "class", "train_px", "test_px"])
        w.writerows(COV)
    with open(os.path.join(OUT, "withinclass.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scene", "model", "score", "split", "seed", "class", "n_px", "n_errors", "within_class_auc"])
        w.writerows(WC)
    with open(os.path.join(OUT, "environment.txt"), "w", encoding="utf-8") as f:
        f.write(f"python {sys.version.split()[0]}\nnumpy {np.__version__}\nsklearn {sklearn.__version__}\n"
                f"platform {platform.platform()}\nOMP/MKL/OPENBLAS_NUM_THREADS=1\nB={B} seed={SEED} block={BLOCK}\n"
                f"wall_s {time.time() - t0:.0f}\n")
    print(f"готово: {len(RUNS)} строк runs, {len(BOOT)} контрастов, {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
