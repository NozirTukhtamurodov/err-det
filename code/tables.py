"""Таблицы 1–4 и S1–S7 из results/*.csv (их пишет code/analyze_hsi.py); руками числа не вписываются.
Пишет results/tables/<имя>.md (Markdown, как в статье).
Запуск из корня репозитория: python code/tables.py
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.dirname(HERE)
RES = os.path.join(ART, "results")

R = pd.read_csv(os.path.join(RES, "runs.csv"))
BT = pd.read_csv(os.path.join(RES, "boot.csv"))
COV = pd.read_csv(os.path.join(RES, "coverage.csv"))
WC = pd.read_csv(os.path.join(RES, "withinclass.csv"))
PRIM = {"softmax": "1-p_max", "mc_dropout": "1-mean_p_max", "evidential": "1-b_max", "nsu": "1-T", "ensemble": "MI"}
NAME = {"softmax": "Softmax", "mc_dropout": "MC dropout", "evidential": "Evidential", "nsu": "One-vs-rest",
        "ensemble": "Ensemble"}
SC = {"pavia_u": "Pavia University", "salinas": "Salinas"}
SCORE = {"1-p_max": "1 − max p", "H": "H(p)", "1-mean_p_max": "1 − max p̄", "PE": "H(p̄)", "MI": "MI",
         "1-b_max": "1 − max b", "u=K/S": "u = K/S", "H(alpha/S)": "H(α/S)", "1-T": "1 − T", "-(T-F)": "−(T − F)",
         "H(mean)": "H(p̄)"}
NINE = ("softmax", "mc_dropout", "evidential", "nsu")
CONTR = {"mc_dropout-softmax": "MC dropout − softmax", "evidential-softmax": "Evidential − softmax",
         "nsu-softmax": "One-vs-rest − softmax"}
QTY = {"auc": "AUC", "auc_closed": "closed-set AUC", "auc_open": "open-set AUC"}
CLASSES = {
    "pavia_u": ["Asphalt", "Meadows", "Gravel", "Trees", "Painted metal sheets", "Bare soil", "Bitumen",
                "Self-blocking bricks", "Shadows"],
    "salinas": ["Broccoli green weeds 1", "Broccoli green weeds 2", "Fallow", "Fallow rough plow", "Fallow smooth",
                "Stubble", "Celery", "Grapes untrained", "Soil vineyard develop", "Corn senesced green weeds",
                "Lettuce romaine 4 wk", "Lettuce romaine 5 wk", "Lettuce romaine 6 wk", "Lettuce romaine 7 wk",
                "Vineyard untrained", "Vineyard vertical trellis"]}


def f3(x):
    return f"{x:.3f}"


def fmt(x, how=None):
    if how == "pct":
        return f"{100 * x:.0f}"
    if how == "d":
        return f"{x:+.3f}".replace("-", "−")
    if how == "2":
        return f"{x:.2f}"
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    return f3(x)


def sel(sc, p, model, score=None):
    d = R[R.scene == sc]
    if p != "all":
        d = d[d.problem == int(p)]
    if model == "all":
        return d[d.primary == 1]
    d = d[d.model == model]
    return d[d.score == (score or PRIM[model])]


def md(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def msd(d, q, how=None):
    d = d[q].dropna()
    return fmt(d.mean(), how) if len(d) == 1 else f"{fmt(d.mean(), how)} ({fmt(d.std(), how)})"


def t1():
    rows = [["Softmax", "1 − max p", "yes", "[0, 1 − 1/K]"],
            ["MC dropout", "1 − max p̄, MI", "yes", "[0, 1 − 1/K]; [0, ln K]"],
            ["Ensemble", "MI", "yes", "[0, ln K]"],
            ["Evidential", "1 − max b, u = K/S", "no", "(0, 1); (0, 1]"],
            ["One-vs-rest", "1 − T at the predicted class", "no", "(0, 1)"]]
    return ("**Table 1.** Uncertainty scores used in this study, whether they are invariant to adding the same "
            "constant to all logits of a pixel (Proposition 2), and their range. A shift-invariant score cannot "
            "register that all class outputs of a pixel are low.\n\n"
            + md(["Model", "Score", "Shift-invariant", "Range"], rows))


def t2():
    rows = []
    for sc in SC:
        for m in NINE + ("ensemble",):
            d = sel(sc, "all", m)
            dd = R[(R.scene == sc) & (R.primary == 1) & R.model.isin(NINE)]
            rk = dd.assign(rk=dd.groupby(["split", "seed"]).aurc.rank(method="min"))
            r1 = str(int(((rk.model == m) & (rk.rk == 1)).sum())) + " of 9" if m in NINE else "—"
            rows.append([SC[sc], NAME[m], SCORE[PRIM[m]], msd(d, "error_rate"), msd(d, "auc"), msd(d, "e_aurc"),
                         f3(d.risk90.mean()), f3(d.ece15.mean()), f3(d.brier.mean()), r1])
    return ("**Table 2.** Averaged comparison: error rate, error-detection AUC of the primary score, excess area "
            "under the risk–coverage curve (eq. (2)), risk at 90 % coverage, expected calibration error (eq. (3)) and "
            "Brier score; mean (SD) over the nine runs (three splits × three seeds). Ensemble: one run on split 0. "
            "Last column: runs in which the model has the lowest AURC of the four nine-run models.\n\n"
            + md(["Scene", "Model", "Score", "Error rate", "AUC", "E-AURC", "Risk at 90 %", "ECE", "Brier",
                  "Lowest AURC"], rows))


def t3():
    rows = []
    items = [(m, PRIM[m]) for m in NINE + ("ensemble",)] + [("mc_dropout", "MI"), ("evidential", "u=K/S")]
    for sc in SC:
        for m, s in items:
            d = sel(sc, 1, m, s)
            if not len(d):
                continue
            full = sel(sc, 0, m, s)
            rows.append([SC[sc], NAME[m], SCORE[s], f3(d.share_open.mean()), msd(d, "auc"), msd(d, "auc_closed"),
                         msd(d, "auc_open"), msd(full, "auc") if len(full) else "—"])
    return ("**Table 3.** Decomposition of error-detection AUC on the problem splits (Pavia University split 0, "
            "Salinas split 1; Proposition 1): open-set share π, AUC for all errors, closed-set AUC and open-set AUC, "
            "mean (SD) over the three runs (ensemble: one run). Last column: AUC on the fully trained splits (six "
            "runs), where it equals the closed-set AUC. The ensemble was trained on split 0 only, which is a problem "
            "split on Pavia University and a fully trained split on Salinas.\n\n"
            + md(["Scene", "Model", "Score", "π", "AUC", "Closed-set AUC", "Open-set AUC", "AUC, fully trained"], rows))


def t4():
    rows = []
    for con in CONTR:
        for q in QTY:
            r = [CONTR[con], QTY[q]]
            for sc in SC:
                for p in (0, 1):
                    d = BT[(BT.scene == sc) & (BT.problem == p) & (BT.contrast == con) & (BT.quantity == q)]
                    r.append("—" if not len(d) else
                             f"{fmt(d.delta.mean(), 'd')}; {int((d.lo > 0).sum())}/{int((d.hi < 0).sum())}/"
                             f"{int(((d.lo <= 0) & (d.hi >= 0)).sum())}")
            rows.append(r)
    return ("**Table 4.** Paired contrasts with softmax (same split, seed and test pixels; primary scores). Cell: "
            "mean difference over runs; number of runs whose 95 % blocked-bootstrap interval lies above zero / below "
            "zero / contains zero. Fully trained: six runs per scene; problem split: three runs. Open-set AUC exists "
            "only on problem splits.\n\n"
            + md(["Contrast", "Quantity", "PU, fully trained", "PU, problem", "SA, fully trained", "SA, problem"], rows)
            + "\n\nPU = Pavia University; SA = Salinas.")


def s1():
    out = []
    for sc in SC:
        d = COV[COV.scene == sc]
        rows = []
        for c, name in enumerate(CLASSES[sc], 1):
            x = d[d["class"] == c].set_index("split")
            rows.append([c, name] + [("**0**" if x.loc[s, "train_px"] == 0 else f"{x.loc[s, 'train_px']:,}")
                                     for s in (0, 1, 2)] + [f"{x.loc[s, 'test_px']:,}" for s in (0, 1, 2)])
        rows.append(["", "Total"] + [f"{d[d.split == s].train_px.sum():,}" for s in (0, 1, 2)]
                    + [f"{d[d.split == s].test_px.sum():,}" for s in (0, 1, 2)])
        out.append(f"*{SC[sc]}*\n\n" + md(["Class", "Name", "Train s0", "Train s1", "Train s2", "Test s0", "Test s1",
                                            "Test s2"], rows))
    return ("**Table S1.** Coverage of every split: training and test pixels per class. Classes with no training "
            "pixel are in bold. Test pixels exclude the 6-pixel buffer around training pixels.\n\n" + "\n\n".join(out))


def s2():
    rows = []
    for sc in SC:
        for m in NINE + ("ensemble",):
            for s in R[(R.scene == sc) & (R.model == m)].score.unique():
                a = sel(sc, "all", m, s)
                rows.append([SC[sc], NAME[m], SCORE[s] + (" *" if s == PRIM[m] else ""), msd(a, "auc"),
                             msd(sel(sc, 0, m, s), "auc") if len(sel(sc, 0, m, s)) else "—",
                             msd(sel(sc, 1, m, s), "auc") if len(sel(sc, 1, m, s)) else "—", msd(a, "e_aurc")])
    return ("**Table S2.** All scores: error-detection AUC over all runs, on the fully trained splits and on the "
            "problem split, and E-AURC over all runs; mean (SD). * marks the primary score of each model.\n\n"
            + md(["Scene", "Model", "Score", "AUC, all runs", "AUC, fully trained", "AUC, problem split", "E-AURC"],
                 rows))


def s3():
    rows = []
    items = [(m, PRIM[m]) for m in NINE + ("ensemble",)] + [("mc_dropout", "MI"), ("evidential", "u=K/S")]
    for sc in SC:
        for m, s in items:
            d = sel(sc, 1, m, s).sort_values("seed")
            for _, r in d.iterrows():
                rec = r.share_open * r.auc_open + (1 - r.share_open) * r.auc_closed
                rows.append([SC[sc], NAME[m], SCORE[s], r.seed, f"{r.errors:,}", f"{r.n_open:,}", f3(r.share_open),
                             f3(r.auc_closed), f3(r.auc_open), f3(rec), f3(r.auc)])
    return ("**Table S3.** Per-run decomposition on the problem splits: errors, pixels of absent classes, open-set "
            "share π, closed-set and open-set AUC, the AUC recomposed by Proposition 1, and the AUC computed "
            "directly.\n\n" + md(["Scene", "Model", "Score", "Seed", "Errors", "Absent-class pixels", "π",
                                 "Closed-set AUC", "Open-set AUC", "Recomposed", "AUC"], rows))


def s4():
    rows = []
    for _, r in BT.iterrows():
        rows.append([SC[r.scene], r.split, r.seed, CONTR[r.contrast], QTY[r.quantity], fmt(r.delta, "d"),
                     f"[{fmt(r.lo, 'd')}, {fmt(r.hi, 'd')}]", f3(r.p_two), f3(r.q_bh)])
    return (f"**Table S4.** Every per-run contrast: point difference, 95 % blocked-bootstrap interval (B = 3000, "
            f"seed 1337), two-sided bootstrap p-value and Benjamini–Hochberg q over all {len(BT)} contrasts.\n\n"
            + md(["Scene", "Split", "Seed", "Contrast", "Quantity", "Δ", "95 % interval", "p", "q (BH)"], rows))


def s5():
    rows = []
    for con in CONTR:
        for q in QTY:
            for sc in SC:
                for p in (0, 1):
                    d = BT[(BT.scene == sc) & (BT.problem == p) & (BT.contrast == con) & (BT.quantity == q)]
                    if not len(d):
                        continue
                    rows.append([CONTR[con], QTY[q], SC[sc], "problem" if p else "fully trained", len(d)]
                                + [f"{int(((d.delta > t) & (d.lo > 0)).sum())}/{int(((d.delta < -t) & (d.hi < 0)).sum())}"  # noqa: E501
                                   for t in (0.01, 0.02, 0.03, 0.05)])
    return ("**Table S5.** Threshold sensitivity: runs with Δ > t and interval above zero / runs with Δ < −t and "
            "interval below zero, for t = 0.01, 0.02, 0.03, 0.05.\n\n"
            + md(["Contrast", "Quantity", "Scene", "Splits", "Runs", "t = 0.01", "t = 0.02", "t = 0.03", "t = 0.05"],
                 rows))


def s6():
    rows = []
    for sc in SC:
        for m in NINE + ("ensemble",):
            rows.append([SC[sc], NAME[m], SCORE[PRIM[m]], msd(sel(sc, "all", m), "auprc"),
                         msd(sel(sc, 0, m), "auprc") if len(sel(sc, 0, m)) else "—",
                         msd(sel(sc, 1, m), "auprc") if len(sel(sc, 1, m)) else "—"])
    return ("**Table S6.** Area under the precision–recall curve for errors (average precision) of the primary "
            "scores; mean (SD). Its chance level equals the error rate (Table 2).\n\n"
            + md(["Scene", "Model", "Score", "All runs", "Fully trained", "Problem split"], rows))


def s7():
    rows = []
    for sc in SC:
        for m in NINE:
            d = WC[(WC.scene == sc) & (WC.model == m)]
            rows.append([SC[sc], NAME[m], SCORE[PRIM[m]], len(d), f"{d.within_class_auc.mean():.3f} "
                         f"({d.within_class_auc.std():.3f})"])
    return ("**Table S7.** Within-class AUC of the primary scores for trained classes (classes with at least 10 errors "
            "and 10 correct pixels in a run): number of class × run cells and mean (SD) over them.\n\n"
            + md(["Scene", "Model", "Score", "Cells", "Within-class AUC"], rows))


TABLES = dict(t1=t1, t2=t2, t3=t3, t4=t4, s1=s1, s2=s2, s3=s3, s4=s4, s5=s5, s6=s6, s7=s7)

def main():
    d = os.path.join(RES, "tables")
    os.makedirs(d, exist_ok=True)
    for name, f in TABLES.items():
        with open(os.path.join(d, name + ".md"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(f() + "\n")
    print(f"таблиц записано: {len(TABLES)} в results/tables/")


if __name__ == "__main__":
    main()
