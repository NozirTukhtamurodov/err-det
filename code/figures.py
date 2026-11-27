"""Рисунки гиперспектральной статьи: Fig. 1 (разложение AUC) из results/runs.csv,
Fig. S1 (кривые риск–покрытие одного прогона) из outputs/hsi_outputs_q1/*.npz (только чтение).
Запуск из корня репозитория: python code/figures.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from style import BLUE, GREY, ORANGE, plt  # noqa: E402

plt.rcParams["font.family"] = ["Times New Roman", "DejaVu Serif"]   # Liberation Serif на этой машине нет

sys.path.insert(0, HERE)
from analyze_hsi import PRIMARY, load, softmax  # noqa: E402

OUT = os.path.join(ART, "figures")
os.makedirs(OUT, exist_ok=True)
R = pd.read_csv(os.path.join(ART, "results", "runs.csv"))
NAME = {"softmax": "Softmax", "mc_dropout": "MC dropout", "evidential": "Evidential", "nsu": "One-vs-rest",
        "ensemble": "Ensemble"}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print("записан рисунок", name)


def fig1():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, (sc, title) in zip(axs, (("pavia_u", "(a) Pavia University, split 0"), ("salinas", "(b) Salinas, split 1")),
                               strict=True):
        d = R[(R.scene == sc) & (R.problem == 1) & (R.primary == 1)]
        ms = [m for m in ("softmax", "mc_dropout", "evidential", "nsu", "ensemble") if (d.model == m).any()]
        x = np.arange(len(ms))
        g = d.groupby("model")[["auc_closed", "auc_open", "auc"]].mean().loc[ms]
        ax.bar(x - 0.19, g.auc_closed, 0.36, color=BLUE, edgecolor="white", linewidth=0.6, label="closed-set AUC")
        ax.bar(x + 0.19, g.auc_open, 0.36, color=ORANGE, edgecolor="white", linewidth=0.6, hatch="///",
               label="open-set AUC")
        ax.scatter(x, g.auc, marker="D", s=26, color="black", zorder=3, label="AUC, all errors")
        ax.axhline(0.5, color=GREY, lw=0.7, ls="--")
        ax.set_xticks(x, [NAME[m] for m in ms], rotation=20, ha="right")
        ax.set_ylim(0, 1.02)
        ax.set_title(title, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, lw=0.4, color="#dddddd")
        ax.set_axisbelow(True)
    axs[0].set_ylabel("AUC (mean over runs)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, "fig1")


def rcurve(err, score):
    o = np.argsort(score, kind="mergesort")
    i = np.arange(1, len(err) + 1)
    return i / len(err), np.cumsum(err[o]) / i


def figS1():
    sc, s, t = "pavia_u", 0, 1
    d = load(sc, "softmax", s, t)
    y = d["y"].astype(int)
    p = softmax(d["logits"].astype(float))
    e_sm = (p.argmax(1) != y).astype(int)
    d2 = load(sc, "nsu", s, t)
    Ta = 1 / (1 + np.exp(-d2["zT"].astype(float)))
    Fa = 1 / (1 + np.exp(-d2["zF"].astype(float)))
    k = (Ta - Fa).argmax(1)
    e_ov = (k != y).astype(int)
    assert PRIMARY["softmax"] == "1-p_max" and PRIMARY["nsu"] == "1-T"
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    c, r = rcurve(e_sm, 1 - p.max(1))
    ax.plot(c, r, color=BLUE, lw=1.4, label="Softmax, 1 − max p")
    c, r = rcurve(e_ov, 1 - Ta[np.arange(len(k)), k])
    ax.plot(c, r, color=ORANGE, lw=1.4, ls="--", label="One-vs-rest, 1 − T")
    c, r = rcurve(np.sort(e_sm), np.arange(len(e_sm)))
    ax.plot(c, r, color=GREY, lw=1.0, ls=":", label="Oracle (softmax errors)")
    ax.set_xlabel("coverage")
    ax.set_ylabel("risk (error rate among retained)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "figS1")


if __name__ == "__main__":
    fig1()
    figS1()
