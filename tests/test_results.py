"""Проверки опубликованных результатов (без исходных выходов сетей): python -m pytest tests"""
import csv
import hashlib
import os

ART = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ART, "results")


def rows(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_decomposition_exact():
    # Предложение 1: AUC = π·AUC_open + (1 − π)·AUC_closed на каждом прогоне с отсутствующими классами
    r = [x for x in rows("runs.csv") if x["problem"] == "1"]
    assert r
    for x in r:
        pi, a, c, o = (float(x[k]) for k in ("share_open", "auc", "auc_closed", "auc_open"))
        assert abs(pi * o + (1 - pi) * c - a) < 2e-6
        assert abs(float(x["decomp_resid"])) < 1e-9


def test_counts():
    assert len(rows("runs.csv")) == 186
    assert len(rows("boot.csv")) == 126


def test_bh():
    # q-значения Бенджамини–Хохберга пересчитываются из p
    b = rows("boot.csv")
    p = [float(x["p_two"]) for x in b]
    n, order = len(p), sorted(range(len(p)), key=lambda i: p[i])
    q, m = [0.0] * n, 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        m = min(m, p[i] * n / rank)
        q[i] = m
    for x, qq in zip(b, q, strict=True):
        assert abs(float(x["q_bh"]) - qq) < 2e-6


def test_plan_hash():
    with open(os.path.join(ART, "plan", "ANALYSIS_PLAN.md"), "rb") as f:
        h = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(ART, "plan", "ANALYSIS_PLAN.md.sha256"), encoding="utf-8") as f:
        assert h in f.read()
