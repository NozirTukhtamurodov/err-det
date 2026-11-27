"""Раздел A плана: пересчитанные числа (results/runs.csv) против более раннего расчёта тех же величин
(reference/, 2026-10-03). Пишет results/check_q4a.txt."""
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.dirname(HERE)
Q4A = os.path.join(ART, "reference")
RES = os.path.join(ART, "results")


def rd(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


runs = rd(os.path.join(RES, "runs.csv"))
key = {(r["scene"], r["model"], r["score"], r["split"], r["seed"]): r for r in runs}
lines, worst = [], {}
pairs = [("error_rate", "error_rate", 1e-4), ("auc_raw", "auc", 1e-4), ("risk_at_cov_0.90", "risk90", 1e-4),
         ("aurc", "aurc", 1e-5), ("aurc_oracle", "aurc_oracle", 1e-5), ("aurc_excess", "e_aurc", 1e-5)]
n = 0
for q in rd(os.path.join(Q4A, "Q4a_1_2_auc_riskcoverage.csv")):
    r = key[(q["scene"], q["method"], q["score"], q["split"], q["train_seed"])]
    n += 1
    for a, b, tol in pairs:
        d = abs(float(q[a]) - float(r[b]))
        worst[b] = max(worst.get(b, 0), d)
        if d > tol:
            lines.append(f"РАСХОЖДЕНИЕ {q['scene']} {q['method']} {q['score']} s{q['split']} t{q['train_seed']} "
                         f"{b}: {q[a]} vs {r[b]}")
cal = {(r["scene"], r["model"], r["split"], r["seed"]): r for r in runs}
for q in rd(os.path.join(Q4A, "Q4a_3_calibration.csv")):
    r = cal[(q["scene"], q["method"], q["split"], q["train_seed"])]
    n += 1
    for a, b in (("ECE15", "ece15"), ("brier_sum_over_K", "brier")):
        d = abs(float(q[a]) - float(r[b]))
        worst[b] = max(worst.get(b, 0), d)
        if d > 1e-4:
            lines.append(f"РАСХОЖДЕНИЕ калибровка {q['scene']} {q['method']} s{q['split']} {b}: {q[a]} vs {r[b]}")
for q in rd(os.path.join(Q4A, "Q4a_4_unseen.csv")):
    r = key[(q["scene"], q["method"], q["score"], q["split"], q["train_seed"])]
    n += 1
    for a, b in (("share_errors_in_unseen", "share_open"), ("mean_score_unseen", "mean_open"),
                 ("mean_score_seen_correct", "mean_correct")):
        d = abs(float(q[a]) - float(r[b]))
        worst[b] = max(worst.get(b, 0), d)
        if d > 1e-4:
            lines.append(f"РАСХОЖДЕНИЕ open-set {q['scene']} {q['method']} {q['score']} s{q['split']} {b}")
verdict = "ПРОЙДЕНА" if not lines else f"НЕ ПРОЙДЕНА ({len(lines)} расхождений)"
txt = [f"Проверка A: сверено строк {n}; {verdict}",
       "Максимальные абсолютные разности: " + ", ".join(f"{k} {v:.2e}" for k, v in worst.items())] + lines
res = [abs(float(r["decomp_resid"])) for r in runs]
txt2 = f"Проверка B (точное разложение AUC): строк {len(res)}, max |невязка| = {max(res):.2e}; " + (
    "ПРОЙДЕНА" if max(res) < 1e-9 else "НЕ ПРОЙДЕНА")
with open(os.path.join(RES, "check_q4a.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(txt) + "\n" + txt2 + "\n")
print("\n".join(txt[:2]))
print(txt2)
