"""Сводная оценка: статистика по seed на валидации и однократная оценка на тестовой выборке.

Порядок честного эксперимента:
  1) архитектуры сравниваются и выбираются ТОЛЬКО по валидации (5/3 запусков);
  2) тестовая выборка используется один раз в конце — для всех уже обученных моделей
     без какой-либо дальнейшей настройки; y_true/y_pred сохраняются для пересчёта метрик.

Запуск: python -m src.evaluate
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import stats
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from src.data import CLASS_NAMES, ROOT, load_dataset
from src.train import MODELS_DIR, RUNS_DIR, load_config

RESULTS = ROOT / "experiments" / "results"


def load_runs(runs_dir: Path = RUNS_DIR) -> pd.DataFrame:
    rows = [json.loads(p.read_text())["result"] for p in sorted(runs_dir.glob("*.json"))]
    return pd.DataFrame(rows)


def ci95(values) -> tuple[float, float, float]:
    """Среднее и полуширина 95 % доверительного интервала по t-распределению."""
    v = np.asarray(values, dtype=float)
    m = v.mean()
    if len(v) < 2:
        return m, float("nan"), float("nan")
    s = v.std(ddof=1)
    h = stats.t.ppf(0.975, len(v) - 1) * s / np.sqrt(len(v))
    return float(m), float(s), float(h)


def summarize(df: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    out = []
    for m in order:
        g = df[df.model == m]
        if g.empty:
            continue
        mean, sd, h = ci95(g.val_acc)
        out.append({"model": m, "description": g.description.iloc[0], "depth": int(g.depth.iloc[0]),
                    "params": int(g.params.iloc[0]), "runs": len(g), "val_acc_mean": mean,
                    "val_acc_sd": sd, "val_acc_ci95": h, "gap_mean": g.gap_acc.mean(),
                    "epochs_mean": g.epochs_run.mean(), "best_epoch_mean": g.best_epoch.mean(),
                    "time_mean": g.time_s.mean(), "sec_per_epoch": g.sec_per_epoch.mean()})
    return pd.DataFrame(out)


def welch(df: pd.DataFrame, a: str, b: str) -> dict:
    """t-критерий Уэлча для разности средней val_acc двух конфигураций."""
    x, y = df[df.model == a].val_acc.values, df[df.model == b].val_acc.values
    t, p = stats.ttest_ind(x, y, equal_var=False)
    return {"a": a, "b": b, "mean_a": x.mean(), "mean_b": y.mean(), "diff": x.mean() - y.mean(),
            "t": float(t), "p": float(p)}


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """Точный критерий Макнемара (Dietterich, 1998) для двух классификаторов на одном тесте."""
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    n01 = int(np.sum(a_ok & ~b_ok))
    n10 = int(np.sum(~a_ok & b_ok))
    p = stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10, "p": float(p)}


def holm(pvals) -> np.ndarray:
    """Поправка Холма для набора p-значений."""
    pv = np.asarray(pvals, dtype=float)
    order = np.argsort(pv)
    adj = np.empty(len(pv))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pv) - rank) * pv[i]))
        adj[i] = running
    return adj


def mcnemar_pairs(pr, pairs) -> pd.DataFrame:
    """Подтверждающий парный критерий Макнемара на тесте для тех же пар и общих сидов."""
    y = pr["y_true"]
    rows = []
    for a, b in pairs:
        for seed in range(5):
            ka, kb = f"{a}_s{seed}", f"{b}_s{seed}"
            if ka in pr.files and kb in pr.files:
                r = mcnemar(y, pr[ka], pr[kb])
                rows.append({"a": a, "b": b, "seed": seed, **r,
                             "acc_a": float((pr[ka] == y).mean()), "acc_b": float((pr[kb] == y).mean())})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p.values)
    return df


def evaluate_test(order: list[str], cfg: dict) -> pd.DataFrame:
    """Однократная оценка всех сохранённых моделей на тесте; сохраняет предсказания."""
    _, _, (x_te, y_te) = load_dataset(cfg["data"]["val_size"], cfg["data"]["split_seed"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows, preds = [], {"y_true": y_te}
    for m in order:
        accs = []
        for p in sorted(MODELS_DIR.glob(f"{m}-s*.keras")):
            model = tf.keras.models.load_model(p)
            proba = model.predict(x_te, verbose=0, batch_size=1024)
            yp = proba.argmax(1)
            accs.append(float((yp == y_te).mean()))
            seed = int(p.stem.split("-s")[1])
            preds[f"{m}_s{seed}"] = yp
            if seed == 0:
                np.save(RESULTS / f"proba_{m}_s0.npy", proba.astype("float32"))
        mean, sd, h = ci95(accs)
        rows.append({"model": m, "test_acc_mean": mean, "test_acc_sd": sd, "test_acc_ci95": h,
                     "runs": len(accs)})
    np.savez_compressed(RESULTS / "test_predictions.npz", **preds)
    return pd.DataFrame(rows)


def per_class(y_true, y_pred) -> pd.DataFrame:
    rep = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, digits=4)
    return pd.DataFrame({c: rep[c] for c in CLASS_NAMES}).T


def main():
    cfg = load_config()
    order = cfg["models"]
    df = load_runs()
    summ = summarize(df, order)
    RESULTS.mkdir(parents=True, exist_ok=True)
    summ.to_csv(RESULTS / "val_summary.csv", index=False)
    pairs = [("mlp3", "mlp1"), ("mlp8", "mlp3"), ("mlp8_sigmoid", "mlp8"), ("mlp8_bn_do", "mlp8"),
             ("mlp8_bn_do", "mlp3"), ("cnn2", "mlp3"), ("cnn6_bn", "cnn2"), ("mlp1", "softmax")]
    tests = pd.DataFrame([welch(df, a, b) for a, b in pairs])
    tests["p_holm"] = holm(tests.p.values)   # поправка Холма на множественные сравнения
    tests.to_csv(RESULTS / "welch_tests.csv", index=False)
    test = evaluate_test(order, cfg)
    test.to_csv(RESULTS / "test_summary.csv", index=False)
    pr = np.load(RESULTS / "test_predictions.npz")
    y = pr["y_true"]
    mcnemar_pairs(pr, pairs).to_csv(RESULTS / "mcnemar_tests.csv", index=False)
    best_val = summ.sort_values("val_acc_mean", ascending=False).model.iloc[0]
    runner = summ.sort_values("val_acc_mean", ascending=False).model.iloc[1]
    mc = mcnemar(y, pr[f"{best_val}_s0"], pr[f"{runner}_s0"])
    mc2 = mcnemar(y, pr["mlp8_s0"], pr["mlp3_s0"])
    json.dump({"best_by_val": best_val, "runner_up": runner, "mcnemar_best_vs_runner": mc,
               "mcnemar_mlp8_vs_mlp3": mc2}, open(RESULTS / "selection.json", "w"), indent=1)
    for mname in [best_val, "mlp3", "mlp8_bn_do"]:
        yp = pr[f"{mname}_s0"]
        per_class(y, yp).to_csv(RESULTS / f"per_class_{mname}.csv")
        np.savetxt(RESULTS / f"confusion_{mname}.csv", confusion_matrix(y, yp), fmt="%d", delimiter=",")
    print(summ.round(4).to_string())
    print(tests.round(5).to_string())
    print(test.round(4).to_string())
    print("выбрана по валидации:", best_val, "; macro-F1 на тесте:",
          round(f1_score(y, pr[f"{best_val}_s0"], average="macro"), 4))


if __name__ == "__main__":
    main()
