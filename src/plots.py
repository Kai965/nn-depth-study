"""Графики для блокнотов и пояснительной записки. Каждый график отвечает на один вопрос."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data import CLASS_NAMES, CLASS_NAMES_RU, ROOT  # noqa: E402

FIG = ROOT / "reports" / "figures"
RES = ROOT / "experiments" / "results"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 110})
COLORS = {"softmax": "#7f7f7f", "mlp1": "#9ecae1", "mlp3": "#3182bd", "mlp8": "#08519c",
          "mlp8_sigmoid": "#d62728", "mlp8_bn_do": "#ff7f0e", "cnn2": "#74c476", "cnn6_bn": "#006d2c"}


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    return FIG / f"{name}.png"


def examples(x, y):
    """Вопрос: как выглядят классы и почему некоторые похожи?"""
    fig, axs = plt.subplots(3, 10, figsize=(11, 3.8))
    for c in range(10):
        idx = np.where(y == c)[0][:3]
        for r, i in enumerate(idx):
            axs[r, c].imshow(x[i, ..., 0], cmap="gray"); axs[r, c].axis("off")
        axs[0, c].set_title(f"{c}: {CLASS_NAMES_RU[c]}", fontsize=8)
    return save(fig, "eda_examples")


def class_balance(y_tr, y_va, y_te):
    """Вопрос: сбалансированы ли классы во всех частях разбиения?"""
    fig, ax = plt.subplots(figsize=(9, 3.4))
    w = 0.27; xx = np.arange(10)
    for k, (yy, lab) in enumerate([(y_tr, "train (54 000)"), (y_va, "val (6 000)"), (y_te, "test (10 000)")]):
        ax.bar(xx + (k - 1) * w, np.bincount(yy, minlength=10) / len(yy) * 100, w, label=lab)
    ax.set_xticks(xx, CLASS_NAMES_RU, rotation=30, ha="right"); ax.set_ylabel("Доля, %")
    ax.set_ylim(0, 12); ax.legend(ncol=3, loc="lower center")
    return save(fig, "eda_class_balance")


def mean_images(x, y):
    """Вопрос: насколько различаются «средние силуэты» классов?"""
    fig, axs = plt.subplots(1, 10, figsize=(11, 1.8))
    for c in range(10):
        axs[c].imshow(x[y == c, ..., 0].mean(0), cmap="magma"); axs[c].axis("off")
        axs[c].set_title(CLASS_NAMES_RU[c], fontsize=8)
    return save(fig, "eda_mean_images")


def intensity(x, y):
    """Вопрос: как распределены яркости и площадь предмета по классам?"""
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].hist(x[::20].ravel(), bins=50, color="#3182bd"); ax[0].set_yscale("log")
    ax[0].set_xlabel("Яркость пикселя (0–1)"); ax[0].set_ylabel("Число пикселей (лог)")
    area = (x[..., 0] > 0.1).mean((1, 2)) * 100
    data = [area[y == c] for c in range(10)]
    ax[1].boxplot(data, showfliers=False); ax[1].set_xticks(range(1, 11), CLASS_NAMES_RU, rotation=40, ha="right")
    ax[1].set_ylabel("Площадь предмета, % кадра")
    return save(fig, "eda_intensity_area")


def learning_curves(runs_dir, models, seed=0):
    """Вопрос: как ведут себя ошибки обучения и валидации у разных архитектур?"""
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for m in models:
        h = json.loads((runs_dir / f"{m}-s{seed}.json").read_text())["history"]
        ep = np.arange(1, len(h["loss"]) + 1)
        axs[0].plot(ep, h["val_accuracy"], "-o", ms=2.5, color=COLORS[m], label=m)
        axs[1].plot(ep, h["loss"], "--", color=COLORS[m], lw=1)
        axs[1].plot(ep, h["val_loss"], "-", color=COLORS[m], lw=1.6, label=m)
    axs[0].set_title("Точность на валидации"); axs[0].set_xlabel("Эпоха"); axs[0].set_ylim(0.8, 0.95)
    axs[1].set_title("Loss: пунктир — обучение, линия — валидация"); axs[1].set_xlabel("Эпоха")
    axs[1].set_ylim(0, 0.7); axs[0].legend(fontsize=8, ncol=2)
    return save(fig, "learning_curves")


def accuracy_vs_depth(summary: pd.DataFrame):
    """Вопрос: растёт ли точность вместе с глубиной и числом параметров?"""
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    s = summary
    axs[0].barh(s.model, s.val_acc_mean * 100, xerr=s.val_acc_ci95 * 100,
                color=[COLORS[m] for m in s.model], capsize=3)
    for i, (v, h) in enumerate(zip(s.val_acc_mean, s.val_acc_ci95)):
        axs[0].text((v + h) * 100 + 0.25, i, f"{v * 100:.2f}".replace(".", ","), va="center", fontsize=8)
    axs[0].set_xlim(80, 97); axs[0].invert_yaxis(); axs[0].set_xlabel("Точность на валидации, % (среднее ± 95 % ДИ)")
    for _, r in s.iterrows():
        axs[1].scatter(r.params / 1000, r.val_acc_mean * 100, s=40 + 12 * r.depth, color=COLORS[r.model])
        axs[1].annotate(r.model, (r.params / 1000, r.val_acc_mean * 100), xytext=(4, 3),
                        textcoords="offset points", fontsize=8)
    axs[1].set_xlabel("Число параметров, тыс."); axs[1].set_ylabel("Точность, %")
    axs[1].set_title("Размер точки — глубина (число слоёв с весами)")
    return save(fig, "accuracy_vs_depth")


def gap_and_time(summary: pd.DataFrame):
    """Вопрос: где начинается переобучение и сколько стоит глубина по времени?"""
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    axs[0].bar(summary.model, summary.gap_mean * 100, color=[COLORS[m] for m in summary.model])
    axs[0].set_ylabel("train − val, п. п."); axs[0].set_title("Разрыв точности (признак переобучения)")
    axs[1].bar(summary.model, summary.sec_per_epoch, color=[COLORS[m] for m in summary.model])
    axs[1].set_yscale("log"); axs[1].set_ylabel("секунд на эпоху (лог)"); axs[1].set_title("Время обучения на CPU")
    for a in axs:
        a.tick_params(axis="x", rotation=35)
    return save(fig, "gap_time")


def gradients(g: dict):
    """Вопрос: доходит ли сигнал ошибки до первых слоёв глубокой сети?"""
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, key, title in [(axs[0], "init", "Случайная инициализация"),
                           (axs[1], "after_1_epoch", "После 1 эпохи обучения")]:
        for m in ["mlp8", "mlp8_sigmoid", "mlp8_bn_do"]:
            v = g[m][key]
            ax.semilogy(range(1, len(v) + 1), v, "-o", ms=3, color=COLORS[m], label=m)
        ax.set_title(title); ax.set_xlabel("Номер слоя (1 — ближайший ко входу)")
    axs[0].set_ylabel("Норма градиента по весам слоя"); axs[0].legend()
    return save(fig, "gradients_by_layer")


def confusion(cm: np.ndarray, title: str, name: str):
    fig, ax = plt.subplots(figsize=(7.2, 6))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() * 0.6 else "black")
    ax.set_xticks(range(10), CLASS_NAMES_RU, rotation=45, ha="right"); ax.set_yticks(range(10), CLASS_NAMES_RU)
    ax.set_xlabel("Прогноз"); ax.set_ylabel("Истина"); ax.set_title(title); ax.grid(False)
    fig.colorbar(im, fraction=0.046)
    return save(fig, name)


def per_class_f1(tables: dict):
    """Вопрос: какие классы выигрывают от свёрточной архитектуры?"""
    fig, ax = plt.subplots(figsize=(10, 3.6))
    w = 0.8 / len(tables); xx = np.arange(10)
    for k, (m, t) in enumerate(tables.items()):
        ax.bar(xx + (k - (len(tables) - 1) / 2) * w, t.loc[CLASS_NAMES, "f1-score"], w,
               color=COLORS[m], label=m)
    ax.set_xticks(xx, CLASS_NAMES_RU, rotation=30, ha="right"); ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("F1 на тесте"); ax.legend(ncol=len(tables))
    return save(fig, "per_class_f1")


def error_gallery(x, y_true, y_pred, proba, n=24, name="errors_gallery"):
    wrong = np.where(y_true != y_pred)[0]
    conf = proba[wrong, y_pred[wrong]]
    pick = wrong[np.argsort(-conf)][:n]
    cols = 8; rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(12, 1.9 * rows))
    for ax in axs.ravel():
        ax.axis("off")
    for ax, i in zip(axs.ravel(), pick):
        ax.imshow(x[i, ..., 0], cmap="gray")
        ax.set_title(f"№{i}\n{CLASS_NAMES_RU[y_true[i]]} → {CLASS_NAMES_RU[y_pred[i]]}\n{proba[i, y_pred[i]]:.2f}",
                     fontsize=7, color="#b0102b")
    return save(fig, name), pick


def robustness(r: dict):
    grid, acc = r["grid"], r["acc"]
    titles = {"noise": "Гауссов шум, σ", "shift": "Сдвиг, пикселей", "brightness": "Яркость, множитель",
              "contrast": "Контраст, множитель"}
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, kind in zip(axs, grid):
        for m, v in acc.items():
            ax.plot(range(len(grid[kind])), np.array(v[kind]) * 100, "-o", ms=3, color=COLORS[m], label=m)
        ax.set_xticks(range(len(grid[kind])), grid[kind]); ax.set_title(titles[kind])
    axs[0].set_ylabel("Точность на тесте, %"); axs[0].legend(fontsize=7)
    return save(fig, "robustness")


def saliency_grid(items, name="saliency"):
    fig, axs = plt.subplots(2, len(items), figsize=(1.6 * len(items), 3.6))
    for k, (img, sal, title) in enumerate(items):
        axs[0, k].imshow(img, cmap="gray"); axs[0, k].axis("off"); axs[0, k].set_title(title, fontsize=7)
        axs[1, k].imshow(img, cmap="gray"); axs[1, k].imshow(sal, cmap="inferno", alpha=0.6); axs[1, k].axis("off")
    return save(fig, name)
