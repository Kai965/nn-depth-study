"""Схемы архитектуры системы и свёрточной сети для записки и презентации."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"


def box(ax, x, y, w, h, title, sub, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="#333333", lw=1.1))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=10, weight="bold")
    ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=7.6, color="#222222")


def arrow(ax, a, b, text=None):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, lw=1.1, color="#444444"))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.12, text, fontsize=7, ha="center", color="#555555")


def system():
    fig, ax = plt.subplots(figsize=(12, 6.6))
    ax.set_xlim(0, 12); ax.set_ylim(-0.5, 6.4); ax.axis("off")
    D, M, E, U = "#dbe9f6", "#e3f1dc", "#fdebd3", "#efe1f3"
    box(ax, 0.2, 4.6, 2.2, 1.2, "get_data.py", "GitHub Zalando → MD5\nSHA-256 → checksums.json", D)
    box(ax, 2.9, 4.6, 2.2, 1.2, "data/raw → interim", "IDX .gz → npz uint8", D)
    box(ax, 5.6, 4.6, 2.4, 1.2, "data.py", "стратиф. split 54k/6k/10k\nнормализация /255", D)
    box(ax, 8.5, 4.6, 3.2, 1.2, "configs/experiments.yaml", "8 моделей, сиды, lr, батч,\nранняя остановка", "#f5f5f5")
    box(ax, 8.5, 2.6, 3.2, 1.3, "models.py + train.py", "фабрика архитектур\nобучение, детерминизм", M)
    box(ax, 5.6, 2.6, 2.4, 1.3, "Артефакты запусков", "models/*.keras · runs/*.json\nlog.csv (журнал)", M)
    box(ax, 0.2, 2.6, 2.4, 1.3, "evaluate.py", "ДИ · Уэлч+Холм · тест 1 раз\nМакнемар · по классам", E)
    box(ax, 2.9, 2.6, 2.2, 1.3, "analysis.py", "градиенты по слоям\nустойчивость · saliency", E)
    box(ax, 0.2, 0.4, 2.4, 1.3, "Блокноты и записка", "01_eda · 02_experiments\nreports/figures", E)
    box(ax, 2.9, 0.4, 2.2, 1.3, "inference.py", "предобработка · порог 0,6\nотказ · логи без ПДн", U)
    box(ax, 5.6, 0.4, 2.4, 1.3, "Streamlit", "сравнение архитектур\nна одном изображении", U)
    box(ax, 8.5, 0.4, 3.2, 1.3, "CLI", "коды выхода 0/1/2/3\nдля автоматизации", U)
    arrow(ax, (2.4, 5.2), (2.9, 5.2)); arrow(ax, (5.1, 5.2), (5.6, 5.2))
    arrow(ax, (8.0, 4.75), (8.9, 3.9), "данные")
    arrow(ax, (10.1, 4.6), (10.1, 3.9), "конфигурация")
    arrow(ax, (8.5, 3.25), (8.0, 3.25))
    arrow(ax, (5.6, 3.25), (5.1, 3.25))
    ax.add_patch(FancyArrowPatch((5.9, 3.9), (1.4, 3.9), connectionstyle="arc3,rad=0.18",
                                 arrowstyle="-|>", mutation_scale=12, lw=1.1, color="#444444"))
    ax.text(3.65, 4.33, "чтение артефактов", fontsize=7, ha="center", color="#555555")
    arrow(ax, (1.4, 2.6), (1.4, 1.7)); arrow(ax, (3.2, 2.6), (2.3, 1.7))
    arrow(ax, (6.3, 2.6), (4.7, 1.7), "веса")
    arrow(ax, (5.1, 1.05), (5.6, 1.05))
    ax.add_patch(FancyArrowPatch((4.0, 0.4), (10.1, 0.4), connectionstyle="arc3,rad=0.12",
                                 arrowstyle="-|>", mutation_scale=12, lw=1.1, color="#444444"))
    for (x, t, c) in [(0.25, "Данные", D), (3.0, "Обучение", M), (5.75, "Оценка и анализ", E), (8.6, "Прототип", U)]:
        ax.add_patch(FancyBboxPatch((x, 6.0), 0.3, 0.25, boxstyle="round,pad=0.01", fc=c, ec="#333"))
        ax.text(x + 0.4, 6.12, t, va="center", fontsize=8.5)
    fig.tight_layout(); fig.savefig(OUT / "system_architecture.png", dpi=200); plt.close(fig)


def cnn():
    layers = [("Вход\n28×28×1", "#f0f0f0"),
              ("Conv 3×3·32\nBN·ReLU ×2", "#dbe9f6"), ("MaxPool 2×2\nDropout 0,25", "#eeeeee"),
              ("Conv 3×3·64\nBN·ReLU ×2", "#c6dbef"), ("MaxPool 2×2\nDropout 0,25", "#eeeeee"),
              ("Conv 3×3·128\nBN·ReLU ×2", "#9ecae1"), ("MaxPool 2×2\nDropout 0,25", "#eeeeee"),
              ("Flatten\n3×3×128", "#f0f0f0"), ("Dense 128 ReLU\nDropout 0,4", "#e3f1dc"), ("Softmax\n10 классов", "#fdebd3")]
    fig, ax = plt.subplots(figsize=(13, 2.6))
    ax.set_xlim(0, len(layers) * 1.3); ax.set_ylim(0, 2.2); ax.axis("off")
    sizes = ["28×28", "28×28", "14×14", "14×14", "7×7", "7×7", "3×3", "1152", "128", "10"]
    for i, (t, c) in enumerate(layers):
        x = i * 1.3 + 0.05
        ax.add_patch(FancyBboxPatch((x, 0.55), 1.05, 1.2, boxstyle="round,pad=0.02", fc=c, ec="#333"))
        ax.text(x + 0.525, 1.15, t, ha="center", va="center", fontsize=7.6)
        ax.text(x + 0.525, 0.32, sizes[i], ha="center", fontsize=7.4, color="#555")
        if i:
            ax.add_patch(FancyArrowPatch((x - 0.2, 1.15), (x, 1.15), arrowstyle="-|>", mutation_scale=9, color="#444"))
    fig.tight_layout(); fig.savefig(OUT / "cnn6_bn_structure.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    system(); cnn(); print("ok")
