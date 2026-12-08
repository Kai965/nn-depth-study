"""Все графики результатов для записки и презентации (после evaluate и analysis)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import plots  # noqa: E402
from src.data import CLASS_NAMES_RU, load_dataset  # noqa: E402
from src.train import RUNS_DIR  # noqa: E402

RES = ROOT / "experiments" / "results"
# Ручной разбор: тип ошибки и вероятная причина (заполнено после просмотра галереи)
MANUAL = {
"2914": [
"обувь",
"Высокий кроссовок с голенищем: силуэт ботинка"
],
"6061": [
"обувь",
"Босоножка на платформе с закрытой пяткой: силуэт ботинка"
],
"23": [
"разметка",
"Открытый ботинок с ремешками; разметка спорна"
],
"3084": [
"нетипичный",
"Длинное приталенное пальто: силуэт платья"
],
"6127": [
"детали",
"Тёмная рубашка: пуговицы и воротник не видны"
],
"787": [
"разметка",
"Изображение похоже на узкое платье — вероятная ошибка разметки"
],
"8714": [
"обувь",
"Сетчатый кроссовок: просветы как у сандалии"
],
"3787": [
"детали",
"Длинный рукав, воротник не различим"
],
"5938": [
"обувь",
"Низкий ботинок с пёстрой текстурой, похожий на кроссовок"
],
"9260": [
"разметка",
"Короткое полосатое изделие с рукавами — похоже на свитер"
],
"3531": [
"нетипичный",
"Длинный топ на бретелях: силуэт сарафана"
],
"2953": [
"детали",
"Тёмный топ с рукавами, детали неразличимы"
],
"5520": [
"обувь",
"Высокий кед: силуэт ботинка"
],
"5806": [
"детали",
"Короткий рукав и принт — признаки футболки; пуговицы едва видны"
],
"5521": [
"детали",
"Гладкая ткань без пуговиц и воротника"
],
"8919": [
"разметка",
"Длинный рукав нетипичен для футболки; разметка спорна"
],
"3800": [
"детали",
"Мягкая рубашка без видимой застёжки"
],
"1643": [
"нетипичный",
"Плотная рубашка с карманами, похожая на куртку"
],
"3262": [
"нетипичный",
"Светлая рубашка-куртка"
],
"2985": [
"детали",
"Гладкий силуэт свитера; застёжка не видна"
],
"5946": [
"обувь",
"Ботильон с вырезами на каблуке: черты сандалии"
],
"3489": [
"нетипичный",
"Длинный полосатый свитер-платье"
],
"2599": [
"разметка",
"Изображение не похоже на одежду — ошибка разметки или обрезки"
],
"244": [
"детали",
"Белый гладкий силуэт без пуговиц"
]
}
GROUP_TOP = {0, 2, 3, 4, 6}
SHOES = {5, 7, 9}


def comment(t, p):
    if t in GROUP_TOP and p in GROUP_TOP:
        return "Похожий силуэт верхней одежды; детали (воротник, рукав, застёжка) не различимы при 28×28"
    if t in SHOES and p in SHOES:
        return "Обувь: похожая форма подошвы и голенища"
    if 8 in (t, p):
        return "Сумка с ручками/ремнём напоминает другой предмет"
    return "Нетипичная форма или спорная разметка"


def main():
    (xa, ya), (xv, yv), (xt, yt) = load_dataset()
    area = (xa[..., 0] > 0.1).mean((1, 2)) * 100
    json.dump({CLASS_NAMES_RU[c]: float(np.median(area[ya == c])) for c in range(10)},
              open(RES / "eda_area.json", "w"), ensure_ascii=False, indent=1)

    summ = pd.read_csv(RES / "val_summary.csv")
    plots.accuracy_vs_depth(summ)
    plots.gap_and_time(summ)
    plots.learning_curves(RUNS_DIR, list(summ.model))
    plots.gradients(json.load(open(RES / "gradients.json")))
    sel = json.load(open(RES / "selection.json"))
    best = sel["best_by_val"]
    cm = np.loadtxt(RES / f"confusion_{best}.csv", delimiter=",", dtype=int)
    plots.confusion(cm, f"Матрица ошибок {best} (seed 0) на тесте", "confusion_best")
    cm3 = np.loadtxt(RES / "confusion_mlp3.csv", delimiter=",", dtype=int)
    plots.confusion(cm3, "Матрица ошибок mlp3 (seed 0) на тесте", "confusion_mlp3")
    tabs = {m: pd.read_csv(RES / f"per_class_{m}.csv", index_col=0) for m in ["mlp3", "mlp8_bn_do", best]}
    plots.per_class_f1(tabs)
    pr = np.load(RES / "test_predictions.npz")
    proba = np.load(RES / f"proba_{best}_s0.npy")
    yp = pr[f"{best}_s0"]
    _, pick = plots.error_gallery(xt, yt, yp, proba, n=24)
    ex = [{"idx": int(i), "true": int(yt[i]), "pred": int(yp[i]), "conf": float(proba[i, yp[i]]),
           "p_true": float(proba[i, yt[i]]), "type": MANUAL.get(str(int(i)), ["авто", ""])[0],
           "comment": MANUAL.get(str(int(i)), [None, comment(int(yt[i]), int(yp[i]))])[1]} for i in pick]
    json.dump(ex, open(RES / "error_examples.json", "w"), ensure_ascii=False, indent=1)
    plots.robustness(json.load(open(RES / "robustness.json")))
    import tensorflow as tf
    from src.analysis import saliency
    items = []
    m_best = tf.keras.models.load_model(ROOT / "models" / f"{best}-s0.keras")
    m_mlp = tf.keras.models.load_model(ROOT / "models" / "mlp3-s0.keras")
    for i in [0, 1, 2, 3, 6] + [e["idx"] for e in ex[:3]]:
        k = int(yp[i])
        items.append((xt[i, ..., 0], saliency(m_best, xt[i], k), f"{best}: {CLASS_NAMES_RU[k]}"))
    plots.saliency_grid(items, "saliency_best")
    items = []
    yp3 = pr["mlp3_s0"]
    for i in [0, 1, 2, 3, 6] + [e["idx"] for e in ex[:3]]:
        k = int(yp3[i])
        items.append((xt[i, ..., 0], saliency(m_mlp, xt[i], k), f"mlp3: {CLASS_NAMES_RU[k]}"))
    plots.saliency_grid(items, "saliency_mlp3")
    print("figures ok")


if __name__ == "__main__":
    main()
