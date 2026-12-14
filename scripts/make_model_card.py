"""Формирует docs/model_card.md из файлов результатов (числа не вводятся вручную)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
RU = dict(zip(CLASSES, ["Футболка/топ", "Брюки", "Пуловер", "Платье", "Пальто", "Сандалия", "Рубашка", "Кроссовок", "Сумка", "Ботинок"]))


def p(x, n=2):
    return f"{100 * x:.{n}f}".replace(".", ",")


def main():
    summ = pd.read_csv(RES / "val_summary.csv").set_index("model")
    test = pd.read_csv(RES / "test_summary.csv").set_index("model")
    sel = json.load(open(RES / "selection.json"))
    best = sel["best_by_val"]
    pr = np.load(RES / "test_predictions.npz")
    y, yp = pr["y_true"], pr[f"{best}_s0"]
    proba = np.load(RES / f"proba_{best}_s0.npy")
    conf = proba.max(1)
    pc = pd.read_csv(RES / f"per_class_{best}.csv", index_col=0)
    rob = json.load(open(RES / "robustness.json"))["acc"][best]
    s, t = summ.loc[best], test.loc[best]
    nparams = f"{int(s.params):,}".replace(",", " ")
    md = f"""# Model card: {best}

## Сведения о модели
- **Название:** {best} — {s.description}.
- **Версия:** обучена командой `python -m src.train --model {best} --seed 0`; веса `models/{best}-s0.keras`.
- **Архитектура:** 3 блока (2 × Conv 3×3 + BatchNorm + ReLU, MaxPool, Dropout 0,25) с 32/64/128 фильтрами, Dense 128 + Dropout 0,4, softmax на 10 классов; {nparams} параметров.
- **Фреймворк:** TensorFlow/Keras 2.21; обучение Adam (lr 0,001), батч 128, ранняя остановка по val_loss (терпение 3).
- **Автор:** Бекбаев Алдияр, ИС-23-2р; руководитель Муратова К. Т.; лицензия кода MIT.

## Назначение
- **Предусмотренное применение:** учебная классификация изображений одежды 28×28 в оттенках серого (формат Fashion-MNIST) на 10 классов; демонстрация влияния архитектуры нейронной сети.
- **Пользователи:** студенты, преподаватели, разработчики, выбирающие архитектуру.
- **Не предназначена:** для реальных цветных фотографий без дообучения, для решений о людях, для автоматической модерации без участия человека.

## Данные
- Fashion-MNIST (Zalando Research, MIT); train 54 000 / val 6 000 (стратифицированно, seed 2026) / test 10 000.
- Версия зафиксирована SHA-256 в `data/checksums.json`; паспорт данных — `docs/data_sheet.md`.

## Метрики
| Метрика | Значение |
|---|---|
| Точность на валидации (3 сида) | {p(s.val_acc_mean)} ± {p(s.val_acc_ci95)} % |
| Точность на тесте (3 сида) | {p(t.test_acc_mean)} ± {p(t.test_acc_ci95)} % |
| Macro-F1 на тесте (сид 0) | {str(round(f1_score(y, yp, average='macro'), 4)).replace('.', ',')} |
| Худший класс (F1) | Рубашка — {str(round(pc.loc['Shirt', 'f1-score'], 3)).replace('.', ',')} |
| Лучший класс (F1) | {RU[pc.loc[CLASSES, 'f1-score'].idxmax()]} — {str(round(pc.loc[CLASSES, 'f1-score'].max(), 3)).replace('.', ',')} |
| Доля решений при пороге 0,6 | {p((conf >= 0.6).mean(), 1)} % |
| Точность принятых решений | {p((yp[conf >= 0.6] == y[conf >= 0.6]).mean())} % |

## Устойчивость (тест, сид 0)
Шум σ = 0,2: {p(rob['noise'][2], 1)} %; сдвиг на 2 пикселя: {p(rob['shift'][2], 1)} %; яркость ×0,5: {p(rob['brightness'][2], 1)} %; контраст ×0,3: {p(rob['contrast'][3], 1)} %.

## Ограничения и этические соображения
- Путает классы верхней одежды (рубашка, футболка, пуловер, пальто) из-за низкого разрешения.
- Чувствительна к сдвигу и сильному снижению контраста; вход должен быть центрирован так же, как в обучении.
- Вне домена высокая уверенность не гарантирует правильность ответа.
- Персональные данные не используются; загруженные изображения не сохраняются, логи содержат только класс и уверенность.

## Мониторинг
Доля отказов и решений с низкой уверенностью, распределение предсказанных классов, средняя уверенность, ежемесячная ручная проверка 50 случайных изображений. Новая версия принимается, если на неизменном тесте она не хуже текущей по критерию Макнемара.
"""
    (ROOT / "docs" / "model_card.md").write_text(md, encoding="utf-8")
    print("model card ok")


if __name__ == "__main__":
    main()
