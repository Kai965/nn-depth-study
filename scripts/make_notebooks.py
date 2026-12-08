"""Генерирует исследовательские блокноты notebooks/01_eda.ipynb и 02_experiments.ipynb."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SETUP = """import sys, os
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from IPython.display import Image, display"""


def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c) for c in cells]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return n


eda = nb([
    "md:# 01. Исследовательский анализ данных Fashion-MNIST\nПроверка типов, пропусков, дубликатов, баланса классов и утечки между выборками.",
    SETUP,
    "md:## 1. Версия данных и контрольные суммы",
    "import json\nfrom src.data import verify_raw\nsha = verify_raw()\nfor k, v in sha.items(): print(f'{k:28s} {v}')\nprint(json.load(open('data/checksums.json'))['retrieved'])",
    "md:## 2. Типы, диапазоны, пропуски",
    "import numpy as np\nfrom src.data import load_raw, CLASS_NAMES_RU\n(x_tr, y_tr), (x_te, y_te) = load_raw()\nfor n, a in [('x_train', x_tr), ('y_train', y_tr), ('x_test', x_te), ('y_test', y_te)]:\n    print(f'{n:8s} shape={a.shape} dtype={a.dtype} min={a.min()} max={a.max()} NaN={np.isnan(a.astype(float)).sum()}')\nprint('метки train:', sorted(set(y_tr.tolist())))",
    "md:## 3. Дубликаты и пересечение train/test (проверка утечки)",
    "from src.data import duplicate_report\nduplicate_report(x_tr, x_te)",
    "md:## 4. Разбиение train/val и баланс классов",
    "from src.data import load_dataset\nfrom src import plots\n(xa, ya), (xv, yv), (xt, yt) = load_dataset()\nprint(xa.shape, xv.shape, xt.shape)\nprint('val по классам:', np.bincount(yv))\ndisplay(Image(plots.class_balance(ya, yv, yt)))",
    "md:## 5. Примеры классов и средние силуэты",
    "display(Image(plots.examples(xa, ya)))\ndisplay(Image(plots.mean_images(xa, ya)))",
    "md:## 6. Распределение яркости и площадь предмета",
    "display(Image(plots.intensity(xa, ya)))\narea = (xa[..., 0] > 0.1).mean((1, 2)) * 100\nfor c in range(10): print(f'{CLASS_NAMES_RU[c]:13s} площадь {np.median(area[ya == c]):5.1f} %')",
    "md:## Выводы EDA\n* Пропусков и дубликатов нет, пересечения train/test нет, классы сбалансированы — accuracy корректна как основная метрика, но дополняется macro-F1 и метриками по классам.\n* Средние силуэты футболки, пуловера, пальто и рубашки почти совпадают — ожидаем основные ошибки именно в этой группе.\n* Признаки «из будущего» отсутствуют: вход — только пиксели; нормализация не использует статистики выборки.",
])

exp = nb([
    "md:# 02. Эксперименты: влияние архитектуры нейронной сети\nСводка запусков, статистика, анализ градиентов, ошибок и устойчивости. Обучение выполняется командой `python -m src.train --all`.",
    SETUP,
    "md:## 1. Журнал экспериментов",
    "import pandas as pd\nlog = pd.read_csv('experiments/log.csv')\nprint(len(log), 'запусков')\nlog[['experiment_id', 'params', 'epochs_run', 'best_epoch', 'train_acc', 'val_acc', 'gap_acc', 'time_s']].head(12)",
    "md:## 2. Сравнение по валидации (среднее ± 95 % ДИ)",
    "from src import plots\nfrom src.train import RUNS_DIR\nsumm = pd.read_csv('experiments/results/val_summary.csv')\ndisplay(summ.round(4))\ndisplay(Image(plots.accuracy_vs_depth(summ)))\ndisplay(Image(plots.gap_and_time(summ)))",
    "md:## 3. Кривые обучения",
    "display(Image(plots.learning_curves(RUNS_DIR, list(summ.model))))",
    "md:## 4. Статистическая значимость (t-критерий Уэлча с поправкой Холма)",
    "pd.read_csv('experiments/results/welch_tests.csv').round(5)",
    "md:## 5. Нормы градиентов по слоям",
    "import json\ng = json.load(open('experiments/results/gradients.json'))\nfor k, v in g.items(): print(k, 'первый/последний слой:', round(v['ratio_first_last_init'], 4))\ndisplay(Image(plots.gradients(g)))",
    "md:## 6. Однократная оценка на тесте",
    "test = pd.read_csv('experiments/results/test_summary.csv')\ndisplay(test.round(4))\nsel = json.load(open('experiments/results/selection.json')); sel",
    "md:## 7. Матрица ошибок и метрики по классам",
    "import numpy as np\nbest = sel['best_by_val']\ncm = np.loadtxt(f'experiments/results/confusion_{best}.csv', delimiter=',', dtype=int)\ndisplay(Image(plots.confusion(cm, f'Матрица ошибок {best} на тесте', 'confusion_best')))\ntabs = {m: pd.read_csv(f'experiments/results/per_class_{m}.csv', index_col=0) for m in ['mlp3', 'mlp8_bn_do', best]}\ndisplay(Image(plots.per_class_f1(tabs)))\ntabs[best].round(3)",
    "md:## 8. Разбор ошибок",
    "from src.data import load_dataset, CLASS_NAMES_RU\n_, _, (xt, yt) = load_dataset()\npr = np.load('experiments/results/test_predictions.npz')\nproba = np.load(f'experiments/results/proba_{best}_s0.npy')\np, pick = plots.error_gallery(xt, yt, pr[f'{best}_s0'], proba)\ndisplay(Image(p))\nfrom collections import Counter\nwrong = yt != pr[f'{best}_s0']\npairs = Counter(zip(yt[wrong], pr[f'{best}_s0'][wrong]))\nfor (a, b), n in pairs.most_common(8): print(f'{CLASS_NAMES_RU[a]:13s} → {CLASS_NAMES_RU[b]:13s} {n}')",
    "md:## 9. Устойчивость к искажениям",
    "r = json.load(open('experiments/results/robustness.json'))\ndisplay(Image(plots.robustness(r)))",
    "md:## 10. Интерпретация: карты значимости",
    "import tensorflow as tf\nfrom src.analysis import saliency\nm = tf.keras.models.load_model(f'models/{best}-s0.keras')\nitems = []\nfor i in list(pick[:4]) + [0, 1, 2, 3]:\n    k = int(pr[f'{best}_s0'][i]); items.append((xt[i, ..., 0], saliency(m, xt[i], k), f'№{i}: {CLASS_NAMES_RU[k]}'))\ndisplay(Image(plots.saliency_grid(items)))",
])

(ROOT / "notebooks").mkdir(exist_ok=True)
nbf.write(eda, ROOT / "notebooks" / "01_eda.ipynb")
nbf.write(exp, ROOT / "notebooks" / "02_experiments.ipynb")
print("ok")
