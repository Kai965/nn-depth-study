# Влияние архитектуры нейронной сети на качество классификации изображений

Итоговая кейсовая работа по дисциплине «Искусственный интеллект», кейс 19 (TensorFlow/Keras).
Автор: Бекбаев Алдияр, группа ИС-23-2р. Руководитель: Муратова К. Т.

**Исследовательский вопрос.** Как глубина и тип архитектуры (полносвязная/свёрточная, функция активации,
нормализация и регуляризация) влияют на точность, переобучение, скорость и устойчивость классификатора
изображений Fashion-MNIST?

**Основная гипотеза.** При одинаковых данных и бюджете обучения увеличение числа полносвязных слоёв не повышает
точность, а свёрточная сеть, использующая пространственную структуру изображения, превосходит все полносвязные.
**Дополнительная гипотеза:** при сигмоиде глубокая сеть обучается хуже из-за затухания градиента.
Итог: обе гипотезы подтверждены; BatchNorm + Dropout не дают прироста ReLU-сети, у которой нет затухания градиента.

**Запуск: `python main.py` открывает сайт проекта; подробнее — [ЗАПУСК.md](ЗАПУСК.md).** Демонстрация без установки: откройте `web/index.html` (или один файл `web/dist/NN_demo.html`) двойным щелчком (работает в браузере без интернета).

## Структура
```
configs/experiments.yaml   параметры данных, обучения, сидов и список моделей
data/raw|interim|processed исходные .gz → распакованные массивы → индексы разбиения
data/checksums.json        источник, лицензия, дата, SHA-256 исходных файлов
data/samples/              PNG для проверки CLI
scripts/get_data.py        загрузка и проверка данных
scripts/make_notebooks.py  генерация исследовательских блокнотов
src/                       data, models, train, evaluate, analysis, inference, cli, plots
app/streamlit_app.py       прототип на Streamlit
web/index.html             веб-версия прототипа (браузер, без сервера): js/nn.js — нейросеть, js/preprocess.js —
                           подготовка фото, js/app.js — интерфейс, js/approbation.js — апробация, data/ — веса
web/dist/NN_demo.html      та же веб-версия одним файлом
data/fashion.sqlite        база SQLite: classes, models, runs, images, predictions, представление errors
src/database.py            сборка базы из артефактов эксперимента: python -m src.database
scripts/check_excel.py     сверка выгрузки Excel из веб-версии с базой
scripts/export_web.py      перенос весов моделей в веб-версию (BatchNorm сворачивается в веса)
notebooks/                 01_eda.ipynb, 02_experiments.ipynb (выполнены)
experiments/log.csv        журнал всех запусков; runs/*.json — история обучения; results/ — сводки
reports/figures/           графики для отчёта
docs/                      model card, data sheet, реестр рисков, декларация ИИ, сценарий демо, литература
tests/                     модульные и интеграционные тесты
```

## Установка
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Проверено: Python 3.13, TensorFlow 2.21 (CPU, 2 ядра).

## Воспроизведение одной цепочкой команд
```bash
python scripts/get_data.py      # данные + проверка MD5/SHA-256
python -m src.train --all       # 36 запусков (~1,5 ч на CPU, 2 ядра), журнал в experiments/log.csv
python -m src.evaluate          # сводка по валидации, тесты значимости, однократная оценка на тесте
python -m src.analysis          # градиенты по слоям, устойчивость к искажениям
python scripts/make_notebooks.py && jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```
Отдельный запуск: `python -m src.train --model cnn6_bn --seed 0`.

## Прототип
```bash
streamlit run app/streamlit_app.py
python -m src.cli data/samples/boot.png --model cnn6_bn --threshold 0.6
```
Коды выхода CLI: 0 — прогноз принят, 1 — низкая уверенность, 2 — ошибка, 3 — отказ (пустое изображение).

Веб-версия: `web/index.html` или `web/dist/NN_demo.html` открывается двойным щелчком. Разделы: проверка изображения (примеры из теста,
своё фото, порог отказа, ответы всех 8 моделей), «Как устроена работа» и «Тестовая апробация» (сценарии и сверка
прогнозов с Keras на 1000 тестовых изображениях). Кнопка «Скачать Excel» сохраняет отчёт апробации (листы «Сводка», «Прогнозы», «Ошибки», «Сценарии», «Журнал»);
панель «База данных» показывает структуру SQLite и результаты запросов. Сверка выгрузки с базой:
`python scripts/check_excel.py NN_approbation_report.xlsx`. Пересборка после переобучения:
```bash
python -m src.database && python scripts/export_web.py && python scripts/build_web_single.py
```

## Тесты
```bash
pytest                   # все тесты
pytest tests/test_unit.py
```

## Основные результаты
Итоговые таблицы: `experiments/results/val_summary.csv` (валидация, среднее ± 95 % ДИ),
`welch_tests.csv` (значимость), `test_summary.csv` (тест, вычислен один раз), `selection.json`.
Подробности — в пояснительной записке и `docs/model_card.md`.

## Веса моделей
В репозитории хранятся веса сида 0 всех восьми моделей (`models/*-s0.keras`), поэтому прототип, CLI и тесты работают сразу после клонирования. Остальные веса не хранятся; сводка по валидации и статистика пересчитываются из `experiments/runs/*.json` без них. Для полного повторения всех 36 запусков перенесите `experiments/runs` и `experiments/log.csv` в другую папку и выполните `python -m src.train --all` (около 1,5 ч на CPU).

## Репозиторий
https://github.com/Kai965/nn-depth-study — итоговая версия помечена тегом `v1.0`.

## Лицензия
Код — MIT (см. `LICENSE`). Данные Fashion-MNIST — MIT, © Zalando SE.
