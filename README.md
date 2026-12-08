# Влияние архитектуры нейронной сети на качество классификации изображений

Итоговая кейсовая работа по дисциплине «Искусственный интеллект», кейс 19 (TensorFlow/Keras).
Автор: Бекбаев Алдияр, группа ИС-23-2р. Руководитель: Муратова К. Т.

**Исследовательский вопрос.** Как глубина и тип архитектуры (полносвязная/свёрточная, функция активации,
нормализация и регуляризация) влияют на точность, переобучение, скорость и устойчивость классификатора
изображений Fashion-MNIST?

**Гипотеза.** Простое увеличение числа полносвязных слоёв не повышает точность и при насыщающей активации
(сигмоида) ухудшает обучение из-за затухания градиента; BatchNorm + Dropout устраняют деградацию глубокой MLP,
а свёрточная сеть превосходит все MLP при меньшем числе параметров.

## Структура
```
configs/experiments.yaml   параметры данных, обучения, сидов и список моделей
data/raw|interim|processed исходные .gz → распакованные массивы → индексы разбиения
data/checksums.json        источник, лицензия, дата, SHA-256 исходных файлов
data/samples/              PNG для проверки CLI
scripts/get_data.py        загрузка и проверка данных
scripts/make_notebooks.py  генерация исследовательских блокнотов
src/                       data, models, train, evaluate, analysis, inference, cli, plots
app/streamlit_app.py       веб-прототип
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

## Тесты
```bash
pytest                   # все тесты
pytest tests/test_unit.py
```

## Основные результаты
Итоговые таблицы: `experiments/results/val_summary.csv` (валидация, среднее ± 95 % ДИ),
`welch_tests.csv` (значимость), `test_summary.csv` (тест, вычислен один раз), `selection.json`.
Подробности — в пояснительной записке и `docs/model_card.md`.

## Публикация на GitHub
```bash
git config user.name "Ваше имя"; git config user.email "you@example.com"
git commit --amend --reset-author --no-edit   # при желании сменить автора последнего коммита
git remote add origin https://github.com/<login>/nn-depth-study.git
git push -u origin main
```
Веса моделей (`models/*.keras`) не хранятся в Git и восстанавливаются командой обучения. В сдаваемый архив положены веса сида 0 всех восьми моделей, поэтому прототип, CLI и тесты работают сразу. Сводка по валидации и статистика (`val_summary.csv`, `welch_tests.csv`) пересчитываются из `experiments/runs/*.json` без весов; для полного повторения всех 36 запусков и таблицы теста по всем сидам перенесите `experiments/runs` и `experiments/log.csv` в другую папку и выполните `python -m src.train --all` (около 1,5 ч на CPU).

## Лицензия
Код — MIT (см. `LICENSE`). Данные Fashion-MNIST — MIT, © Zalando SE.
