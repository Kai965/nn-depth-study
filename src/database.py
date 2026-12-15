"""База данных результатов эксперимента (SQLite): data/fashion.sqlite.

Таблицы:
  classes      - 10 классов одежды (id, name_ru, name_en);
  models       - 8 архитектур (имя, описание, глубина, параметры, средняя точность val/test);
  runs         - журнал всех 36 запусков обучения (из experiments/log.csv);
  images       - 10 000 тестовых изображений: номер и истинный класс (внешний ключ -> classes);
  predictions  - прогнозы моделей сида 0 на тесте: класс, уверенность, верно ли
                 (внешние ключи -> images, models, classes);
  errors       - представление: все ошибочные прогнозы с названиями классов.
База собирается из артефактов эксперимента командой python -m src.database и используется
для сборки веб-версии (scripts/export_web.py).
"""
from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import numpy as np

from src.data import CLASS_NAMES, CLASS_NAMES_RU, ROOT
from src.models import DESCRIPTIONS

DB_PATH = ROOT / "data" / "fashion.sqlite"
RESULTS = ROOT / "experiments" / "results"

SCHEMA = """
CREATE TABLE classes (id INTEGER PRIMARY KEY, name_ru TEXT NOT NULL, name_en TEXT NOT NULL);
CREATE TABLE models (name TEXT PRIMARY KEY, description TEXT, depth INTEGER, params INTEGER,
                     runs INTEGER, val_acc REAL, test_acc REAL);
CREATE TABLE runs (experiment_id TEXT PRIMARY KEY, model TEXT NOT NULL REFERENCES models(name),
                   seed INTEGER, epochs INTEGER, best_epoch INTEGER, train_acc REAL, val_acc REAL,
                   val_loss REAL, gap_acc REAL, time_s REAL, commit_hash TEXT, data_sha256 TEXT);
CREATE TABLE images (id INTEGER PRIMARY KEY, split TEXT NOT NULL, label INTEGER NOT NULL REFERENCES classes(id));
CREATE TABLE predictions (image_id INTEGER NOT NULL REFERENCES images(id),
                          model TEXT NOT NULL REFERENCES models(name),
                          pred INTEGER NOT NULL REFERENCES classes(id),
                          confidence REAL NOT NULL, correct INTEGER NOT NULL,
                          PRIMARY KEY (image_id, model));
CREATE VIEW errors AS
  SELECT p.image_id, p.model, t.name_ru AS true_class, f.name_ru AS pred_class, p.confidence
  FROM predictions p JOIN images i ON i.id = p.image_id
  JOIN classes t ON t.id = i.label JOIN classes f ON f.id = p.pred
  WHERE p.correct = 0;
"""


def _rows(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build(db_path: Path = DB_PATH) -> Path:
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    con.executemany("INSERT INTO classes VALUES (?,?,?)",
                    [(i, CLASS_NAMES_RU[i], CLASS_NAMES[i]) for i in range(10)])
    val = {r["model"]: r for r in _rows(RESULTS / "val_summary.csv")}
    test = {r["model"]: r for r in _rows(RESULTS / "test_summary.csv")}
    con.executemany("INSERT INTO models VALUES (?,?,?,?,?,?,?)",
                    [(m, DESCRIPTIONS[m], int(val[m]["depth"]), int(val[m]["params"]), int(val[m]["runs"]),
                      float(val[m]["val_acc_mean"]), float(test[m]["test_acc_mean"])) for m in DESCRIPTIONS])
    con.executemany("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    [(r["experiment_id"], r["model"], int(r["seed"]), int(r["epochs_run"]), int(r["best_epoch"]),
                      float(r["train_acc"]), float(r["val_acc"]), float(r["val_loss"]), float(r["gap_acc"]),
                      float(r["time_s"]), r["commit"], r["data_sha256"])
                     for r in _rows(ROOT / "experiments" / "log.csv")])
    y = np.load(ROOT / "data" / "interim" / "fashion_mnist.npz")["y_test"]
    con.executemany("INSERT INTO images VALUES (?,?,?)", [(i, "test", int(v)) for i, v in enumerate(y)])
    for m in DESCRIPTIONS:
        p = np.load(RESULTS / f"proba_{m}_s0.npy")
        k = p.argmax(1)
        con.executemany("INSERT INTO predictions VALUES (?,?,?,?,?)",
                        [(i, m, int(k[i]), float(p[i, k[i]]), int(k[i] == y[i])) for i in range(len(y))])
    con.commit()
    con.close()
    return db_path


def connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


if __name__ == "__main__":
    path = build()
    con = connect(path)
    for t in ("classes", "models", "runs", "images", "predictions", "errors"):
        print(t, con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
    print("ошибки cnn6_bn:", con.execute("SELECT COUNT(*) FROM errors WHERE model='cnn6_bn'").fetchone()[0])
    print("нарушения внешних ключей:", con.execute("PRAGMA foreign_key_check").fetchall())
