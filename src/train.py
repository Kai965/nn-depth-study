"""Обучение одной конфигурации с фиксированным seed и запись в журнал экспериментов.

Запуск одной модели:   python -m src.train --model mlp3 --seed 0
Все модели и seed:     python -m src.train --all
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
import yaml

from src.data import ROOT, load_dataset
from src.models import DESCRIPTIONS, FAMILY, build_model, depth_of

CONFIG = ROOT / "configs" / "experiments.yaml"
EXP_DIR = ROOT / "experiments"
RUNS_DIR = EXP_DIR / "runs"
MODELS_DIR = ROOT / "models"
LOG = EXP_DIR / "log.csv"
LOG_FIELDS = ["experiment_id", "datetime", "commit", "data_sha256", "model", "description",
              "depth", "params", "seed", "epochs_run", "best_epoch", "train_acc", "val_acc",
              "val_loss", "gap_acc", "time_s", "sec_per_epoch", "hardware", "conclusion"]


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "nogit"


def data_sha() -> str:
    p = ROOT / "data" / "checksums.json"
    if not p.exists():
        return "unknown"
    sha = json.loads(p.read_text())["sha256"]
    return sha["train-images-idx3-ubyte.gz"][:12]


def set_seed(seed: int) -> None:
    """Фиксирует seed Python, NumPy и TensorFlow; включает детерминированные операции."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def run_experiment(model_name: str, seed: int, cfg: dict | None = None, data=None,
                   save_model: bool = True, log: bool = True, max_epochs: int | None = None,
                   verbose: int = 0, runs_dir: Path | None = None) -> dict:
    """Обучает модель и возвращает словарь с метриками; историю пишет в experiments/runs."""
    cfg = cfg or load_config()
    set_seed(seed)
    (x_tr, y_tr), (x_va, y_va), _ = data or load_dataset(cfg["data"]["val_size"], cfg["data"]["split_seed"])
    t = cfg["train"]
    epochs = max_epochs or (t["max_epochs_cnn"] if FAMILY[model_name] == "cnn" else t["max_epochs_mlp"])
    model = build_model(model_name, t["learning_rate"])
    early = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=t["patience"],
                                             restore_best_weights=True)
    t0 = time.time()
    hist = model.fit(x_tr, y_tr, validation_data=(x_va, y_va), epochs=epochs,
                     batch_size=t["batch_size"], callbacks=[early], verbose=verbose)
    elapsed = time.time() - t0
    h = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    best = int(np.argmin(h["val_loss"]))
    train_loss, train_acc = model.evaluate(x_tr, y_tr, verbose=0, batch_size=1024)
    val_loss, val_acc = model.evaluate(x_va, y_va, verbose=0, batch_size=1024)
    exp_id = f"{model_name}-s{seed}"
    res = {
        "experiment_id": exp_id, "datetime": datetime.now().isoformat(timespec="seconds"),
        "commit": git_commit(), "data_sha256": data_sha(), "model": model_name,
        "description": DESCRIPTIONS[model_name], "depth": depth_of(model_name),
        "params": int(model.count_params()), "seed": seed, "epochs_run": len(h["loss"]),
        "best_epoch": best + 1, "train_acc": round(float(train_acc), 5),
        "val_acc": round(float(val_acc), 5), "val_loss": round(float(val_loss), 5),
        "gap_acc": round(float(train_acc - val_acc), 5), "time_s": round(elapsed, 1),
        "sec_per_epoch": round(elapsed / len(h["loss"]), 2),
        "hardware": f"CPU x{os.cpu_count()}, TF {tf.__version__}", "conclusion": "",
    }
    if save_model:
        MODELS_DIR.mkdir(exist_ok=True)
        model.save(MODELS_DIR / f"{exp_id}.keras")
    runs_dir = runs_dir or RUNS_DIR
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / f"{exp_id}.json").write_text(json.dumps({"result": res, "history": h}, indent=1,
                                                         ensure_ascii=False))
    if log:
        append_log(res)
    res["model_obj"] = model
    return res


def append_log(res: dict, path: Path = LOG) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(res)


def main():
    ap = argparse.ArgumentParser(description="Обучение архитектур на Fashion-MNIST")
    ap.add_argument("--model", choices=list(DESCRIPTIONS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all", action="store_true", help="все модели и все seed из конфигурации")
    a = ap.parse_args()
    cfg = load_config()
    data = load_dataset(cfg["data"]["val_size"], cfg["data"]["split_seed"])
    jobs = ([(m, s) for m in cfg["models"] for s in cfg["seeds"][FAMILY[m]]] if a.all
            else [(a.model, a.seed)])
    for m, s in jobs:
        if (RUNS_DIR / f"{m}-s{s}.json").exists():
            print(f"пропуск {m}-s{s}: уже выполнен")
            continue
        r = run_experiment(m, s, cfg, data)
        print(f"{r['experiment_id']:16s} val_acc={r['val_acc']:.4f} gap={r['gap_acc']:+.4f} "
              f"epochs={r['epochs_run']} time={r['time_s']}s")


if __name__ == "__main__":
    main()
