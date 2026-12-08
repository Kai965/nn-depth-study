"""Анализ причин: нормы градиентов по слоям, устойчивость к искажениям, карты значимости.

Запуск: python -m src.analysis
"""
from __future__ import annotations

import json

import numpy as np
import tensorflow as tf

from src.data import ROOT, load_dataset
from src.models import build_model
from src.train import MODELS_DIR, load_config, set_seed

RESULTS = ROOT / "experiments" / "results"


def layer_grad_norms(model: tf.keras.Model, x, y) -> list[float]:
    """L2-норма градиента функции потерь по ядру каждого Dense/Conv слоя (от входа к выходу)."""
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
    with tf.GradientTape() as tape:
        loss = loss_fn(y, model(x, training=False))
    kernels = [l.kernel for l in model.layers if hasattr(l, "kernel")]
    grads = tape.gradient(loss, kernels)
    return [float(tf.norm(g).numpy()) for g in grads]


def gradient_study(n: int = 2048, seed: int = 0) -> dict:
    """Нормы градиентов по слоям на случайной инициализации и после 1 эпохи обучения."""
    cfg = load_config()
    (x_tr, y_tr), _, _ = load_dataset(cfg["data"]["val_size"], cfg["data"]["split_seed"])
    xb, yb = x_tr[:n], y_tr[:n]
    out = {}
    for name in ["mlp8", "mlp8_sigmoid", "mlp8_bn_do"]:
        set_seed(seed)
        m = build_model(name)
        init = layer_grad_norms(m, xb, yb)
        m.fit(x_tr, y_tr, epochs=1, batch_size=128, verbose=0)
        after = layer_grad_norms(m, xb, yb)
        out[name] = {"init": init, "after_1_epoch": after,
                     "ratio_first_last_init": init[0] / init[-1]}
    return out


def perturb(x: np.ndarray, kind: str, level: float, rng: np.random.Generator) -> np.ndarray:
    """Искажения для проверки устойчивости: шум, сдвиг, яркость, контраст."""
    if kind == "noise":
        return np.clip(x + rng.normal(0, level, x.shape).astype("float32"), 0, 1)
    if kind == "shift":
        s = int(level)
        return np.roll(np.roll(x, s, axis=1), s, axis=2) if s else x
    if kind == "brightness":
        return np.clip(x * level, 0, 1)
    if kind == "contrast":
        return np.clip(0.5 + (x - 0.5) * level, 0, 1)
    raise ValueError(kind)


GRID = {"noise": [0.0, 0.1, 0.2, 0.3], "shift": [0, 1, 2, 3],
        "brightness": [1.0, 0.7, 0.5, 0.3], "contrast": [1.0, 0.7, 0.5, 0.3]}


def robustness(models: list[str], seed: int = 0) -> dict:
    """Точность моделей (seed 0) на тесте при искажениях; тест не используется для выбора."""
    cfg = load_config()
    _, _, (x_te, y_te) = load_dataset(cfg["data"]["val_size"], cfg["data"]["split_seed"])
    rng = np.random.default_rng(seed)
    res = {}
    for name in models:
        model = tf.keras.models.load_model(MODELS_DIR / f"{name}-s0.keras")
        res[name] = {}
        for kind, levels in GRID.items():
            res[name][kind] = []
            for lv in levels:
                xp = perturb(x_te, kind, lv, rng)
                acc = float((model.predict(xp, verbose=0, batch_size=1024).argmax(1) == y_te).mean())
                res[name][kind].append(acc)
    return res


def saliency(model: tf.keras.Model, x: np.ndarray, cls: int) -> np.ndarray:
    """Карта значимости: |d score_cls / d x| (Simonyan et al., 2014)."""
    xt = tf.convert_to_tensor(x[None])
    with tf.GradientTape() as tape:
        tape.watch(xt)
        score = model(xt, training=False)[0, cls]
    g = tape.gradient(score, xt).numpy()[0, ..., 0]
    return np.abs(g) / (np.abs(g).max() + 1e-12)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    g = gradient_study()
    json.dump(g, open(RESULTS / "gradients.json", "w"), indent=1)
    r = robustness(["mlp3", "mlp8", "mlp8_bn_do", "cnn2", "cnn6_bn"])
    json.dump({"grid": GRID, "acc": r}, open(RESULTS / "robustness.json", "w"), indent=1)
    for k, v in g.items():
        print(k, "init first/last:", round(v["ratio_first_last_init"], 4))
    for k, v in r.items():
        print(k, {kk: [round(a, 3) for a in vv] for kk, vv in v.items()})


if __name__ == "__main__":
    main()
