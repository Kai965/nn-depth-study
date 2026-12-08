"""Архитектуры, сравниваемые в эксперименте.

Все модели получают один и тот же вход 28x28x1 и заканчиваются слоем Dense(10, softmax),
компилируются одинаково (Adam, lr=1e-3, sparse_categorical_crossentropy), поэтому
различия в результатах объясняются только архитектурой.
"""
from __future__ import annotations

import tensorflow as tf

L = tf.keras.layers
INPUT_SHAPE = (28, 28, 1)
N_CLASSES = 10

DESCRIPTIONS = {
    "softmax": "Baseline: логистическая регрессия (0 скрытых слоёв)",
    "mlp1": "MLP, 1 скрытый слой 256, ReLU",
    "mlp3": "MLP, 3 скрытых слоя 256, ReLU",
    "mlp8": "MLP, 8 скрытых слоёв 256, ReLU",
    "mlp8_sigmoid": "MLP, 8 скрытых слоёв 256, sigmoid",
    "mlp8_bn_do": "MLP, 8 слоёв 256, BatchNorm + ReLU + Dropout 0,2",
    "cnn2": "CNN, 2 свёрточных блока (32–64)",
    "cnn6_bn": "CNN, 6 свёрточных слоёв (32–64–128) с BatchNorm",
}
FAMILY = {k: ("cnn" if k.startswith("cnn") else "mlp") for k in DESCRIPTIONS}


def _mlp(depth: int, activation: str = "relu", bn_dropout: bool = False, width: int = 256):
    layers = [L.Input(INPUT_SHAPE), L.Flatten()]
    for _ in range(depth):
        if bn_dropout:
            layers += [L.Dense(width, use_bias=False), L.BatchNormalization(),
                       L.Activation(activation), L.Dropout(0.2)]
        else:
            layers.append(L.Dense(width, activation=activation))
    layers.append(L.Dense(N_CLASSES, activation="softmax"))
    return layers


def _cnn2():
    return [L.Input(INPUT_SHAPE),
            L.Conv2D(32, 3, activation="relu"), L.MaxPooling2D(),
            L.Conv2D(64, 3, activation="relu"), L.MaxPooling2D(),
            L.Flatten(), L.Dense(128, activation="relu"),
            L.Dense(N_CLASSES, activation="softmax")]


def _cnn6_bn():
    layers = [L.Input(INPUT_SHAPE)]
    for filters in (32, 64, 128):
        for _ in range(2):
            layers += [L.Conv2D(filters, 3, padding="same", use_bias=False),
                       L.BatchNormalization(), L.ReLU()]
        layers += [L.MaxPooling2D(), L.Dropout(0.25)]
    layers += [L.Flatten(), L.Dense(128, activation="relu"), L.Dropout(0.4),
               L.Dense(N_CLASSES, activation="softmax")]
    return layers


def build_model(name: str, learning_rate: float = 1e-3) -> tf.keras.Model:
    """Создаёт и компилирует модель по имени конфигурации."""
    builders = {
        "softmax": lambda: _mlp(0),
        "mlp1": lambda: _mlp(1),
        "mlp3": lambda: _mlp(3),
        "mlp8": lambda: _mlp(8),
        "mlp8_sigmoid": lambda: _mlp(8, activation="sigmoid"),
        "mlp8_bn_do": lambda: _mlp(8, bn_dropout=True),
        "cnn2": _cnn2,
        "cnn6_bn": _cnn6_bn,
    }
    if name not in builders:
        raise ValueError(f"Неизвестная модель: {name}. Доступны: {sorted(builders)}")
    model = tf.keras.Sequential(builders[name](), name=name)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def depth_of(name: str) -> int:
    """Число обучаемых слоёв с весами (Dense/Conv) — «глубина» модели."""
    m = build_model(name)
    return sum(isinstance(l, (L.Dense, L.Conv2D)) for l in m.layers)
