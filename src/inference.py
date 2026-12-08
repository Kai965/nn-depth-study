"""Инференс для прототипа: подготовка произвольного изображения и прогноз с отказом.

Правила обработки новых данных:
  * любое изображение переводится в оттенки серого и масштабируется до 28x28;
  * если фон светлый (как у обычной фотографии), изображение инвертируется —
    в Fashion-MNIST предмет светлый на чёрном фоне;
  * пустое или почти однотонное изображение отклоняется (нет объекта);
  * при максимальной вероятности ниже порога модель не даёт уверенного ответа.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.data import CLASS_NAMES, CLASS_NAMES_RU, ROOT

log = logging.getLogger("inference")
DEFAULT_THRESHOLD = 0.6
MIN_STD = 0.02  # минимальный разброс яркости: ниже — изображение считается пустым


class RejectedInput(ValueError):
    """Вход не может быть обработан (пустое изображение, неверный формат)."""


@dataclass
class Prediction:
    label: int
    name: str
    name_ru: str
    confidence: float
    probabilities: np.ndarray
    accepted: bool
    message: str


def preprocess(img: Image.Image | np.ndarray) -> np.ndarray:
    """Возвращает массив float32 формы (28, 28, 1) в диапазоне 0–1."""
    if isinstance(img, np.ndarray):
        if img.ndim not in (2, 3):
            raise RejectedInput("Ожидается двумерное изображение или изображение с каналами")
        arr = img.astype("float32")
        if arr.max() > 1.0:
            arr = arr / 255.0
        if arr.ndim == 3:
            arr = arr.mean(axis=-1) if arr.shape[-1] in (3, 4) else arr[..., 0]
        img = Image.fromarray((np.clip(arr, 0, 1) * 255).astype("uint8"))
    if not isinstance(img, Image.Image):
        raise RejectedInput("Неподдерживаемый тип входа")
    g = ImageOps.exif_transpose(img).convert("L")
    if g.size != (28, 28):
        g = ImageOps.pad(g, (max(g.size),) * 2, color=_border_color(g)).resize((28, 28), Image.LANCZOS)
    x = np.asarray(g, dtype="float32") / 255.0
    if _border_mean(x) > 0.5:  # светлый фон → инверсия
        x = 1.0 - x
    if x.std() < MIN_STD:
        raise RejectedInput("Изображение пустое или однотонное: объект не найден")
    return x[..., None]


def _border_mean(x: np.ndarray) -> float:
    return float(np.concatenate([x[0], x[-1], x[:, 0], x[:, -1]]).mean())


def _border_color(g: Image.Image) -> int:
    return int(round(_border_mean(np.asarray(g, dtype="float32") / 255.0) * 255))


def load_model(name: str = "cnn6_bn", seed: int = 0, models_dir: Path = ROOT / "models"):
    import tensorflow as tf
    path = models_dir / f"{name}-s{seed}.keras"
    if not path.exists():
        raise FileNotFoundError(f"Модель {path.name} не найдена. Обучите: python -m src.train --model {name} --seed {seed}")
    return tf.keras.models.load_model(path)


def predict(model, x: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> Prediction:
    if x.shape != (28, 28, 1):
        raise RejectedInput(f"Неверная форма входа {x.shape}, ожидается (28, 28, 1)")
    p = np.asarray(model.predict(x[None], verbose=0)[0], dtype="float64")
    k = int(p.argmax())
    ok = bool(p[k] >= threshold)
    msg = (f"{CLASS_NAMES_RU[k]} ({p[k]:.0%})" if ok else
           f"Модель не уверена: лучший вариант «{CLASS_NAMES_RU[k]}» с вероятностью {p[k]:.0%} "
           f"ниже порога {threshold:.0%}. Нужна проверка человеком.")
    log.info("prediction label=%s conf=%.3f accepted=%s", k, p[k], ok)  # без данных пользователя
    return Prediction(k, CLASS_NAMES[k], CLASS_NAMES_RU[k], float(p[k]), p, ok, msg)
