"""Загрузка, проверка и разбиение набора Fashion-MNIST.

Данные хранятся в трёх слоях:
  data/raw        исходные файлы *.gz из официального репозитория Zalando Research;
  data/interim    массивы numpy после распаковки (fashion_mnist.npz);
  data/processed  индексы стратифицированного разбиения train/val (split.json).
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"

FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
# Контрольные суммы MD5, опубликованные авторами набора (README репозитория zalandoresearch/fashion-mnist)
OFFICIAL_MD5 = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
CLASS_NAMES_RU = ["Футболка/топ", "Брюки", "Пуловер", "Платье", "Пальто",
                  "Сандалия", "Рубашка", "Кроссовок", "Сумка", "Ботинок"]


def file_hash(path: Path, algo: str = "sha256") -> str:
    """Хеш файла (по умолчанию SHA-256) — фиксирует версию данных."""
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_raw(raw_dir: Path = RAW) -> dict:
    """Проверяет наличие сырых файлов и их MD5 по официальным значениям; возвращает SHA-256."""
    out = {}
    for name in FILES.values():
        p = raw_dir / name
        if not p.exists():
            raise FileNotFoundError(f"Нет файла {p}. Запустите: python scripts/get_data.py")
        md5 = file_hash(p, "md5")
        if md5 != OFFICIAL_MD5[name]:
            raise ValueError(f"MD5 файла {name} не совпадает с официальным: {md5}")
        out[name] = file_hash(p, "sha256")
    return out


def _read_idx(path: Path) -> np.ndarray:
    """Читает файл формата IDX (как в MNIST) без внешних зависимостей."""
    with gzip.open(path, "rb") as f:
        data = f.read()
    magic = int.from_bytes(data[0:4], "big")
    ndim = magic & 0xFF
    dims = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    arr = np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim)
    return arr.reshape(dims)


def load_raw(raw_dir: Path = RAW):
    """Возвращает (x_train, y_train), (x_test, y_test) в исходном виде uint8."""
    x_tr = _read_idx(raw_dir / FILES["train_images"])
    y_tr = _read_idx(raw_dir / FILES["train_labels"])
    x_te = _read_idx(raw_dir / FILES["test_images"])
    y_te = _read_idx(raw_dir / FILES["test_labels"])
    return (x_tr, y_tr), (x_te, y_te)


def build_interim(raw_dir: Path = RAW, interim_dir: Path = INTERIM) -> Path:
    """Распаковывает сырые файлы в один npz (слой interim)."""
    (x_tr, y_tr), (x_te, y_te) = load_raw(raw_dir)
    interim_dir.mkdir(parents=True, exist_ok=True)
    out = interim_dir / "fashion_mnist.npz"
    np.savez_compressed(out, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te)
    return out


def make_split(y: np.ndarray, val_size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Стратифицированное разбиение индексов обучающей части на train/val."""
    idx = np.arange(len(y))
    tr, va = train_test_split(idx, test_size=val_size, stratify=y, random_state=seed)
    return np.sort(tr), np.sort(va)


def normalize(x: np.ndarray) -> np.ndarray:
    """Перевод uint8 0–255 в float32 0–1 и добавление оси канала."""
    if x.dtype != np.uint8:
        raise TypeError("Ожидаются изображения uint8")
    return (x.astype("float32") / 255.0)[..., None]


def load_dataset(val_size: int = 6000, seed: int = 2026, processed_dir: Path = PROCESSED):
    """Готовые массивы для обучения: train, val, test (нормализованные).

    Индексы разбиения сохраняются в data/processed/split.json, чтобы любой запуск
    использовал одно и то же разбиение.
    """
    npz = INTERIM / "fashion_mnist.npz"
    if not npz.exists():
        build_interim()
    d = np.load(npz)
    x_tr, y_tr, x_te, y_te = d["x_train"], d["y_train"], d["x_test"], d["y_test"]
    split_path = processed_dir / "split.json"
    if split_path.exists():
        s = json.loads(split_path.read_text())
        tr, va = np.array(s["train"]), np.array(s["val"])
    else:
        tr, va = make_split(y_tr, val_size, seed)
        processed_dir.mkdir(parents=True, exist_ok=True)
        split_path.write_text(json.dumps({"seed": seed, "val_size": val_size,
                                          "train": tr.tolist(), "val": va.tolist()}))
    return ((normalize(x_tr[tr]), y_tr[tr].astype("int64")),
            (normalize(x_tr[va]), y_tr[va].astype("int64")),
            (normalize(x_te), y_te.astype("int64")))


def duplicate_report(x_train: np.ndarray, x_test: np.ndarray) -> dict:
    """Ищет точные дубликаты изображений внутри train и между train и test (по хешу пикселей)."""
    h_tr = [hashlib.md5(a.tobytes()).hexdigest() for a in x_train]
    h_te = [hashlib.md5(a.tobytes()).hexdigest() for a in x_test]
    s_tr = set(h_tr)
    return {"train_total": len(h_tr), "train_unique": len(s_tr),
            "test_total": len(h_te), "test_unique": len(set(h_te)),
            "train_test_overlap": len(s_tr & set(h_te))}
