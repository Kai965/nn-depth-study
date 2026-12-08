"""Воспроизводимое получение исходных данных Fashion-MNIST.

Источник: официальный репозиторий https://github.com/zalandoresearch/fashion-mnist (лицензия MIT).
Скрипт скачивает 4 файла в data/raw, проверяет MD5 по значениям авторов и записывает SHA-256
в data/checksums.json. Если файлы уже лежат в кэше Keras (~/.keras/datasets/fashion-mnist),
они копируются оттуда без загрузки.
"""
import json
import shutil
import sys
import urllib.request
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import FILES, RAW, ROOT, build_interim, verify_raw  # noqa: E402

BASE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
KERAS_CACHE = Path.home() / ".keras" / "datasets" / "fashion-mnist"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name in FILES.values():
        dst = RAW / name
        if dst.exists():
            continue
        if (KERAS_CACHE / name).exists():
            shutil.copy(KERAS_CACHE / name, dst)
            print(f"скопирован из кэша Keras: {name}")
        else:
            print(f"загрузка {name} ...")
            urllib.request.urlretrieve(BASE + name, dst)
    sha = verify_raw()
    meta = {"source": "https://github.com/zalandoresearch/fashion-mnist",
            "license": "MIT", "retrieved": date.today().isoformat(), "sha256": sha}
    (ROOT / "data" / "checksums.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    out = build_interim()
    print("MD5 совпадают с официальными; SHA-256 записаны в data/checksums.json")
    print("interim:", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
