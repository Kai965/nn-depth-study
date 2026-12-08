"""Командная строка прототипа.

Пример: python -m src.cli path/to/image.png --model cnn6_bn --threshold 0.6
"""
import argparse
import sys

from PIL import Image, UnidentifiedImageError

from src.inference import DEFAULT_THRESHOLD, RejectedInput, load_model, predict, preprocess


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Классификация изображения одежды (Fashion-MNIST)")
    ap.add_argument("image")
    ap.add_argument("--model", default="cnn6_bn")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    a = ap.parse_args(argv)
    try:
        x = preprocess(Image.open(a.image))
        res = predict(load_model(a.model), x, a.threshold)
    except (FileNotFoundError, UnidentifiedImageError) as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 2
    except RejectedInput as e:
        print(f"Отказ: {e}")
        return 3
    print(res.message)
    top = res.probabilities.argsort()[::-1][:3]
    from src.data import CLASS_NAMES_RU
    for k in top:
        print(f"  {CLASS_NAMES_RU[k]:14s} {res.probabilities[k]:.3f}")
    return 0 if res.accepted else 1


if __name__ == "__main__":
    sys.exit(main())
