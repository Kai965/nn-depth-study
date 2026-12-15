"""Экспорт обученных моделей (сид 0) и демонстрационных данных для веб-версии прототипа (web/).

Слои BatchNorm сворачиваются в веса предыдущего Conv2D/Dense, Dropout на инференсе не нужен,
поэтому браузер выполняет ровно те же вычисления, что и Keras в режиме predict.
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import CLASS_NAMES_RU, ROOT  # noqa: E402
from src.inference import load_model  # noqa: E402
from src.models import DESCRIPTIONS  # noqa: E402

OUT = ROOT / "web"
N_CHECK = 1000


def export(name):
    import tensorflow as tf
    m = load_model(name)
    ops, chunks, off = [], [], 0

    def put(a):
        nonlocal off
        a = np.ascontiguousarray(a, dtype="<f4").ravel()
        chunks.append(a)
        o = off
        off += a.size
        return o

    pending = None  # (op, W, b) ждёт возможного BatchNorm

    def flush():
        nonlocal pending
        if pending:
            op, W, b = pending
            op["w"], op["b"] = put(W), put(b)
            ops.append(op)
            pending = None

    for layer in m.layers:
        cls = type(layer).__name__
        cfg = layer.get_config()
        if cls in ("Conv2D", "Dense"):
            flush()
            W = layer.kernel.numpy()
            b = layer.bias.numpy() if layer.use_bias else np.zeros(W.shape[-1], "float32")
            act = cfg["activation"] if cfg["activation"] != "linear" else None
            if cls == "Conv2D":
                op = {"t": "conv", "k": W.shape[0], "cin": W.shape[2], "cout": W.shape[3], "pad": cfg["padding"], "act": act}
            else:
                op = {"t": "dense", "in": W.shape[0], "out": W.shape[1], "act": act}
            pending = (op, W, b)
        elif cls == "BatchNormalization":
            g, be, mu, var = [v.numpy() for v in (layer.gamma, layer.beta, layer.moving_mean, layer.moving_variance)]
            s = g / np.sqrt(var + layer.epsilon)
            op, W, b = pending
            pending = (op, W * s, (b - mu) * s + be)
        elif cls in ("ReLU", "Activation"):
            pending[0]["act"] = "relu" if cls == "ReLU" else cfg["activation"]
        elif cls == "MaxPooling2D":
            flush()
            ops.append({"t": "pool"})
        elif cls in ("Flatten", "Dropout", "InputLayer"):
            continue
        else:
            raise ValueError(cls)
    flush()
    raw = np.concatenate(chunks).tobytes()
    (OUT / "models" / f"{name}.b64.txt").write_text(base64.b64encode(raw).decode())
    return {"name": name, "description": DESCRIPTIONS[name], "params": int(m.count_params()), "ops": ops, "floats": off}


def main():
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    manifest = {"classes": CLASS_NAMES_RU, "models": [export(n) for n in DESCRIPTIONS]}
    d = np.load(ROOT / "data" / "interim" / "fashion_mnist.npz")
    (OUT / "check_images.b64.txt").write_text(base64.b64encode(d["x_test"][:N_CHECK].astype("uint8").tobytes()).decode())
    res = ROOT / "experiments" / "results"
    manifest["check"] = {"n": N_CHECK, "labels": d["y_test"][:N_CHECK].tolist(),
                         "keras": {n: np.load(res / f"proba_{n}_s0.npy")[:N_CHECK].argmax(1).tolist() for n in DESCRIPTIONS},
                         "keras_full_acc": {n: float((np.load(res / f"proba_{n}_s0.npy").argmax(1) == d["y_test"]).mean()) for n in DESCRIPTIONS}}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False))
    print("ok", sum(m["floats"] for m in manifest["models"]) * 4 / 1e6, "MB")


if __name__ == "__main__":
    main()
