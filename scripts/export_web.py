"""Экспорт обученных моделей (сид 0) и демонстрационных данных для веб-версии прототипа (web/data/).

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

OUT = ROOT / "web" / "data"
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
    (OUT / "models" / f"{name}.js").write_text(f'NN_DATA.models["{name}"] = "{base64.b64encode(raw).decode()}";\n')
    return {"name": name, "description": DESCRIPTIONS[name], "params": int(m.count_params()), "ops": ops, "floats": off}


def db_snapshot(con):
    """Снимок базы для панели «База данных»: структура таблиц, связи, число записей и примеры запросов."""
    tables = []
    for (name, kind) in con.execute("SELECT name, type FROM sqlite_master WHERE type IN ('table','view') ORDER BY rowid"):
        cols = [r[1] for r in con.execute(f"PRAGMA table_info({name})")]
        fks = [f"{r[3]} → {r[2]}.{r[4]}" for r in con.execute(f"PRAGMA foreign_key_list({name})")]
        n = con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
        tables.append({"name": name, "kind": kind, "columns": cols, "fk": fks, "rows": n})
    queries = [
        "SELECT COUNT(*) AS ошибок FROM errors WHERE model = 'cnn6_bn'",
        "SELECT model, COUNT(*) AS ошибок FROM errors GROUP BY model ORDER BY ошибок",
        "SELECT true_class, pred_class, COUNT(*) AS n FROM errors WHERE model = 'cnn6_bn' "
        "GROUP BY true_class, pred_class ORDER BY n DESC LIMIT 5",
    ]
    res = []
    for q in queries:
        cur = con.execute(q)
        res.append({"sql": q, "columns": [c[0] for c in cur.description], "rows": cur.fetchall()})
    return {"tables": tables, "queries": res}


def main():
    from src.database import DB_PATH, connect
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    manifest = {"classes": CLASS_NAMES_RU, "models": [export(n) for n in DESCRIPTIONS]}
    d = np.load(ROOT / "data" / "interim" / "fashion_mnist.npz")
    imgs = base64.b64encode(d["x_test"][:N_CHECK].astype("uint8").tobytes()).decode()
    (OUT / "test_images.js").write_text(f'NN_DATA.testImages = "{imgs}";\n')
    con = connect(DB_PATH)   # разметка и прогнозы Keras берутся из базы SQLite (python -m src.database)
    labels = [r[0] for r in con.execute("SELECT label FROM images WHERE id < ? ORDER BY id", (N_CHECK,))]
    keras = {m: [r[0] for r in con.execute("SELECT pred FROM predictions WHERE model = ? AND image_id < ? ORDER BY image_id",
                                           (m, N_CHECK))] for m in DESCRIPTIONS}
    full = {m: con.execute("SELECT AVG(correct) FROM predictions WHERE model = ?", (m,)).fetchone()[0] for m in DESCRIPTIONS}
    info = {r[0]: {"description": r[1], "params": r[2], "val_acc": r[3], "test_acc": r[4]}
            for r in con.execute("SELECT name, description, params, val_acc, test_acc FROM models")}
    runs = [list(r) for r in con.execute("SELECT experiment_id, model, seed, epochs, best_epoch, train_acc, val_acc, "
                                          "val_loss, gap_acc, time_s, commit_hash FROM runs ORDER BY rowid")]
    manifest["check"] = {"n": N_CHECK, "labels": labels, "keras": keras, "keras_full_acc": full}
    manifest["model_info"] = info
    manifest["runs"] = runs
    manifest["db"] = db_snapshot(con)
    (OUT / "manifest.js").write_text("// Классы, архитектуры (список операций), прогнозы Keras и снимок базы SQLite\n"
                                     "window.NN_DATA = { models: {}, samples: {}, testImages: null };\n"
                                     f"NN_DATA.manifest = {json.dumps(manifest, ensure_ascii=False)};\n")
    samples = {p.stem: "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()
               for p in sorted((ROOT / "data" / "samples").glob("*.png"))}
    (OUT / "samples.js").write_text(f"NN_DATA.samples = {json.dumps(samples)};\n")
    print("ok", sum(m["floats"] for m in manifest["models"]) * 4 / 1e6, "MB")


if __name__ == "__main__":
    main()
