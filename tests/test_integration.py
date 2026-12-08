"""Интеграционные тесты: сквозные сценарии от данных до прогноза."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.data import ROOT, load_dataset, verify_raw
from src.inference import load_model, predict, preprocess
from src.train import load_config, run_experiment

HAS_RAW = all((ROOT / "data" / "raw" / n).exists() for n in
              ["train-images-idx3-ubyte.gz", "t10k-images-idx3-ubyte.gz"])


@pytest.mark.skipif(not HAS_RAW, reason="нет исходных данных: python scripts/get_data.py")
def test_data_pipeline_end_to_end():
    sha = verify_raw()
    assert len(sha) == 4
    (xtr, ytr), (xva, yva), (xte, yte) = load_dataset()
    assert xtr.shape == (54000, 28, 28, 1) and xva.shape == (6000, 28, 28, 1)
    assert xte.shape == (10000, 28, 28, 1)
    assert np.all(np.bincount(yva) == 600)
    split = json.loads((ROOT / "data" / "processed" / "split.json").read_text())
    assert not set(split["train"]) & set(split["val"])


@pytest.mark.skipif(not HAS_RAW, reason="нет исходных данных")
def test_train_save_load_predict(tmp_path):
    cfg = load_config()
    (xtr, ytr), (xva, yva), _ = load_dataset()
    small = ((xtr[:3000], ytr[:3000]), (xva[:600], yva[:600]), None)
    r = run_experiment("mlp1", 123, cfg, small, save_model=False, log=False, max_epochs=2,
                       runs_dir=tmp_path / "runs")
    assert r["val_acc"] > 0.6  # даже 2 эпохи на 3000 примерах дают осмысленный результат
    path = tmp_path / "mlp1-s0.keras"
    r["model_obj"].save(path)
    m = load_model("mlp1", 0, models_dir=tmp_path)
    img = Image.fromarray((xva[0, ..., 0] * 255).astype(np.uint8))
    p = predict(m, preprocess(img), threshold=0.0)
    assert 0 <= p.label < 10 and abs(p.probabilities.sum() - 1) < 1e-5


@pytest.mark.skipif(not (ROOT / "models" / "cnn2-s0.keras").exists(), reason="нет обученной модели")
def test_cli_png_end_to_end(tmp_path):
    _, _, (xte, yte) = load_dataset()
    img_path = tmp_path / "sample.png"
    Image.fromarray((xte[0, ..., 0] * 255).astype(np.uint8)).save(img_path)
    out = subprocess.run([sys.executable, "-m", "src.cli", str(img_path), "--model", "cnn2",
                          "--threshold", "0.0"], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "Ботинок" in out.stdout  # первое изображение теста — ботинок (класс 9)


@pytest.mark.skipif(not (ROOT / "models" / "cnn2-s0.keras").exists(), reason="нет обученной модели")
def test_cli_rejects_blank_image(tmp_path):
    p = tmp_path / "blank.png"
    Image.new("L", (40, 40), 255).save(p)
    out = subprocess.run([sys.executable, "-m", "src.cli", str(p), "--model", "cnn2"],
                         cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 3 and "Отказ" in out.stdout


@pytest.mark.skipif(not (ROOT / "models" / "cnn2-s0.keras").exists(), reason="нет обученной модели")
def test_streamlit_app_runs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120).run()
    assert not at.exception
    assert len(at.table) == 1
