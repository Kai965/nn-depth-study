"""Модульные тесты: данные, модели, предобработка, статистика."""
import numpy as np
import pytest
from PIL import Image

from src.data import (CLASS_NAMES, OFFICIAL_MD5, duplicate_report, file_hash, make_split,
                      normalize)
from src.evaluate import ci95, mcnemar
from src.inference import RejectedInput, predict, preprocess
from src.models import DESCRIPTIONS, build_model, depth_of


def test_normalize_range_and_shape():
    x = np.array([[[0, 255], [128, 64]]], dtype=np.uint8)
    y = normalize(x)
    assert y.shape == (1, 2, 2, 1) and y.dtype == np.float32
    assert y.min() == 0.0 and y.max() == 1.0


def test_normalize_rejects_float():
    with pytest.raises(TypeError):
        normalize(np.zeros((2, 2), dtype=np.float32))


def test_split_is_stratified_and_disjoint():
    y = np.repeat(np.arange(10), 100)
    tr, va = make_split(y, 200, seed=1)
    assert len(set(tr) & set(va)) == 0 and len(tr) + len(va) == 1000
    assert np.all(np.bincount(y[va]) == 20)


def test_split_reproducible():
    y = np.repeat(np.arange(10), 50)
    assert np.array_equal(make_split(y, 100, 7)[1], make_split(y, 100, 7)[1])


def test_duplicate_report_finds_overlap():
    a = np.zeros((3, 4, 4), np.uint8); a[1, 0, 0] = 1; a[2, 1, 1] = 2
    b = np.stack([a[0], np.full((4, 4), 9, np.uint8)])
    r = duplicate_report(a, b)
    assert r["train_unique"] == 3 and r["train_test_overlap"] == 1


def test_file_hash(tmp_path):
    p = tmp_path / "f.bin"; p.write_bytes(b"abc")
    assert file_hash(p, "md5") == "900150983cd24fb0d6963f7d28e17f72"
    assert len(file_hash(p)) == 64


def test_official_md5_table_complete():
    assert len(OFFICIAL_MD5) == 4 and len(CLASS_NAMES) == 10


@pytest.mark.parametrize("name,params", [("softmax", 7850), ("mlp1", 203530), ("mlp3", 335114),
                                         ("mlp8", 664074), ("cnn2", 225034)])
def test_param_counts(name, params):
    assert build_model(name).count_params() == params


def test_all_models_output_probabilities():
    x = np.random.default_rng(0).random((4, 28, 28, 1)).astype("float32")
    for name in DESCRIPTIONS:
        p = build_model(name).predict(x, verbose=0)
        assert p.shape == (4, 10)
        assert np.allclose(p.sum(1), 1.0, atol=1e-5)


def test_depth_definition():
    assert depth_of("softmax") == 1 and depth_of("mlp8") == 9 and depth_of("cnn6_bn") == 8


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        build_model("resnet152")


def test_preprocess_inverts_light_background():
    img = Image.new("L", (100, 100), 255)
    for i in range(30, 70):
        for j in range(30, 70):
            img.putpixel((i, j), 0)
    x = preprocess(img)
    assert x.shape == (28, 28, 1)
    assert x[0, 0, 0] < 0.1 and x[14, 14, 0] > 0.9  # фон тёмный, предмет светлый


def test_preprocess_rejects_blank():
    with pytest.raises(RejectedInput):
        preprocess(Image.new("L", (28, 28), 0))


def test_predict_rejects_wrong_shape():
    with pytest.raises(RejectedInput):
        predict(build_model("softmax"), np.zeros((28, 28), "float32"))


def test_predict_threshold_behaviour():
    m = build_model("softmax")  # необученная модель даёт почти равномерные вероятности
    x = np.random.default_rng(1).random((28, 28, 1)).astype("float32")
    assert predict(m, x, threshold=0.99).accepted is False
    assert predict(m, x, threshold=0.0).accepted is True


def test_ci95_and_mcnemar():
    m, sd, h = ci95([0.80, 0.82, 0.84])
    assert abs(m - 0.82) < 1e-9 and h > 0
    y = np.array([0, 1, 1, 0]); a = np.array([0, 1, 1, 1]); b = np.array([1, 1, 0, 1])
    r = mcnemar(y, a, b)
    assert r["a_right_b_wrong"] == 2 and r["a_wrong_b_right"] == 0 and 0 < r["p"] <= 1
