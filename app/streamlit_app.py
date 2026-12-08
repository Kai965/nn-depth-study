"""Прототип: веб-интерфейс Streamlit.

Запуск: streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import CLASS_NAMES_RU, load_dataset  # noqa: E402
from src.inference import DEFAULT_THRESHOLD, RejectedInput, load_model, predict, preprocess  # noqa: E402
from src.models import DESCRIPTIONS  # noqa: E402

st.set_page_config(page_title="Fashion-MNIST: сравнение архитектур", layout="wide")
st.title("Классификация одежды: сравнение архитектур нейронных сетей")
st.caption("Итоговая кейсовая работа, тема 19. Модели обучены на Fashion-MNIST (28×28, 10 классов).")

available = [m for m in DESCRIPTIONS if (ROOT / "models" / f"{m}-s0.keras").exists()]
if not available:
    st.error("Обученные модели не найдены. Выполните: python -m src.train --all")
    st.stop()

with st.sidebar:
    st.header("Настройки")
    chosen = st.multiselect("Модели для сравнения", available,
                            default=[m for m in ["mlp3", "mlp8_sigmoid", "cnn6_bn"] if m in available],
                            format_func=lambda m: f"{m} — {DESCRIPTIONS[m]}")
    threshold = st.slider("Порог уверенности", 0.3, 0.95, DEFAULT_THRESHOLD, 0.05)
    source = st.radio("Источник изображения", ["Пример из тестовой выборки", "Загрузить файл"])


@st.cache_resource
def get_model(name):
    return load_model(name)


@st.cache_data
def test_set():
    _, _, (x, y) = load_dataset()
    return x, y


x = None
true = None
if source == "Пример из тестовой выборки":
    xt, yt = test_set()
    idx = st.number_input("Номер изображения в тестовой выборке (0–9999)", 0, 9999, 42)
    x, true = xt[int(idx)], int(yt[int(idx)])
else:
    up = st.file_uploader("PNG или JPG с одним предметом одежды", type=["png", "jpg", "jpeg"])
    if up is not None:
        try:
            x = preprocess(Image.open(up))
        except RejectedInput as e:
            st.warning(f"Изображение отклонено: {e}")
        except UnidentifiedImageError:
            st.warning("Изображение отклонено: файл не является изображением PNG или JPG.")

if x is None:
    st.info("Выберите пример или загрузите изображение.")
    st.stop()

c1, c2 = st.columns([1, 3])
with c1:
    st.image((x[..., 0] * 255).astype(np.uint8), caption="Вход модели (28×28)", width=196)
    if true is not None:
        st.write(f"Истинный класс: **{CLASS_NAMES_RU[true]}**")
with c2:
    rows = []
    for m in chosen:
        r = predict(get_model(m), x, threshold)
        verdict = "✅" if (true is None or r.label == true) else "❌"
        rows.append({"Модель": m, "Прогноз": r.name_ru, "Уверенность": f"{r.confidence:.1%}",
                     "Решение": "принят" if r.accepted else "на проверку человеку",
                     "Верно": verdict if true is not None else "—"})
        with st.expander(f"{m}: вероятности по классам"):
            st.bar_chart({CLASS_NAMES_RU[i]: float(r.probabilities[i]) for i in range(10)})
    st.table(rows)
st.caption("Ограничения: модели обучены на центрированных силуэтах на чёрном фоне; на фотографиях "
           "с фоном и несколькими предметами результат ненадёжен.")
