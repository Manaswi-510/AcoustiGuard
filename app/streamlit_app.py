import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import streamlit as st

from src import config
from src.predict import load_model, predict

st.set_page_config(page_title="AcoustiGuard", page_icon="🔊")
st.title("AcoustiGuard")
st.caption("Fan sound anomaly detection (trained on fan id_00 only)")


@st.cache_resource
def get_model(mtime):   # reloads when the model file changes
    return load_model()


if not config.MODEL_PATH.exists():
    st.error("No model found. Run training and evaluation first.")
    st.stop()
model, ckpt = get_model(config.MODEL_PATH.stat().st_mtime)
if ckpt["threshold"] is None or "loudness_weight" not in ckpt:
    st.error("No threshold yet. Run: python -m src.evaluate")
    st.stop()

upload = st.file_uploader("Upload a fan recording (.wav)", type=["wav"])
if upload:
    st.audio(upload)
    upload.seek(0)
    try:
        result = predict(upload, model, ckpt)
    except Exception as e:
        st.error(f"Could not analyse this file: {e}")
        st.stop()

    if result["is_anomaly"]:
        st.error("Anomaly detected")
    else:
        st.success("Sounds normal")
    left, right = st.columns(2)
    left.metric("Anomaly score", f"{result['score']:.2f}")
    right.metric("Threshold", f"{result['threshold']:.2f}")

    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 5))
    a.imshow(result["spec"], origin="lower", aspect="auto")
    a.set_title("Log-mel spectrogram"); a.set_ylabel("mel band")
    b.bar(range(config.N_MELS), result["band_deviation"], width=1)
    b.set_title("How unusual the reconstruction error is, by mel band")
    b.set_xlabel("mel band (low to high frequency)"); b.set_ylabel("deviation")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
