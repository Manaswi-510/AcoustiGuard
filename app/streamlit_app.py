import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st
import torch

from src import config
from src.classifier import MODEL_PATH as CLF_PATH, WIDTH, Classifier, score
from src.features import load_audio
from src.predict import load_model, predict

NAVY, TEAL, GREEN, RED, GREY = "#10233f", "#0f8b8d", "#1b7f4d", "#b3261e", "#5b6678"
AMBER = "#9a6700"

st.set_page_config(page_title="AcoustiGuard", layout="centered")
st.markdown(f"""
<style>
.hero {{background:linear-gradient(120deg,{NAVY},{TEAL}); border-radius:14px; padding:30px 32px; margin-bottom:18px;}}
.hero h1 {{color:#ffffff; margin:0; padding:0; font-size:2.6rem;}}
.hero .sub {{color:#bfeeee; font-weight:600; margin:2px 0 14px;}}
.hero p.text {{color:#ffffff; margin:0; line-height:1.6;}}
.cards {{display:flex; flex-wrap:wrap; gap:12px; margin:8px 0 18px;}}
.card {{flex:1 1 140px; background:#eef6f7; border-top:4px solid {TEAL}; border-radius:10px; padding:12px 14px;}}
.card .label {{color:{GREY}; font-size:.8rem;}}
.card .value {{color:{NAVY}; font-size:1.15rem; font-weight:700;}}
.verdict {{border-radius:12px; padding:18px 22px; margin:6px 0 16px; color:#ffffff;}}
.verdict .title {{font-size:1.6rem; font-weight:700;}}
</style>
<div class="hero">
  <h1>AcoustiGuard</h1>
  <div class="sub">Anomaly detection from machine sound</div>
  <p class="text">Unexpected machine faults cause breakdowns and costly downtime, and checking
  machines by ear is slow and subjective. AcoustiGuard analyses a sound recording and reports
  whether it sounds normal or anomalous, so that a machine can be inspected early.</p>
</div>
""", unsafe_allow_html=True)


def cards(items):
    html = "".join(f'<div class="card"><div class="label">{k}</div><div class="value">{v}</div></div>'
                   for k, v in items)
    st.markdown(f'<div class="cards">{html}</div>', unsafe_allow_html=True)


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

@st.cache_resource
def get_classifier(mtime):
    saved = torch.load(CLF_PATH, map_location="cpu", weights_only=True)
    net = Classifier()
    net.load_state_dict(saved["state_dict"])
    net.eval()
    return net, saved


classifier = None
if CLF_PATH.exists():
    net, saved = get_classifier(CLF_PATH.stat().st_mtime)
    if saved["threshold"] is not None:
        classifier = (net, saved)

share = ckpt["loudness_weight"]
st.subheader("How it works")
cards([("Input channel", f"Channel {config.CHANNEL + 1} (first microphone)"),
       ("Known faults", "CNN classifier" if classifier else "Not installed"),
       ("Unfamiliar sounds", f"CNN autoencoder + {share:.0%} loudness")])
st.caption("The model was trained on 8-microphone recordings and uses only the first channel. "
           "Single-channel files are also accepted. Results are reliable only for the machine "
           "and recording setup used in training.")

st.subheader("Check a recording")
upload = st.file_uploader("Upload a .wav file", type=["wav"])
if not upload:
    st.stop()

try:
    info = sf.info(upload)
    upload.seek(0)
    result = predict(upload, model, ckpt)
    upload.seek(0)
    audio, _ = load_audio(upload)
except Exception as e:
    st.error(f"Could not analyse this file: {e}")
    st.stop()

used = config.CHANNEL + 1 if config.CHANNEL < info.channels else 1
cards([("Channels in file", info.channels),
       ("Channel analysed", f"{used} of {info.channels}"),
       ("Sample rate", f"{info.samplerate:,} Hz"),
       ("Duration", f"{info.duration:.1f} s")])
if info.samplerate != config.SAMPLE_RATE:
    st.warning(f"The file was resampled to {config.SAMPLE_RATE:,} Hz before analysis.")

st.caption(f"Audio of the analysed channel ({used})")
st.audio(audio, sample_rate=config.SAMPLE_RATE)

probability = None
if classifier and result["spec"].shape[1] >= WIDTH:
    net, saved = classifier
    x = (result["spec"] - saved["mean"].numpy()) / saved["std"].numpy()
    probability = float(score(net, [x.astype(np.float32)])[0])

unusual = result["is_anomaly"]
if probability is None:
    colour, title, note = (
        (RED, "Anomaly detected", "The autoencoder score is above its threshold. Inspect the machine.")
        if unusual else
        (GREEN, "Sounds normal", "The score is within the threshold. Some faults can still be missed."))
elif probability > saved["threshold"]:
    colour, title, note = RED, "Anomaly detected", "The classifier recognises a fault pattern. Inspect the machine."
elif unusual:
    colour, title, note = (AMBER, "Unfamiliar sound",
                           "No known fault pattern, but the autoencoder finds the sound unusual. Worth checking.")
else:
    colour, title, note = GREEN, "Sounds normal", "Neither model flags this recording."
st.markdown(f'<div class="verdict" style="background:{colour}"><div class="title">{title}</div>'
            f'<div>{note}</div></div>', unsafe_allow_html=True)

items = []
if probability is not None:
    items += [("Classifier score (0 to 1)", f"{probability:.3f}"),
              ("Classifier threshold", f"{saved['threshold']:.3f}")]
items += [("Autoencoder score", f"{result['score']:.2f}"),
          ("Autoencoder threshold", f"{result['threshold']:.2f}")]
cards(items)

st.subheader("Spectrogram")
freqs = librosa.mel_frequencies(n_mels=config.N_MELS, fmax=config.SAMPLE_RATE / 2)
ticks = [int(np.argmin(np.abs(freqs - f))) for f in (100, 500, 1000, 2000, 4000, 8000)]
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.imshow(result["spec"], origin="lower", aspect="auto", cmap="viridis",
          extent=[0, len(audio) / config.SAMPLE_RATE, 0, config.N_MELS])
ax.set_yticks(ticks, ["100", "500", "1k", "2k", "4k", "8k"])
ax.set_xlabel("time (s)"); ax.set_ylabel("frequency (Hz)")
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.subheader("Unusual frequency bands")
dev = result["band_deviation"]
fig, ax = plt.subplots(figsize=(8, 2.8))
ax.bar(np.arange(config.N_MELS), dev, width=1, color=np.where(np.abs(dev) > 2, RED, TEAL))
ax.set_xticks(ticks, ["100", "500", "1k", "2k", "4k", "8k"])
ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("deviation")
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)
st.caption("Red bars are frequency bands where the autoencoder's reconstruction error is far from "
           "what it shows for normal recordings.")
