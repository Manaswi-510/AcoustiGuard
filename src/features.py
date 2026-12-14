"""Audio loading and log-mel features, shared by training and the app."""
import librosa
import numpy as np
import soundfile as sf

from . import config


def load_audio(source):
    """source: a file path or an uploaded file object. Returns mono audio and its original rate."""
    y, sr = sf.read(source, dtype="float32", always_2d=True)
    y = y[:, config.CHANNEL if config.CHANNEL < y.shape[1] else 0]
    if sr != config.SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=config.SAMPLE_RATE)
    return y, sr


def log_mel(y):
    mel = librosa.feature.melspectrogram(
        y=y, sr=config.SAMPLE_RATE, n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH, n_mels=config.N_MELS)
    # fixed reference, so loudness differences between files are kept
    return librosa.power_to_db(mel, ref=1.0, top_db=None).astype(np.float32)


def file_to_logmel(source):
    y, _ = load_audio(source)
    spec = log_mel(y)
    if spec.shape[1] < config.PATCH_FRAMES:
        raise ValueError("Recording is too short: at least 2.1 seconds is needed.")
    return spec
