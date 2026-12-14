"""Compare ways of scoring a file. Uses the trained model, no retraining.
Fits on normal TRAINING files, compares on VALIDATION files. The test set is not touched.
Usage: python -m src.experiments"""
import numpy as np
import pandas as pd
import torch
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from . import config
from .dataset import load_specs
from .predict import load_model, score_spec


def extract(spec, model, mean, std):
    _, x, recon, _ = score_spec(model, spec, mean, std)
    diff = recon - x                                        # (patches, 1, mels, frames)
    with torch.no_grad():
        latent = model.encoder(torch.from_numpy(x)).numpy()
    return {
        "bin_error": (diff ** 2).mean(axis=(0, 1, 3)),      # error in each mel band
        "residual": diff.mean(axis=(0, 1, 3)),              # signed error in each band
        "latent": latent.mean(axis=0),                      # bottleneck values
        "stats": np.concatenate([spec.mean(axis=1), spec.std(axis=1)]),  # no CAE
    }


def stack(items, key):
    return np.stack([item[key] for item in items])


def mahalanobis(train, val):
    return LedoitWolf().fit(train).mahalanobis(val)


def main():
    df = pd.read_csv(config.SPLIT_PATH)
    model, ckpt = load_model()
    mean, std = ckpt["mean"].numpy(), ckpt["std"].numpy()

    def features(split, label):
        return [extract(s, model, mean, std) for s in load_specs(df, split, label)]

    train = features("train", "normal")
    val_normal, val_abnormal = features("val", "normal"), features("val", "abnormal")
    val = val_normal + val_abnormal
    y = np.array([0] * len(val_normal) + [1] * len(val_abnormal))

    tr_err, va_err = stack(train, "bin_error"), stack(val, "bin_error")
    z = (va_err - tr_err.mean(axis=0)) / (tr_err.std(axis=0) + 1e-9)
    tr_st, va_st = stack(train, "stats"), stack(val, "stats")
    mu, sd = tr_st.mean(axis=0), tr_st.std(axis=0) + 1e-6
    knn = NearestNeighbors(n_neighbors=3).fit((tr_st - mu) / sd)

    methods = {
        "CAE: mean error (current)": va_err.mean(axis=1),
        "CAE: error in lowest 16 bands": va_err[:, :16].mean(axis=1),
        "CAE: 10 most unusual bands": np.sort(z, axis=1)[:, -10:].mean(axis=1),
        "CAE: residual distance": mahalanobis(stack(train, "residual"), stack(val, "residual")),
        "CAE: bottleneck distance": mahalanobis(stack(train, "latent"), stack(val, "latent")),
        "No CAE: spectrum distance": mahalanobis(tr_st, va_st),
        "No CAE: nearest neighbours": knn.kneighbors((va_st - mu) / sd)[0].mean(axis=1),
    }
    lines = [f"Validation files: {len(val_normal)} normal, {len(val_abnormal)} abnormal", "",
             f"{'method':34}{'AUC':>7}{'pAUC':>8}"]
    for name, s in methods.items():
        lines.append(f"{name:34}{roc_auc_score(y, s):7.3f}{roc_auc_score(y, s, max_fpr=0.1):8.3f}")
    text = "\n".join(lines)
    print(text)
    (config.REPORT_DIR / "experiments.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
