"""Choose the threshold on validation data, then report on the test set.
Usage: python -m src.evaluate"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from sklearn.covariance import LedoitWolf
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, roc_curve)

from . import config
from .dataset import load_specs
from .predict import analyse, combine, load_model, residual_vector


def parts_for(split, df, model, mean, std, centre, precision):
    """Labels, CAE residual distances and loudness for every file in a split."""
    y, distances, loudness = [], [], []
    for target, label in enumerate(["normal", "abnormal"]):
        part = df[(df.split == split) & (df.label == label)]
        print(f"Scoring {len(part)} {label} files ({split})...")
        for name in part.file:
            _, _, distance, rms = analyse(config.DATA_DIR / label / name,
                                          model, mean, std, centre, precision)
            y.append(target)
            distances.append(distance)
            loudness.append(rms)
    return np.array(y), np.array(distances), np.array(loudness)


def loudness_auc(df):
    """Baseline: how well does volume alone separate the test files?"""
    part = df[df.split == "test"]
    rms = [np.sqrt(np.mean(sf.read(config.DATA_DIR / r.label / r.file)[0] ** 2))
           for r in part.itertuples()]
    return roc_auc_score(part.label == "abnormal", rms)


def choose_threshold(y, s):
    if config.THRESHOLD_METHOD == "percentile":
        return float(np.percentile(s[y == 0], config.PERCENTILE))
    fpr, tpr, thr = roc_curve(y, s)
    i = 1 + int(np.argmax((tpr - fpr)[1:]))   # index 0 is an infinite threshold
    # roc_curve counts score >= thr[i]; sit just below it because we use score > threshold
    lower = s[s < thr[i]]
    return float((thr[i] + lower.max()) / 2) if len(lower) else float(thr[i])


def main():
    df = pd.read_csv(config.SPLIT_PATH)
    model, ckpt = load_model()
    mean, std = ckpt["mean"].numpy(), ckpt["std"].numpy()

    # what reconstruction errors normally look like, from training files only
    train = np.stack([residual_vector(model, spec, mean, std)
                      for spec in load_specs(df, "train", "normal")])
    fit = LedoitWolf().fit(train)
    centre, precision = fit.location_, fit.precision_

    y_val, d_val, l_val = parts_for("val", df, model, mean, std, centre, precision)
    # scale both parts by how they vary on normal validation files
    cae, loud = np.log(d_val[y_val == 0] + 1e-9), l_val[y_val == 0]
    scale = [float(cae.mean()), float(cae.std()), float(loud.mean()), float(loud.std())]

    # choose the loudness share on validation data only
    table = {w: roc_auc_score(y_val, combine(d_val, l_val, w, scale))
             for w in [0.0, 0.25, 0.5, 0.75, 1.0]}
    print("\nloudness share -> validation AUC")
    for w, auc in table.items():
        print(f"  {w:.2f}  {auc:.3f}")
    weight = max(table, key=table.get)
    s_val = combine(d_val, l_val, weight, scale)
    threshold = choose_threshold(y_val, s_val)

    y_test, d_test, l_test = parts_for("test", df, model, mean, std, centre, precision)
    s_test = combine(d_test, l_test, weight, scale)
    pred = (s_test > threshold).astype(int)

    cm = confusion_matrix(y_test, pred)
    results = {
        "threshold_method": config.THRESHOLD_METHOD,
        "loudness_share": weight,
        "val_auc_by_loudness_share": table,
        "test_auc_cae_only": roc_auc_score(y_test, d_test),
        "threshold": threshold,
        "val_auc": roc_auc_score(y_val, s_val),
        "test_auc_loudness_only_baseline": loudness_auc(df),
        "test_auc": roc_auc_score(y_test, s_test),
        "test_pauc_fpr_0.1": roc_auc_score(y_test, s_test, max_fpr=0.1),
        "test_confusion_matrix [[TN, FP], [FN, TP]]": cm.tolist(),
    }
    report = classification_report(y_test, pred, target_names=["normal", "abnormal"], digits=3)
    print(json.dumps(results, indent=2))
    print(report)
    (config.REPORT_DIR / "metrics.txt").write_text(
        json.dumps(results, indent=2) + "\n\n" + report, encoding="utf-8")

    ckpt["threshold"] = threshold
    ckpt["loudness_weight"] = float(weight)
    ckpt["scale"] = scale
    ckpt["centre"] = torch.from_numpy(np.asarray(centre))
    ckpt["precision"] = torch.from_numpy(np.asarray(precision))
    torch.save(ckpt, config.MODEL_PATH)

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
    bins = np.linspace(s_test.min(), s_test.max(), 40)
    a.hist(s_test[y_test == 0], bins=bins, alpha=0.6, label="normal")
    a.hist(s_test[y_test == 1], bins=bins, alpha=0.6, label="abnormal")
    a.axvline(threshold, color="black", ls="--", label="threshold")
    a.set_title("Test anomaly scores"); a.set_xlabel("anomaly score"); a.legend()
    fpr, tpr, _ = roc_curve(y_test, s_test)
    b.plot(fpr, tpr); b.plot([0, 1], [0, 1], "k:")
    b.set_title(f"Test ROC (AUC {results['test_auc']:.3f})")
    b.set_xlabel("false alarm rate"); b.set_ylabel("detection rate")
    plt.tight_layout()
    plt.savefig(config.REPORT_DIR / "evaluation.png", dpi=150)
    print("Threshold saved in the model file. Plots are in reports/")


if __name__ == "__main__":
    main()
