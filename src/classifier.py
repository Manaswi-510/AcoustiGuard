"""Supervised CNN: learns from normal AND abnormal files. Usage: python -m src.classifier
Uses the same test files as the CAE. Does not change the CAE or the app."""
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             roc_auc_score)

from . import config
from .dataset import load_specs
from .evaluate import choose_threshold

WIDTH, CROPS, EPOCHS, PATIENCE, MAX_MINUTES = 128, 4, 40, 10, 25
MODEL_PATH = config.ROOT / "models" / "classifier.pt"


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        layers, c_in = [], 1
        for c_out in (16, 32, 64, 128):
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out),
                       nn.ReLU(), nn.MaxPool2d(2)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128 * 8, 1))

    def forward(self, x):
        h = self.features(x).mean(dim=3)          # average over time, keep frequency
        return self.head(h.flatten(1)).squeeze(1)


@torch.no_grad()
def score(model, specs):
    """One probability of 'abnormal' per file."""
    model.eval()
    out = []
    for spec in specs:
        starts = list(range(0, spec.shape[1] - WIDTH + 1, WIDTH // 2)) + [spec.shape[1] - WIDTH]
        x = torch.from_numpy(np.stack([spec[:, s:s + WIDTH] for s in starts])[:, None])
        out.append(torch.sigmoid(model(x).mean()).item())
    return np.array(out)


def main():
    torch.manual_seed(config.SEED)
    rng = np.random.default_rng(config.SEED)
    df = pd.read_csv(config.SPLIT_PATH)

    # Test files stay the same. Most abnormal validation files move to training.
    abnormal_val = df.index[(df.split == "val") & (df.label == "abnormal")].to_numpy().copy()
    rng.shuffle(abnormal_val)
    df.loc[abnormal_val[:150], "split"] = "train"
    print(df.groupby(["split", "label"]).size().to_string())

    def load(split):
        specs, labels = [], []
        for target, label in enumerate(["normal", "abnormal"]):
            part = load_specs(df, split, label)
            specs += part
            labels += [target] * len(part)
        return specs, np.array(labels)

    (train, y_train), (val, y_val), (test, y_test) = load("train"), load("val"), load("test")
    stacked = np.concatenate(train, axis=1)
    mean = stacked.mean(axis=1, keepdims=True)
    std = stacked.std(axis=1, keepdims=True) + 1e-6
    train, val, test = ([(s - mean) / std for s in part] for part in (train, val, test))

    model = Classifier()
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    weight = torch.tensor(float((y_train == 0).sum() / (y_train == 1).sum()))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)   # abnormal files are fewer

    best, best_state, waited, start = (-1, 0), None, 0, time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = rng.permutation(np.repeat(np.arange(len(train)), CROPS))
        total = 0.0
        for i in range(0, len(order), 32):
            batch = order[i:i + 32]
            if len(batch) < 2:
                continue
            crops = []
            for j in batch:
                s = rng.integers(0, train[j].shape[1] - WIDTH + 1)
                crop = train[j][:, s:s + WIDTH].copy()
                f = rng.integers(0, config.N_MELS - 8)
                crop[f:f + rng.integers(0, 8)] = 0          # hide a few bands (augmentation)
                crops.append(crop)
            x = torch.from_numpy(np.stack(crops)[:, None])
            target = torch.from_numpy(y_train[batch]).float()
            loss = loss_fn(model(x), target)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(batch)

        p = score(model, val)
        auc = roc_auc_score(y_val, p)
        val_loss = float(-np.mean(y_val * np.log(p + 1e-7) + (1 - y_val) * np.log(1 - p + 1e-7)))
        minutes = (time.time() - start) / 60
        print(f"epoch {epoch:2d}  loss {total / len(order):.3f}  val AUC {auc:.3f}  "
              f"({minutes:.1f} min)", flush=True)
        if (auc, -val_loss) > best:
            best, best_state, waited = (auc, -val_loss), copy.deepcopy(model.state_dict()), 0
            torch.save({"state_dict": best_state, "mean": torch.from_numpy(mean),
                        "std": torch.from_numpy(std), "threshold": None}, MODEL_PATH)
        else:
            waited += 1
        if waited >= PATIENCE or minutes > MAX_MINUTES:
            break

    model.load_state_dict(best_state)
    threshold = choose_threshold(y_val, score(model, val))   # validation only
    p = score(model, test)
    pred = (p > threshold).astype(int)
    results = {"test_accuracy": accuracy_score(y_test, pred),
               "test_auc": roc_auc_score(y_test, p),
               "threshold": threshold,
               "confusion_matrix [[TN, FP], [FN, TP]]": confusion_matrix(y_test, pred).tolist()}
    text = json.dumps(results, indent=2) + "\n\n" + classification_report(
        y_test, pred, target_names=["normal", "abnormal"], digits=3)
    print(text)
    (config.REPORT_DIR / "classifier_metrics.txt").write_text(text, encoding="utf-8")
    torch.save({"state_dict": best_state, "mean": torch.from_numpy(mean),
                "std": torch.from_numpy(std), "threshold": threshold}, MODEL_PATH)


if __name__ == "__main__":
    main()
