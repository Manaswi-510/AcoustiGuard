"""Train / validation / test split and PyTorch datasets."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import config
from .features import file_to_logmel


def make_split():
    rng = np.random.default_rng(config.SEED)
    rows = []
    for label in ["normal", "abnormal"]:
        files = sorted(p for p in (config.DATA_DIR / label).iterdir() if p.suffix.lower() == ".wav")
        if len(files) < 4:
            raise SystemExit(f"Not enough .wav files in {config.DATA_DIR / label}")
        files = [files[i] for i in rng.permutation(len(files))]
        n = len(files)
        if label == "normal":
            n_val, n_test = round(n * config.NORMAL_VAL), round(n * config.NORMAL_TEST)
            splits = ["val"] * n_val + ["test"] * n_test + ["train"] * (n - n_val - n_test)
        else:  # abnormal files are never used for training
            n_val = round(n * config.ABNORMAL_VAL)
            splits = ["val"] * n_val + ["test"] * (n - n_val)
        rows += [{"file": f.name, "label": label, "split": s} for f, s in zip(files, splits)]
    df = pd.DataFrame(rows)
    config.REPORT_DIR.mkdir(exist_ok=True)
    df.to_csv(config.SPLIT_PATH, index=False)
    return df


def load_specs(df, split, label):
    part = df[(df.split == split) & (df.label == label)]
    print(f"Loading {len(part)} {label} files ({split})...")
    return [file_to_logmel(config.DATA_DIR / label / name) for name in part.file]


def grid_patches(spec):
    """Overlapping patches covering the whole spectrogram: (n, 1, mels, frames)."""
    last = spec.shape[1] - config.PATCH_FRAMES
    starts = list(range(0, last + 1, config.PATCH_HOP))
    if starts[-1] != last:
        starts.append(last)
    return np.stack([spec[:, s:s + config.PATCH_FRAMES] for s in starts])[:, None]


def normalise(spec, mean, std):
    return (spec - mean) / std


class RandomPatches(Dataset):
    """Random crops from the normal training spectrograms."""

    def __init__(self, specs):
        self.specs = specs

    def __len__(self):
        return len(self.specs) * config.CROPS_PER_FILE

    def __getitem__(self, i):
        spec = self.specs[i % len(self.specs)]
        start = torch.randint(0, spec.shape[1] - config.PATCH_FRAMES + 1, (1,)).item()
        return torch.from_numpy(spec[None, :, start:start + config.PATCH_FRAMES].copy())
