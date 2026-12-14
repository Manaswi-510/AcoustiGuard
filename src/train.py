"""Train the CAE on normal sounds only. Usage: python -m src.train"""
import copy
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config
from .dataset import RandomPatches, grid_patches, load_specs, make_split, normalise
from .model import CAE


def main():
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    df = make_split()
    print(df.groupby(["split", "label"]).size().to_string())

    train_specs = load_specs(df, "train", "normal")
    val_specs = load_specs(df, "val", "normal")

    # normalisation statistics come from training data only
    stacked = np.concatenate(train_specs, axis=1)
    mean = stacked.mean(axis=1, keepdims=True)
    std = stacked.std(axis=1, keepdims=True) + 1e-6
    train_specs = [normalise(s, mean, std) for s in train_specs]
    val_x = torch.from_numpy(np.concatenate(
        [grid_patches(normalise(s, mean, std)) for s in val_specs]))

    loader = DataLoader(RandomPatches(train_specs), batch_size=config.BATCH_SIZE, shuffle=True)
    model = CAE(config.LATENT_DIM).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    loss_fn = torch.nn.MSELoss()

    history, best, best_state, waited = [], float("inf"), None, 0
    for epoch in range(1, config.EPOCHS + 1):
        model.train()
        total = 0.0
        for x in loader:
            x = x.to(device)
            loss = loss_fn(model(x), x)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(x)
        train_loss = total / len(loader.dataset)

        model.eval()
        with torch.no_grad():
            val_loss = sum(
                loss_fn(model(b.to(device)), b.to(device)).item() * len(b)
                for b in val_x.split(config.BATCH_SIZE)) / len(val_x)
        history.append((train_loss, val_loss))
        print(f"epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}")

        if val_loss < best - 1e-4:
            best, best_state, waited = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= config.PATIENCE:
                print("Early stopping.")
                break

    if best_state is None:
        raise SystemExit("Training failed: validation loss was never a valid number.")
    config.MODEL_PATH.parent.mkdir(exist_ok=True)
    torch.save({
        "state_dict": {k: v.cpu() for k, v in best_state.items()},
        "mean": torch.from_numpy(mean), "std": torch.from_numpy(std),
        "latent_dim": config.LATENT_DIM, "threshold": None,
    }, config.MODEL_PATH)

    plt.figure(figsize=(8, 4))
    plt.plot([h[0] for h in history], label="train")
    plt.plot([h[1] for h in history], label="validation (normal)")
    plt.xlabel("epoch"); plt.ylabel("MSE"); plt.legend(); plt.tight_layout()
    plt.savefig(config.REPORT_DIR / "loss_curve.png", dpi=150)
    print("Saved", config.MODEL_PATH, "\nNext: python -m src.evaluate")


if __name__ == "__main__":
    main()
