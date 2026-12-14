"""Score one recording. Usage: python -m src.predict path\\to\\file.wav"""
import sys

import numpy as np
import torch

from . import config
from .dataset import grid_patches, normalise
from .features import load_audio, log_mel
from .model import CAE


def load_model(path=config.MODEL_PATH):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = CAE(ckpt["latent_dim"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def score_spec(model, spec, mean, std, device="cpu"):
    """Anomaly score of a file = mean reconstruction error over its patches."""
    x = torch.from_numpy(grid_patches(normalise(spec, mean, std))).to(device)
    recon = model(x)
    errors = ((recon - x) ** 2).mean(dim=(1, 2, 3))
    return float(errors.mean()), x.cpu().numpy(), recon.cpu().numpy(), errors.cpu().numpy()


def residual_vector(model, spec, mean, std):
    """Average signed reconstruction error in each mel band."""
    _, x, recon, _ = score_spec(model, spec, mean, std)
    return (recon - x).mean(axis=(0, 1, 3))


def residual_distance(residual, centre, precision):
    """Mahalanobis distance from the residuals seen on normal training files."""
    d = residual - centre
    return float(d @ precision @ d)


def analyse(source, model, mean, std, centre, precision):
    """The two things the final score is made of: CAE residual distance and loudness."""
    y, _ = load_audio(source)
    spec = log_mel(y)
    if spec.shape[1] < config.PATCH_FRAMES:
        raise ValueError("Recording is too short: at least 2.1 seconds is needed.")
    residual = residual_vector(model, spec, mean, std)
    distance = residual_distance(residual, centre, precision)
    rms = float(np.sqrt(np.mean(y.astype("float64") ** 2)))
    return spec, residual, distance, rms


def combine(distance, rms, weight, scale):
    """Weighted sum of both parts, each measured against normal files. weight = share of loudness."""
    cae = (np.log(distance + 1e-9) - scale[0]) / scale[1]
    loud = (rms - scale[2]) / scale[3]
    return (1 - weight) * cae + weight * loud


def predict(source, model, ckpt):
    mean, std = ckpt["mean"].numpy(), ckpt["std"].numpy()
    centre, precision = ckpt["centre"].numpy(), ckpt["precision"].numpy()
    spec, residual, distance, rms = analyse(source, model, mean, std, centre, precision)
    score = float(combine(distance, rms, ckpt["loudness_weight"], ckpt["scale"]))
    spread = np.sqrt(np.diag(np.linalg.inv(precision)))
    return {"score": score, "threshold": ckpt["threshold"],
            "is_anomaly": score > ckpt["threshold"], "spec": spec,
            "band_deviation": (residual - centre) / spread}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m src.predict file.wav")
    model, ckpt = load_model()
    if ckpt["threshold"] is None or "loudness_weight" not in ckpt:
        raise SystemExit("No threshold yet. Run: python -m src.evaluate")
    r = predict(sys.argv[1], model, ckpt)
    print(f"score={r['score']:.4f}  threshold={r['threshold']:.4f}  ->  "
          f"{'ANOMALY' if r['is_anomaly'] else 'NORMAL'}")
