"""All paths and settings in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "id_00"
MODEL_PATH = ROOT / "models" / "cae_fan_id_00.pt"
REPORT_DIR = ROOT / "reports"
SPLIT_PATH = REPORT_DIR / "splits.csv"

SEED = 42

# Audio and log-mel spectrogram
SAMPLE_RATE = 16000
CHANNEL = 0            # which microphone to use from multi-channel files
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 128
PATCH_FRAMES = 64      # CAE input is 128 x 64 (about 2 seconds)
PATCH_HOP = 32         # step between patches when scoring a file

# Split (by file, so patches of one recording never cross sets)
NORMAL_VAL = 0.15
NORMAL_TEST = 0.15     # the rest of the normal files are for training
ABNORMAL_VAL = 0.50    # the rest of the abnormal files are for testing

# Training
LATENT_DIM = 64
BATCH_SIZE = 64
EPOCHS = 60
PATIENCE = 8
LEARNING_RATE = 1e-3
CROPS_PER_FILE = 8     # random patches per training file in each epoch

# Threshold, chosen on validation data only
#   "youden"     : best (detection rate - false alarm rate), needs abnormal val files
#   "percentile" : percentile of normal val scores, needs no abnormal files
THRESHOLD_METHOD = "youden"
PERCENTILE = 95
