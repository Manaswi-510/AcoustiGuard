"""Convolutional autoencoder."""
import torch.nn as nn


def down(c_in, c_out):   # convolution + pooling: halves height and width
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out),
        nn.ReLU(), nn.MaxPool2d(2))


def up(c_in, c_out):     # transposed convolution: doubles height and width
    return nn.Sequential(
        nn.ConvTranspose2d(c_in, c_out, 2, stride=2), nn.BatchNorm2d(c_out), nn.ReLU())


class CAE(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(          # 1 x 128 x 64
            down(1, 16),                       # 16 x 64 x 32
            down(16, 32),                      # 32 x 32 x 16
            down(32, 64),                      # 64 x 16 x 8
            down(64, 128),                     # 128 x 8 x 4
            nn.Flatten(),                      # 4096
            nn.Linear(128 * 8 * 4, latent_dim))  # bottleneck
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128 * 8 * 4), nn.ReLU(),
            nn.Unflatten(1, (128, 8, 4)),
            up(128, 64),
            up(64, 32),
            up(32, 16),
            nn.ConvTranspose2d(16, 1, 2, stride=2))  # no activation: output is normalised dB

    def forward(self, x):
        return self.decoder(self.encoder(x))
