"""
PyTorch neural network architectures for exoplanet detection.

Models: 

ExoplanetCNN      : Supervised 1-D CNN classifier.
ConvAutoencoder   : Unsupervised convolutional autoencoder for anomaly detection.
"""

import torch
import torch.nn as nn


class ExoplanetCNN(nn.Module):
    """
    1-D Convolutional Neural Network for binary exoplanet classification.

    Architecture:
    Conv1d(1, 16, kernel=20) -> ReLU -> MaxPool1d(4) -> Flatten
    -> Linear(16*794, 64) -> ReLU -> Linear(64, 1)

    The output is a raw logit; use BCEWithLogitsLoss during training
    and torch.sigmoid() at inference time.

    Parameters:
    input_length : int
        Number of time steps in each light curve. Default 3197
        (standard Kepler exoplanet dataset length).
    """

    def __init__(self, input_length: int = 3197):
        super().__init__()

        # Compute flattened size after conv + pool
        conv_out = (input_length - 20 + 1) // 4  # kernel=20, pool=4
        fc_in = 16 * conv_out

        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=20)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=4)
        self.fc1 = nn.Linear(fc_in, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters:
        x : torch.Tensor, shape (batch, 1, time_steps)

        Returns:
        torch.Tensor, shape (batch, 1)  – raw logits
        """
        x = self.pool(self.relu(self.conv1(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


class ConvAutoencoder(nn.Module):
    """
    Convolutional Autoencoder for unsupervised anomaly detection.

    Trained exclusively on non-planet (normal) light curves.
    At inference, stars whose reconstruction error significantly
    exceeds the training distribution are flagged as anomalies
    (i.e., potential exoplanet hosts).

    Architecture:
    Encoder: Conv1d(1→8, k=15) -> ReLU -> MaxPool1d(2)
             Conv1d(8→16, k=15) -> ReLU -> MaxPool1d(2)
    Decoder: ConvTranspose1d(16→8, k=2, s=2) -> ReLU
             ConvTranspose1d(8→1, k=2, s=2)
    """

    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=15, padding=7),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(8, 16, kernel_size=15, padding=7),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(16, 8, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose1d(8, 1, kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode then decode the input signal.

        The decoder output is trimmed or zero-padded to match the
        original input length exactly.

        Parameters:
        x : torch.Tensor, shape (batch, 1, time_steps)

        Returns:
        torch.Tensor, shape (batch, 1, time_steps) – reconstruction
        """
        recon = self.decoder(self.encoder(x))

        # Ensure reconstruction matches input length
        target_len = x.shape[2]
        if recon.shape[2] > target_len:
            recon = recon[:, :, :target_len]
        elif recon.shape[2] < target_len:
            pad = target_len - recon.shape[2]
            recon = torch.nn.functional.pad(recon, (0, pad))

        return recon
