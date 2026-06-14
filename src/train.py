"""
Training loops and evaluation helpers for both the supervised CNN
and the unsupervised ConvAutoencoder.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix

# Data helpers

def make_loaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    batch_size: int = 32,
) -> tuple[DataLoader, DataLoader]:
    """
    Wrap NumPy arrays in PyTorch DataLoaders.

    Parameters:
    X_train, X_test : np.ndarray, shape (n, 1, time_steps)
        Light curve arrays with a channel dimension.
    y_train, y_test : np.ndarray, shape (n,)
        Binary labels (1 = exoplanet, 0 = no exoplanet).
    batch_size : int

    Returns:
    (train_loader, test_loader)
    """
    def _make(X, y, shuffle):
        Xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        return DataLoader(TensorDataset(Xt, yt), batch_size=batch_size, shuffle=shuffle)

    return _make(X_train, y_train, True), _make(X_test, y_test, False)


# Supervised CNN trainer

def train_cnn(
    model: nn.Module,
    train_loader: DataLoader,
    n_epochs: int = 10,
    lr: float = 0.0005,
    pos_weight: float = 10.0,
    device: str = "cpu",
) -> list[float]:
    """
    Train the ExoplanetCNN with BCEWithLogitsLoss.

    Parameters:
    model : nn.Module
        Instantiated ExoplanetCNN (moved to ``device`` internally).
    train_loader : DataLoader
    n_epochs : int
    lr : float
        Adam learning rate.
    pos_weight : float
        Scalar weight for the positive (exoplanet) class to counter
        class imbalance.
    device : str

    Returns:
    list of float
        Per-epoch training losses.
    """
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    losses = []
    for epoch in range(n_epochs):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb).squeeze(), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        epoch_loss = total_loss / len(train_loader)
        losses.append(epoch_loss)
        print(f"Epoch {epoch + 1}/{n_epochs}  Loss: {epoch_loss:.4f}")

    return losses


def evaluate_cnn(
    model: nn.Module,
    test_loader: DataLoader,
    threshold: float = 0.5,
    device: str = "cpu",
) -> dict:
    """
    Evaluate a trained ExoplanetCNN on a test set.

    Parameters:
    model : nn.Module
    test_loader : DataLoader
    threshold : float
        Sigmoid probability threshold for classifying as exoplanet.
    device : str

    Returns:
    dict with keys 'report' (str) and 'confusion_matrix' (np.ndarray)
    """
    model.eval().to(device)
    all_preds, all_true = [], []

    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            probs = torch.sigmoid(model(xb).squeeze()).cpu()
            preds = (probs > threshold).int().numpy()
            all_preds.extend(preds)
            all_true.extend(yb.numpy())

    report = classification_report(all_true, all_preds, target_names=["No Planet", "Planet"])
    cm = confusion_matrix(all_true, all_preds)
    print(report)
    print("Confusion Matrix:\n", cm)
    return {"report": report, "confusion_matrix": cm}


# Autoencoder trainer

def train_autoencoder(
    model: nn.Module,
    normal_loader: DataLoader,
    n_epochs: int = 15,
    lr: float = 0.001,
    device: str = "cpu",
) -> list[float]:
    """
    Train the ConvAutoencoder on normal (non-planet) light curves only.

    Parameters:
    model : nn.Module
        Instantiated ConvAutoencoder.
    normal_loader : DataLoader
        DataLoader yielding (X, X) pairs of normal stars.
    n_epochs : int
    lr : float
    device : str

    Returns:
    list of float
        Per-epoch MSE training losses.
    """
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    losses = []
    for epoch in range(n_epochs):
        model.train()
        total_loss = 0.0
        for xb, _ in normal_loader:
            xb = xb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), xb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        epoch_loss = total_loss / len(normal_loader)
        losses.append(epoch_loss)
        print(f"Epoch {epoch + 1}/{n_epochs}  Loss: {epoch_loss:.6f}")

    return losses


def compute_reconstruction_errors(
    model: nn.Module,
    loader: DataLoader,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute per-sample mean squared reconstruction error.

    Parameters:
    model : nn.Module
        Trained ConvAutoencoder.
    loader : DataLoader
    device : str

    Returns:
    (errors, labels)
        errors : np.ndarray, shape (n_samples,) – MSE per star
        labels : np.ndarray, shape (n_samples,) – ground-truth labels
    """
    model.eval().to(device)
    errors, labels = [], []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            recon = model(xb)
            mse = ((recon - xb) ** 2).mean(dim=[1, 2]).cpu().numpy()
            errors.extend(mse)
            labels.extend(yb.numpy())

    return np.array(errors), np.array(labels)
