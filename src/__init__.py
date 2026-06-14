"""
Modules:

preprocessing : signal normalization and smoothing
features      : FFT and statistical feature extraction
models        : PyTorch CNN and autoencoder architectures
train         : training loops and evaluation helpers
"""

from .preprocessing import normalize_signal, smooth_signal, preprocess_signal, normalize_dataset
from .features import extract_fft_features, extract_time_features, build_feature_matrix
from .models import ExoplanetCNN, ConvAutoencoder
from .train import (
    make_loaders,
    train_cnn,
    evaluate_cnn,
    train_autoencoder,
    compute_reconstruction_errors,
)

__all__ = [
    "normalize_signal",
    "smooth_signal",
    "preprocess_signal",
    "normalize_dataset",
    "extract_fft_features",
    "extract_time_features",
    "build_feature_matrix",
    "ExoplanetCNN",
    "ConvAutoencoder",
    "make_loaders",
    "train_cnn",
    "evaluate_cnn",
    "train_autoencoder",
    "compute_reconstruction_errors",
]
