"""
Signal preprocessing utilities for stellar light curve data.
Handles normalization and smoothing of flux time-series signals.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """
    Standardize a single 1-D flux signal to zero mean and unit variance.

    Parameters:
    signal : np.ndarray
        Raw flux values for one star.

    Returns:
    np.ndarray
        Normalized signal of the same length.
    """
    scaler = StandardScaler()
    return scaler.fit_transform(signal.reshape(-1, 1)).flatten()


def smooth_signal(signal: np.ndarray, window_size: int = 15) -> np.ndarray:
    """
    Apply a centered rolling-mean to reduce high-frequency noise.

    Parameters:
    signal : np.ndarray
        Input flux values (already normalized).
    window_size : int
        Number of time steps in the rolling window. Default 15.

    Returns:
    np.ndarray
        Smoothed signal; edge NaNs filled with 0.
    """
    smoothed = pd.Series(signal).rolling(window=window_size, center=True).mean()
    return smoothed.fillna(0).values


def preprocess_signal(signal: np.ndarray, window_size: int = 15) -> np.ndarray:
    """
    normalize then smooth.

    Parameters:
    signal : np.ndarray
        Raw 1-D flux array.
    window_size : int
        Rolling window size for smoothing. Default 15.

    Returns:
    np.ndarray
        Preprocessed signal.
    """
    signal = normalize_signal(signal)
    signal = smooth_signal(signal, window_size=window_size)
    return signal


def normalize_dataset(X: np.ndarray) -> np.ndarray:
    """
    Normalize each row (star) in a 2-D feature matrix independently.

    Parameters:
    X : np.ndarray, shape (n_stars, n_timesteps)
        Raw flux matrix.

    Returns:
    np.ndarray
        Row-wise normalized matrix of the same shape.
    """
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)
    return (X - mean) / (std + 1e-8)
