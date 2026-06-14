"""
Feature engineering for stellar flux light curves.
Extracts frequency-domain (FFT) and time-domain statistical features
from preprocessed signals.
"""

import numpy as np
import pandas as pd
from scipy.fft import fft
from scipy.stats import skew, kurtosis

from .preprocessing import preprocess_signal


# Low-level feature extractors

def extract_fft_features(signal: np.ndarray) -> tuple:
    """
    Compute key frequency-domain features via FFT.

    Parameters: 
    signal : np.ndarray
        Preprocessed 1-D flux signal (NaN-free).

    Returns: 
    tuple of (max_magnitude, max_index, peak_ratio)
        max_magnitude : float  – dominant spectral power
        max_index     : int    – frequency bin of the dominant peak
        peak_ratio    : float  – ratio of peak power to mean power
    """
    fft_vals = fft(signal)
    magnitude = np.abs(fft_vals)
    magnitude[0] = 0  # ignore DC component

    max_magnitude = float(np.max(magnitude))
    max_index = int(np.argmax(magnitude))
    mean_magnitude = float(np.mean(magnitude))
    peak_ratio = max_magnitude / (mean_magnitude + 1e-8)

    return max_magnitude, max_index, peak_ratio


def extract_time_features(signal: np.ndarray) -> list:
    """
    Compute basic statistical (time-domain) features.

    Parameters: 
    signal : np.ndarray
        Preprocessed 1-D flux signal.

    Returns: 
    list of float
        [mean, std, skewness, kurtosis, min, max]
    """
    return [
        float(np.mean(signal)),
        float(np.std(signal)),
        float(skew(signal)),
        float(kurtosis(signal)),
        float(np.min(signal)),
        float(np.max(signal)),
    ]


# Row-level pipeline

def extract_features_from_row(row: pd.Series) -> pd.Series:
    """
    Full feature extraction pipeline for a single star row.
    Expects the row to have a 'LABEL' column followed by flux values.

    Parameters: 
    row : pd.Series
        A single row from the raw CSV (label + flux columns).

    Returns: 
    pd.Series
        Named series with 9 features:
        max_mag, max_idx, peak_ratio, mean, std, skew, kurtosis,
        min_val, max_val.
    """
    signal = row.values[1:].astype(float)  # drop LABEL column
    signal = preprocess_signal(signal)

    fft_feats = extract_fft_features(signal)
    time_feats = extract_time_features(signal)

    return pd.Series(
        list(fft_feats) + time_feats,
        index=["max_mag", "max_idx", "peak_ratio",
               "mean", "std", "skew", "kurtosis", "min_val", "max_val"],
    )


# Dataset-level builder

def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply feature extraction across all rows of the raw dataset.

    Parameters:
    df : pd.DataFrame
        Raw CSV loaded as a DataFrame with a 'LABEL' column.

    Returns:
    pd.DataFrame
        Feature matrix with columns:
        max_mag, max_idx, peak_ratio, mean, std, skew, kurtosis,
        min_val, max_val, label
        where label = 1 (exoplanet) or 0 (no exoplanet).
    """
    feature_df = df.apply(extract_features_from_row, axis=1)
    feature_df["label"] = df["LABEL"].apply(lambda x: 1 if x == 2 else 0)
    return feature_df
