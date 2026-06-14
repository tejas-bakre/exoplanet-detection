# Data

## Raw Data (`data/raw/`)

This project uses the **NASA Kepler Exoplanet dataset** from Kaggle.

### Required files

| File | Size | Description |
|---|---|---|
| `exoTrain.csv` | ~287 MB | 5,087 stars × 3,197 flux time steps (training set) |
| `exoTest.csv`  | ~57 MB  | 570 stars × 3,197 flux time steps (test set) |

`exoTest.csv` is included in this repository.  
`exoTrain.csv` must be downloaded separately due to its size.

### Download instructions

1. Go to: <https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data>
2. Download `exoTrain.csv` and place it in `data/raw/`.

### Label encoding

| Value | Meaning |
|---|---|
| `2` | Star confirmed to host at least one exoplanet |
| `1` | No detected exoplanet |

## Processed Data (`data/processed/`)

Intermediate files (feature matrices, normalized arrays) written during
notebook execution are saved here. This directory is empty on first clone.
