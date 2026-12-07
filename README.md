# TSFM Zero-Shot Evaluation

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A lightweight, unified zero-shot evaluation harness for **Time Series Foundation Models (TSFMs)** under a context-length-invariant forecasting protocol.

## Overview

Evaluating multiple Time Series Foundation Models consistently is often complicated by incompatible model APIs, conflicting `transformers` versions, and sliding-window test sets whose target timestamps shift whenever the lookback length (`seq_len`) changes.

`TSFM_EVAL` addresses this with:

- **Unified Wrapper Interface (`BaseModelWrapper`)**: Consistent `load_model()` and `predict()` abstraction across five mainstream TSFMs.
- **Horizon-Aligned 70/10/20 Evaluation**: Validation and test windows are anchored to fixed split boundaries so the evaluated target timestamps remain identical across all `seq_len` settings.
- **Dual-Environment Workflow**: Clean separation between `transformers==4.40.1` models (Timer, Sundial, Time-MoE) and `transformers>=4.41` models (Chronos-2, TimesFM-2.0).

## Supported Models

| Model | Key | Parameters | Forecast Type | Recommended Env |
| :--- | :--- | :---: | :--- | :---: |
| **Timer** | `timer` | 84M | Deterministic | `tsfm_thuml` |
| **Sundial** | `sundial` | 128M | Probabilistic (median of 20 samples) | `tsfm_thuml` |
| **Time-MoE** | `timemoe` | 200M | Deterministic | `tsfm_thuml` |
| **Chronos-2** | `chronos2` | 120M | Probabilistic | `tsfm_other` |
| **TimesFM-2.0** | `timesfm20` | 500M | Deterministic | `tsfm_other` |

## Project Structure

```text
TSFM_EVAL/
├── configs/
│   └── eval_config.yaml        # Dataset list, model paths, and sampling config
├── data/
│   └── benchmark_dataset.py    # Horizon-aligned univariate 70/10/20 dataset
├── metrics/
│   └── point_metrics.py        # RMSE and MAE computation
├── models/
│   ├── base_wrapper.py         # Abstract wrapper interface
│   ├── timer_wrapper.py        # Timer-84M wrapper
│   ├── sundial_wrapper.py      # Sundial-128M wrapper
│   ├── timemoe_wrapper.py      # Time-MoE-200M wrapper
│   ├── chronos2_wrapper.py     # Chronos-2 wrapper
│   └── timesfm20_wrapper.py    # TimesFM-2.0-500M wrapper
├── utils/
│   └── common.py               # YAML config loader and seed helper
├── run_eval.py                 # CLI evaluation entry point
└── requirements.txt
```

## Installation

Because different foundation models require incompatible versions of `transformers`, we recommend two lightweight environments:

```bash
# Environment 1: Timer, Sundial, Time-MoE
conda create -n tsfm_thuml python=3.10 -y
conda activate tsfm_thuml
pip install -r requirements.txt
pip install transformers==4.40.1

# Environment 2: Chronos-2, TimesFM-2.0
conda create -n tsfm_other python=3.10 -y
conda activate tsfm_other
pip install -r requirements.txt
pip install "transformers>=4.41" "chronos-forecasting>=2.0"
pip install git+https://github.com/google-research/timesfm.git
```

## Preparation

### 1. Model Checkpoints

Download pretrained checkpoints into `./checkpoints/` (or point `TSFM_MODEL_DIR` / `--model_base_path` to your checkpoint directory):

```text
checkpoints/
├── timer-base-84m/
├── sundial-base-128m/
├── TimeMoE-200M/
├── chronos-2-120m/
└── timesfm-2.0-500m-pytorch/
```

### 2. Datasets

Place univariate `.csv` or `.npy` files under `./Power/` (or pass `--data_root /path/to/data`).
- If column 0 of a CSV file is a timestamp string, column 1 is loaded automatically; otherwise column 0 is used.
- For pre-normalized `[0, 1]` power forecasting benchmarks, predictions are clipped to `[0, 1]` by default (pass `--no_clip` to disable clipping for general datasets).

## Quick Start

```bash
# Evaluate Timer on a single dataset
conda activate tsfm_thuml
python run_eval.py --model timer --dataset GEFC12_station_1_1h.csv

# Evaluate Sundial across all datasets configured in configs/eval_config.yaml
python run_eval.py --model sundial --dataset all --seq_len 480 --pred_len 16

# Evaluate Chronos-2 with a custom checkpoint root
conda activate tsfm_other
TSFM_MODEL_DIR=/path/to/checkpoints python run_eval.py --model chronos2 --dataset all
```

## CLI Reference

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--model` | `timer` | Model key (`timer`, `sundial`, `timemoe`, `chronos2`, `timesfm20`) or `all` |
| `--dataset` | `GEFC12_station_1_1h.csv` | Dataset filename or `all` |
| `--config` | `configs/eval_config.yaml` | Path to YAML configuration file |
| `--model_base_path` | `None` | Override checkpoint base directory (fallback: `TSFM_MODEL_DIR`, then config) |
| `--data_root` | `None` | Override dataset root directory |
| `--output` | `eval_results.txt` | Output file where results are appended |
| `--seq_len` | `480` | Input context length |
| `--pred_len` | `16` | Forecast horizon length |
| `--batch_size` | `32` | Inference batch size |
| `--device` | `cuda` | Inference device (`cuda` or `cpu`) |
| `--seed` | `42` | Random seed |
| `--no_clip` | `False` | Disable `[0, 1]` clipping before metric evaluation |

## Evaluation Protocol

- **Split Ratio**: Chronological **70% train / 10% validation / 20% test**.
- **Aligned Test Windows**: Test window `i` uses context ending at `val_end + i` to forecast `[val_end + i, val_end + i + pred_len)`, yielding `num_test - pred_len + 1` windows regardless of `seq_len`.
- **Metrics**: **RMSE** and **MAE**, reported to 6 decimal places and appended to `--output`:

```text
Model: timer        | Dataset: GEFC12_station_1_1h.csv        | seq_len: 480 | pred_len: 16 | RMSE: 0.187380 | MAE: 0.124670
```

## Acknowledgments

This evaluation harness wraps the official releases of:
- [Timer](https://github.com/thuml/Large-Time-Series-Model) & [Sundial](https://github.com/thuml/Sundial) (THUML)
- [Time-MoE](https://github.com/Time-MoE/Time-MoE)
- [Chronos](https://github.com/amazon-science/chronos-forecasting) (Amazon Science)
- [TimesFM](https://github.com/google-research/timesfm) (Google Research)

## License

Released under the [MIT License](LICENSE).
