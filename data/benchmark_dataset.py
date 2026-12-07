"""Horizon-aligned univariate benchmark dataset for zero-shot TSFM evaluation.

Protocol highlights:
- Chronological 70% / 10% / 20% train / validation / test split.
- Horizon-aligned evaluation: for validation and test splits, the first forecast
  window starts right at the split boundary, so the number of evaluation windows
  depends only on ``pred_len`` (not ``seq_len``). This ensures fair comparisons
  across different context lengths over identical target timestamps.
- Expects pre-normalized univariate series (e.g., min-max scaled to [0, 1]).
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class PowerBenchmarkDataset(Dataset):
    """Univariate time-series dataset with context-length-invariant test alignment.

    Alignment logic:
    - The first test sample ends its input window at ``val_end`` and predicts
      ``[val_end, val_end + pred_len)``.
    - Number of test samples = ``num_test - pred_len + 1`` (independent of ``seq_len``).
    - Guarantees identical forecast targets when varying ``seq_len``.

    Args:
        root_path: Root directory containing dataset files.
        data_path: Dataset filename (``.csv`` or ``.npy``).
        flag: Split name, one of ``'train'``, ``'val'``, or ``'test'``.
        seq_len: Input lookback window length.
        pred_len: Forecast horizon length.
    """

    def __init__(
        self,
        root_path: str,
        data_path: str,
        flag: str = "test",
        seq_len: int = 480,
        pred_len: int = 16,
    ):
        self.seq_len = seq_len
        self.pred_len = pred_len

        assert flag in ["train", "val", "test"], f"Invalid split flag: {flag}"
        self.flag = flag
        self.set_type = {"train": 0, "val": 1, "test": 2}[flag]

        self.root_path = root_path
        self.data_path = data_path

        self._read_data()

    def _read_data(self) -> None:
        """Load univariate series and compute split boundaries."""
        dataset_file_path = os.path.join(self.root_path, self.data_path)

        if dataset_file_path.endswith(".csv"):
            df_raw = pd.read_csv(dataset_file_path)
            # Skip leading timestamp column if column 0 contains string timestamps
            if isinstance(df_raw[df_raw.columns[0]].iloc[0], str):
                data = df_raw[df_raw.columns[1]].values
            else:
                data = df_raw[df_raw.columns[0]].values
        elif dataset_file_path.endswith(".npy"):
            data = np.load(dataset_file_path)
            if data.ndim > 1:
                data = data[:, 0]
        else:
            raise ValueError(f"Unsupported dataset format: {dataset_file_path}")

        self.data = data.astype(np.float32).reshape(-1, 1)
        data_len = len(self.data)

        # Chronological 70% / 10% / 20% split
        self.num_train = int(data_len * 0.7)
        self.num_test = int(data_len * 0.2)
        self.num_val = data_len - self.num_train - self.num_test

        # Split boundaries
        self.train_end = self.num_train
        self.val_end = self.num_train + self.num_val

        # Window counts (val/test counts depend only on pred_len)
        if self.set_type == 0:  # train
            self.n_samples = self.num_train - self.seq_len - self.pred_len + 1
        elif self.set_type == 1:  # val
            if self.seq_len > self.train_end:
                raise ValueError(
                    f"seq_len ({self.seq_len}) exceeds train boundary ({self.train_end})."
                )
            self.n_samples = self.num_val - self.pred_len + 1
        else:  # test
            if self.seq_len > self.val_end:
                raise ValueError(
                    f"seq_len ({self.seq_len}) exceeds val boundary ({self.val_end})."
                )
            self.n_samples = self.num_test - self.pred_len + 1

        if self.n_samples <= 0:
            raise ValueError(
                f"Insufficient data length ({data_len}) for split='{self.flag}', "
                f"seq_len={self.seq_len}, pred_len={self.pred_len}."
            )

    def __getitem__(self, index: int):
        time_index = index

        if self.set_type == 0:  # train: standard sliding window
            s_begin = time_index
            s_end = s_begin + self.seq_len
            r_begin = s_end
            r_end = r_begin + self.pred_len
        elif self.set_type == 1:  # val: horizon-aligned window
            pred_start = self.train_end + time_index
            s_end = pred_start
            s_begin = s_end - self.seq_len
            r_begin = pred_start
            r_end = r_begin + self.pred_len
        else:  # test: horizon-aligned window
            pred_start = self.val_end + time_index
            s_end = pred_start
            s_begin = s_end - self.seq_len
            r_begin = pred_start
            r_end = r_begin + self.pred_len

        seq_x = torch.from_numpy(self.data[s_begin:s_end]).float()
        seq_y = torch.from_numpy(self.data[r_begin:r_end]).float()
        return seq_x, seq_y

    def __len__(self) -> int:
        return self.n_samples
