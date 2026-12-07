"""Wrapper for TimesFM-2.0 (500M) time series foundation model."""

import os
import numpy as np
from .base_wrapper import BaseModelWrapper


class TimesFM20Wrapper(BaseModelWrapper):
    """Wrapper for Google TimesFM-2.0-500M via the ``timesfm`` package."""

    def __init__(self, model_path: str, device: str = "cuda", pred_len: int = 16):
        super().__init__(model_path, device)
        self.pred_len = pred_len
        self.tfm = None

    def load_model(self) -> None:
        """Load TimesFM-2.0 from a local directory, checkpoint file, or HF repo ID."""
        import timesfm

        if os.path.isdir(self.model_path):
            ckpt_path = os.path.join(self.model_path, "torch_model.ckpt")
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
            checkpoint = timesfm.TimesFmCheckpoint(path=ckpt_path)
        elif os.path.isfile(self.model_path):
            checkpoint = timesfm.TimesFmCheckpoint(path=self.model_path)
        else:
            checkpoint = timesfm.TimesFmCheckpoint(huggingface_repo_id=self.model_path)

        self.tfm = timesfm.TimesFm(
            hparams=timesfm.TimesFmHparams(
                backend="gpu" if self.device == "cuda" else "cpu",
                per_core_batch_size=32,
                horizon_len=self.pred_len,
                input_patch_len=32,
                output_patch_len=128,
                num_layers=50,
                model_dims=1280,
                use_positional_embedding=False,
            ),
            checkpoint=checkpoint,
        )

    def predict(self, input_seq: np.ndarray, pred_len: int) -> np.ndarray:
        """Run zero-shot point forecasting with TimesFM-2.0."""
        input_seq = self._ensure_2d(input_seq)
        batch_size = input_seq.shape[0]
        input_list = [input_seq[i] for i in range(batch_size)]

        # freq=0 denotes high-frequency series (minute / hourly / daily)
        point_forecast, _ = self.tfm.forecast(
            inputs=input_list,
            freq=[0] * batch_size,
        )
        predictions = point_forecast[:, :pred_len]
        return predictions.astype(np.float32)
