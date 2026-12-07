"""Wrapper for Chronos-2 (120M) probabilistic time series foundation model."""

import numpy as np
import torch
from .base_wrapper import BaseModelWrapper


class Chronos2Wrapper(BaseModelWrapper):
    """Wrapper for Chronos-2 via ``chronos-forecasting`` ``Chronos2Pipeline``."""

    def __init__(self, model_path: str, device: str = "cuda"):
        super().__init__(model_path, device)
        self.pipeline = None

    def load_model(self) -> None:
        """Load pretrained Chronos-2 pipeline onto ``self.device``."""
        from chronos import Chronos2Pipeline

        self.pipeline = Chronos2Pipeline.from_pretrained(
            self.model_path,
            device_map=self.device,
        )

    @torch.no_grad()
    def predict(self, input_seq: np.ndarray, pred_len: int) -> np.ndarray:
        """Run zero-shot forecasting with Chronos-2."""
        input_seq = self._ensure_2d(input_seq)
        batch_size = input_seq.shape[0]
        context_list = [input_seq[i] for i in range(batch_size)]

        # Returns a list of tensors of shape (n_variates, n_outputs, pred_len)
        forecast_list = self.pipeline.predict(
            inputs=context_list,
            prediction_length=pred_len,
        )

        # Extract the primary point forecast (index 0 along output dimension)
        predictions = [forecast[0, 0, :] for forecast in forecast_list]
        stacked = torch.stack(predictions, dim=0)
        return self._to_numpy(stacked)
