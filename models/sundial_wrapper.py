"""Wrapper for Sundial (128M) probabilistic time series foundation model."""

import numpy as np
import torch
from transformers import AutoModelForCausalLM
from .base_wrapper import BaseModelWrapper


class SundialWrapper(BaseModelWrapper):
    """Wrapper for Sundial-128M.

    Sundial generates multiple stochastic forecast trajectories and aggregates
    them via the sample median for point forecasting:
    - Max context length: 2880
    - Patch length: 16
    """

    def __init__(self, model_path: str, device: str = "cuda", num_samples: int = 20):
        super().__init__(model_path, device)
        self.num_samples = num_samples

    def load_model(self) -> None:
        """Load Sundial weights via Hugging Face Transformers."""
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            trust_remote_code=True,
        )
        self.model = self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict(self, input_seq: np.ndarray, pred_len: int) -> np.ndarray:
        """Sample ``num_samples`` trajectories and return their median."""
        input_seq = self._ensure_2d(input_seq)
        seqs = self._to_tensor(input_seq)

        # Sundial returns shape (batch_size, num_samples, pred_len)
        output = self.model.generate(
            seqs,
            max_new_tokens=pred_len,
            num_samples=self.num_samples,
        )
        predictions = torch.median(output, dim=1).values
        return self._to_numpy(predictions)
