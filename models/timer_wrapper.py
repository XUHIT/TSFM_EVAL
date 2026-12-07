"""Wrapper for Timer (84M) deterministic time series foundation model."""

import numpy as np
import torch
from transformers import AutoModelForCausalLM
from .base_wrapper import BaseModelWrapper


class TimerWrapper(BaseModelWrapper):
    """Wrapper for Timer-84M.

    Timer is a deterministic autoregressive foundation model:
    - Max context length: 2880
    - Patch length: 96
    """

    def __init__(self, model_path: str, device: str = "cuda"):
        super().__init__(model_path, device)

    def load_model(self) -> None:
        """Load Timer weights via Hugging Face Transformers."""
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            trust_remote_code=True,
        )
        self.model = self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict(self, input_seq: np.ndarray, pred_len: int) -> np.ndarray:
        """Run zero-shot point forecasting with Timer."""
        input_seq = self._ensure_2d(input_seq)
        seqs = self._to_tensor(input_seq)
        output = self.model.generate(seqs, max_new_tokens=pred_len)
        predictions = output[:, -pred_len:]
        return self._to_numpy(predictions)
