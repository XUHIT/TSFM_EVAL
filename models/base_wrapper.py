"""Abstract base interface for Time Series Foundation Model wrappers."""

from abc import ABC, abstractmethod
import numpy as np
import torch


class BaseModelWrapper(ABC):
    """Abstract base class for zero-shot forecasting model wrappers.

    Subclasses must implement:
    - ``load_model()``: Load model weights onto ``self.device``.
    - ``predict(input_seq, pred_len)``: Return raw point forecasts without clipping.
    """

    def __init__(self, model_path: str, device: str = "cuda"):
        """Initialize wrapper configuration.

        Args:
            model_path: Local checkpoint path or Hugging Face repository ID.
            device: Target inference device (``'cuda'`` or ``'cpu'``).
        """
        self.model_path = model_path
        self.device = device
        self.model = None

    @abstractmethod
    def load_model(self) -> None:
        """Load pretrained weights onto the target device."""

    @abstractmethod
    def predict(self, input_seq: np.ndarray, pred_len: int) -> np.ndarray:
        """Generate zero-shot point forecasts.

        Args:
            input_seq: Input history array of shape ``(batch_size, seq_len)`` or
                ``(batch_size, seq_len, 1)``.
            pred_len: Number of future steps to forecast.

        Returns:
            Forecast array of shape ``(batch_size, pred_len)`` without clipping.
        """

    def _ensure_2d(self, input_seq: np.ndarray) -> np.ndarray:
        """Ensure input array has shape ``(batch_size, seq_len)``."""
        if input_seq.ndim == 3:
            return input_seq.squeeze(-1)
        return input_seq

    def _to_tensor(self, arr: np.ndarray) -> torch.Tensor:
        """Convert a NumPy array to a float32 PyTorch tensor on ``self.device``."""
        return torch.from_numpy(arr).float().to(self.device)

    def _to_numpy(self, tensor: torch.Tensor) -> np.ndarray:
        """Convert a PyTorch tensor to a CPU NumPy array."""
        return tensor.detach().cpu().numpy()
