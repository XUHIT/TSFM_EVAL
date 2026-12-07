"""Point forecasting evaluation metrics."""

import numpy as np


def compute_rmse(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Compute Root Mean Squared Error (RMSE), rounded to 6 decimal places.

    Args:
        predictions: Forecast array of shape ``(N, pred_len)`` or ``(N,)``.
        targets: Ground-truth array with the same shape as ``predictions``.

    Returns:
        RMSE rounded to 6 decimal places.
    """
    mse = np.mean((predictions - targets) ** 2)
    rmse = np.sqrt(mse)
    return round(float(rmse), 6)


def compute_mae(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Compute Mean Absolute Error (MAE), rounded to 6 decimal places.

    Args:
        predictions: Forecast array of shape ``(N, pred_len)`` or ``(N,)``.
        targets: Ground-truth array with the same shape as ``predictions``.

    Returns:
        MAE rounded to 6 decimal places.
    """
    mae = np.mean(np.abs(predictions - targets))
    return round(float(mae), 6)


def compute_metrics(predictions: np.ndarray, targets: np.ndarray) -> dict:
    """Compute standard point-forecasting metrics (RMSE and MAE).

    Args:
        predictions: Forecast values.
        targets: Ground-truth values.

    Returns:
        Dictionary containing ``rmse`` and ``mae``.
    """
    return {
        "rmse": compute_rmse(predictions, targets),
        "mae": compute_mae(predictions, targets),
    }
