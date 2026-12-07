"""Model wrapper registry for time series foundation models."""

from .base_wrapper import BaseModelWrapper

__all__ = ["BaseModelWrapper", "get_model_wrapper"]


def get_model_wrapper(model_name: str):
    """Lazily import and return the wrapper class for ``model_name``."""
    if model_name == "timer":
        from .timer_wrapper import TimerWrapper
        return TimerWrapper
    if model_name == "sundial":
        from .sundial_wrapper import SundialWrapper
        return SundialWrapper
    if model_name == "timemoe":
        from .timemoe_wrapper import TimeMoEWrapper
        return TimeMoEWrapper
    if model_name == "chronos2":
        from .chronos2_wrapper import Chronos2Wrapper
        return Chronos2Wrapper
    if model_name == "timesfm20":
        from .timesfm20_wrapper import TimesFM20Wrapper
        return TimesFM20Wrapper
    raise ValueError(
        f"Unknown model: '{model_name}'. "
        "Supported models: ['timer', 'sundial', 'timemoe', 'chronos2', 'timesfm20']"
    )
