from __future__ import annotations

import contextlib
import functools
from typing import Callable, TypeVar

import torch
import torch.nn as nn

from src.recommenders.base import BaseRecommender

_F = TypeVar("_F", bound=Callable)


def recommender_has_rnn(recommender: BaseRecommender) -> bool:
    """True if ``recommender`` contains an RNN module (GRU/LSTM/vanilla RNN)."""
    return any(isinstance(m, nn.RNNBase) for m in recommender.modules())


def no_cudnn_rnn_backward(method: _F) -> _F:
    """cuDNN's fused RNN can't backward in eval mode, so disable it for RNN recommenders."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        cudnn_ctx = (
            torch.backends.cudnn.flags(enabled=False)
            if getattr(self, "_recommender_has_rnn", False)
            else contextlib.nullcontext()
        )
        with cudnn_ctx:
            return method(self, *args, **kwargs)

    return wrapper


__all__ = ["recommender_has_rnn", "no_cudnn_rnn_backward"]
