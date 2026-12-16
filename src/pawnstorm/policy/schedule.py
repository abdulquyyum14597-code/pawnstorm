"""Minimal injectable learning-rate policy."""

import math
from dataclasses import dataclass
from typing import ClassVar, Protocol


class LearningRateSchedule(Protocol):
    """Expose a fixed update horizon and the next update's learning rate."""

    @property
    def total_updates(self) -> int: ...

    def learning_rate(self, completed_updates: int) -> float: ...


@dataclass(frozen=True)
class LinearWarmupDecay:
    """Linear warmup followed by decay across a fixed update horizon."""

    DEFAULT_PEAK_LEARNING_RATE: ClassVar[float] = 3e-4
    DEFAULT_WARMUP_UPDATES: ClassVar[int] = 0

    peak_learning_rate: float
    warmup_updates: int
    total_updates: int

    def __post_init__(self) -> None:
        if (
            type(self.peak_learning_rate) is not float
            or not math.isfinite(self.peak_learning_rate)
            or self.peak_learning_rate <= 0.0
        ):
            raise ValueError("peak_learning_rate must be a finite positive float")
        if type(self.total_updates) is not int or self.total_updates <= 0:
            raise ValueError("total_updates must be a positive integer")
        if (
            type(self.warmup_updates) is not int
            or not 0 <= self.warmup_updates < self.total_updates
        ):
            raise ValueError("warmup_updates must be an integer in [0, total_updates)")

    def learning_rate(self, completed_updates: int) -> float:
        """Return the rate for the update following ``completed_updates``."""

        if (
            type(completed_updates) is not int
            or not 0 <= completed_updates < self.total_updates
        ):
            raise ValueError(
                "completed_updates must be an integer in [0, total_updates)"
            )
        if completed_updates < self.warmup_updates:
            scale = (completed_updates + 1) / self.warmup_updates
        else:
            decay_updates = self.total_updates - self.warmup_updates
            remaining_updates = self.total_updates - completed_updates
            scale = remaining_updates / decay_updates
        return self.peak_learning_rate * scale
