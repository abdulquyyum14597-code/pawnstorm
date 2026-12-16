"""Explicit factories between schedule artifact schemas and runtime policies."""

from pawnstorm.checkpoint.artifact.schema import (
    LinearWarmupDecaySchema,
    ScheduleSchema,
)
from pawnstorm.checkpoint.errors import ArtifactError
from pawnstorm.policy import LearningRateSchedule, LinearWarmupDecay


def encode_schedule(schedule: LearningRateSchedule) -> dict[str, str | int | float]:
    """Encode a supported schedule without widening the runtime interface."""

    if isinstance(schedule, LinearWarmupDecay):
        return _encode_linear_warmup_decay(schedule)
    raise ValueError("the version-one schedule codec supports only LinearWarmupDecay")


def decode_schedule(schedule: ScheduleSchema) -> LearningRateSchedule:
    """Dispatch a validated artifact payload to its runtime schedule factory."""

    match schedule:
        case LinearWarmupDecaySchema():
            return _decode_linear_warmup_decay(schedule)


def _encode_linear_warmup_decay(
    schedule: LinearWarmupDecay,
) -> dict[str, str | int | float]:
    return {
        "kind": "linear_warmup_decay",
        "peak_learning_rate": schedule.peak_learning_rate,
        "warmup_updates": schedule.warmup_updates,
        "total_updates": schedule.total_updates,
    }


def _decode_linear_warmup_decay(
    schedule: LinearWarmupDecaySchema,
) -> LinearWarmupDecay:
    try:
        return LinearWarmupDecay(
            peak_learning_rate=schedule.peak_learning_rate,
            warmup_updates=schedule.warmup_updates,
            total_updates=schedule.total_updates,
        )
    except ValueError as error:
        raise ArtifactError(f"schedule is invalid: {error}") from error
