import pytest
from pydantic import TypeAdapter

from pawnstorm.checkpoint import ArtifactError
from pawnstorm.checkpoint.artifact import (
    ScheduleSchema,
    decode_schedule,
    encode_schedule,
)
from pawnstorm.policy import LinearWarmupDecay

_schedule_adapter = TypeAdapter(ScheduleSchema)


class _UnsupportedSchedule:
    @property
    def total_updates(self) -> int:
        return 4

    def learning_rate(self, completed_updates: int) -> float:
        return 0.1


def test_encode_decode_round_trip_preserves_the_schedule() -> None:
    schedule = LinearWarmupDecay(
        peak_learning_rate=3e-4, warmup_updates=1, total_updates=4
    )

    payload = encode_schedule(schedule)

    assert payload["kind"] == "linear_warmup_decay"
    assert decode_schedule(_schedule_adapter.validate_python(payload)) == schedule


def test_encode_rejects_an_unsupported_schedule() -> None:
    with pytest.raises(ValueError, match="supports only LinearWarmupDecay"):
        encode_schedule(_UnsupportedSchedule())


def test_decode_rejects_a_domain_invalid_payload() -> None:
    schema = _schedule_adapter.validate_python(
        {
            "kind": "linear_warmup_decay",
            "peak_learning_rate": 3e-4,
            "warmup_updates": 4,
            "total_updates": 4,
        }
    )

    with pytest.raises(ArtifactError, match="schedule is invalid"):
        decode_schedule(schema)
