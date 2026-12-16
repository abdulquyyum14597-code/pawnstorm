import pytest

from pawnstorm.training import LearningRateSchedule, LinearWarmupDecay


def accepts_schedule(schedule: LearningRateSchedule) -> float:
    return schedule.learning_rate(0)


def test_linear_warmup_decay_has_explicit_boundary_values() -> None:
    schedule = LinearWarmupDecay(
        peak_learning_rate=1.0,
        warmup_updates=2,
        total_updates=6,
    )

    assert [schedule.learning_rate(step) for step in range(6)] == [
        0.5,
        1.0,
        1.0,
        0.75,
        0.5,
        0.25,
    ]
    assert accepts_schedule(schedule) == 0.5


def test_zero_warmup_starts_at_peak_and_last_update_stays_positive() -> None:
    schedule = LinearWarmupDecay(
        peak_learning_rate=0.3,
        warmup_updates=0,
        total_updates=3,
    )

    assert schedule.learning_rate(0) == pytest.approx(0.3)
    assert schedule.learning_rate(2) == pytest.approx(0.1)


@pytest.mark.parametrize("completed_updates", [-1, 3])
def test_schedule_rejects_updates_outside_resolved_horizon(
    completed_updates: int,
) -> None:
    schedule = LinearWarmupDecay(0.3, warmup_updates=0, total_updates=3)

    with pytest.raises(ValueError, match="completed_updates"):
        schedule.learning_rate(completed_updates)
