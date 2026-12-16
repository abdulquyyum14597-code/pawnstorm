import asyncio
from datetime import UTC, datetime
from pathlib import Path

from pawnstorm_harness.tui import WeightsPickerApp
from pawnstorm_harness.weights import WeightArtifact


def test_picker_selects_focused_artifact() -> None:
    artifact = WeightArtifact(
        path=Path("/tmp/run/best.weights.pt"),
        relative_path=Path("run/best.weights.pt"),
        size=1024,
        modified_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    app = WeightsPickerApp((artifact,))

    async def select() -> None:
        async with app.run_test() as pilot:
            await pilot.press("enter")

    asyncio.run(select())

    assert app.return_value == artifact.path
