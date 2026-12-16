"""Textual startup picker for portable weight artifacts."""

from pathlib import Path

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.widgets import Footer, Label, ListItem, ListView

from pawnstorm_harness.weights import WeightArtifact


class WeightItem(ListItem):
    """A selectable artifact row carrying its resolved path."""

    def __init__(self, artifact: WeightArtifact) -> None:
        super().__init__(
            Label(
                f"{artifact.relative_path}  ·  {artifact.size_label}  ·  "
                f"{artifact.modified_label}"
            )
        )
        self.artifact = artifact


class WeightsPickerApp(App[Path | None]):
    """Select one artifact without loading any artifact metadata into Torch."""

    TITLE = "ChessLM Harness — Select Weights"
    CSS = """
    Screen { background: #0b1512; color: #eee8d8; align: center middle; }
    #picker { width: 90%; max-width: 110; height: 80%; }
    #title { height: 3; text-style: bold; color: #32d5e2; }
    #hint { height: 2; color: #8da098; }
    ListView { height: 1fr; border: solid #315047; background: #111b18; }
    ListItem { padding: 0 1; }
    ListItem.--highlight { background: #176f78; color: #f8f1df; }
    #empty { padding: 1; color: #f0aa3c; }
    """
    BINDINGS = [Binding("q", "exit_app", "Quit", show=True)]

    def __init__(self, artifacts: tuple[WeightArtifact, ...]) -> None:
        super().__init__()
        self._artifacts = artifacts

    def compose(self) -> ComposeResult:
        with Vertical(id="picker"):
            yield Label("SELECT CHESSLM WEIGHTS", id="title")
            yield Label("Newest first · Enter selects · Q quits", id="hint")
            if self._artifacts:
                yield ListView(
                    *(WeightItem(artifact) for artifact in self._artifacts),
                    id="weights",
                )
            else:
                yield Label("No data/**/*.weights.pt artifacts found.", id="empty")
            yield Footer()

    def on_mount(self) -> None:
        if self._artifacts:
            self.query_one("#weights", ListView).focus()

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if isinstance(event.item, WeightItem):
            self.exit(event.item.artifact.path)

    def action_exit_app(self) -> None:
        self.exit(None)
