"""Textual broadcast UI for a ChessLM match runner."""

from typing import cast

from rich.style import Style
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.timer import Timer
from textual.widgets import Button, Label, Static
from textual.worker import Worker, WorkerState

from pawnstorm_harness.match import MatchRunner, MoveChoice
from pawnstorm_harness.tui.widgets import ChessBoard, EvaluationBar

_CYAN = "#32d5e2"
_AMBER = "#f0aa3c"


class BroadcastApp(App[bool]):
    """Full-screen match viewer. True result requests another weight selection."""

    TITLE = "ChessLM Exhibition"
    CSS = """
    Screen { background: #0b1512; color: #eee8d8; layout: grid; grid-size: 1 3; grid-rows: 3 1fr 5; }
    #masthead { height: 3; background: #14231f; border-bottom: heavy #315047; padding: 0 2; align: center middle; }
    #mast-title { width: 1fr; color: #eee8d8; text-style: bold; }
    #edge-badge { width: auto; min-width: 16; padding: 0 2; text-align: center; text-style: bold; background: #167e65; color: #f8f1df; }
    #edge-badge.review { background: #713e67; }
    #main { height: 1fr; }
    #board-panel { width: 3fr; min-width: 56; background: #101d19; border-right: solid #315047; align: center middle; }
    #board-stage { width: 56; height: 18; align: center middle; }
    #evaluation-bar { width: 8; height: 17; margin-right: 1; }
    #board { width: 46; height: 18; }
    #desk { width: 2fr; min-width: 34; background: #111b18; padding: 0 1; }
    .section-title { height: 2; padding-top: 1; color: #8da098; text-style: bold; }
    #ledger-scroll { height: 1fr; scrollbar-color: #315047; }
    #ledger { height: auto; padding-right: 1; }
    #diagnostics { height: 13; border-top: solid #315047; padding-top: 1; text-wrap: nowrap; text-overflow: ellipsis; }
    #transport { height: 5; background: #14231f; border-top: heavy #315047; padding: 0 1; }
    #buttons { height: 3; align: center middle; }
    Button { min-width: 10; height: 3; margin-right: 1; border: none; background: #253a33; color: #eee8d8; }
    Button:hover { background: #315047; }
    Button:disabled { color: #64736d; background: #1b2924; }
    #advance { background: #176f78; }
    #autoplay.on { background: #167e65; }
    #quit { min-width: 8; }
    Screen.compact Button { width: 1fr; min-width: 8; margin-right: 0; }
    #match-status { height: 2; padding: 0 1; color: #b9c4bd; }
    #main.narrow { layout: horizontal; }
    #main.narrow #board-panel { width: 44; min-width: 44; height: 100%; border-right: solid #315047; }
    #main.narrow #board-stage { width: 44; height: 9; }
    #main.narrow #evaluation-bar { width: 6; height: 8; margin-right: 1; }
    #main.narrow #board { width: 36; height: 9; }
    #main.narrow #desk { width: 1fr; min-width: 0; height: 100%; }
    #main.narrow .section-title { height: 1; padding-top: 0; }
    #main.narrow #ledger-scroll { height: 1; }
    #main.narrow #diagnostics { height: 13; padding: 0; }
    """
    BINDINGS = [
        Binding("space", "advance", "Advance", show=False),
        Binding("right", "advance", "Advance", show=False),
        Binding("left", "review", "Review", show=False),
        Binding("end", "live", "Live", show=False),
        Binding("a", "toggle_autoplay", "Autoplay", show=False),
        Binding("r", "restart", "Restart", show=False),
        Binding("w", "change_weights", "Weights", show=False),
        Binding("q", "exit_app", "Quit", show=False),
    ]

    def __init__(self, runner: MatchRunner) -> None:
        super().__init__()
        self.runner = runner
        self.autoplay = False
        self.busy = False
        self.status = "Ready — Space/Right advances one ply"
        self._autoplay_timer: Timer | None = None
        self._active_worker: Worker[MoveChoice] | None = None
        self._pending_exit = False
        self._evaluation_bar = EvaluationBar()
        self._board_widget = ChessBoard(runner.settings.model_is_white)

    def compose(self) -> ComposeResult:
        with Horizontal(id="masthead"):
            yield Label("CHESS LM / EXHIBITION", id="mast-title")
            yield Label("LIVE EDGE", id="edge-badge")
        with Horizontal(id="main"):
            with Vertical(id="board-panel"):
                with Horizontal(id="board-stage"):
                    yield self._evaluation_bar
                    yield self._board_widget
            with Vertical(id="desk"):
                yield Label("MOVE LEDGER / COMPLETE TIMELINE", classes="section-title")
                with VerticalScroll(id="ledger-scroll"):
                    yield Static(id="ledger")
                yield Label("MODEL / MATCH DIAGNOSTICS", classes="section-title")
                yield Static(id="diagnostics")
        with Vertical(id="transport"):
            with Horizontal(id="buttons"):
                yield Button("◀ REVIEW", id="review")
                yield Button("ADVANCE ▶", id="advance")
                yield Button("END/LIVE", id="live")
                yield Button("A / AUTO", id="autoplay")
                yield Button("R / FRESH", id="restart")
                yield Button("W / LOAD", id="weights")
                yield Button("Q / QUIT", id="quit")
            yield Static(id="match-status")

    def on_mount(self) -> None:
        self._refresh_broadcast(scroll_ledger=True)
        self.call_after_refresh(self.query_one("#advance", Button).focus)

    def on_resize(self, event: events.Resize) -> None:
        compact = event.size.width < 92
        self.screen.set_class(compact, "compact")
        self.query_one("#main").set_class(compact, "narrow")
        self._board_widget.set_compact(compact)
        self._evaluation_bar.set_compact(compact)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        actions = {
            "review": self.action_review,
            "advance": self.action_advance,
            "live": self.action_live,
            "autoplay": self.action_toggle_autoplay,
            "restart": self.action_restart,
            "weights": self.action_change_weights,
            "quit": self.action_exit_app,
        }
        action = actions.get(event.button.id or "")
        if action is not None:
            action()

    def action_review(self) -> None:
        self._pause_autoplay()
        if self.busy:
            return
        if self.runner.session.previous():
            self.status = "Reviewing an earlier position; autoplay paused"
            self._refresh_broadcast(scroll_ledger=True)

    def action_live(self) -> None:
        if self.busy:
            return
        self.runner.session.jump_to_live()
        self.status = "Jumped to live edge; autoplay remains paused"
        self._refresh_broadcast(scroll_ledger=True)

    def action_toggle_autoplay(self) -> None:
        if self.runner.session.refresh_terminal_state():
            self._pause_autoplay()
            self.status = "Game is terminal"
            self._refresh_broadcast()
            return
        self.autoplay = not self.autoplay
        self._cancel_autoplay_timer()
        self.status = f"Autoplay {'enabled' if self.autoplay else 'paused'}"
        self._refresh_broadcast()
        self._schedule_autoplay()

    def action_advance(self) -> None:
        if self.busy:
            return
        self._cancel_autoplay_timer()
        session = self.runner.session
        if session.next():
            self.status = "Replayed known future ply"
            self._refresh_broadcast(scroll_ledger=True)
            self._schedule_autoplay()
            return
        if session.refresh_terminal_state():
            self._pause_autoplay()
            self.status = "Game is terminal"
            self._refresh_broadcast()
            return
        self.busy = True
        actor = (
            "ChessLM"
            if session.live_board().turn == self.runner.settings.model_is_white
            else "Stockfish"
        )
        self.status = f"{actor} selection + evaluation pending…"
        self._refresh_broadcast()
        self._active_worker = self.run_worker(
            self.runner.advance,
            name="calculate-move",
            thread=True,
            exclusive=True,
            exit_on_error=True,
        )

    def action_restart(self) -> None:
        if self.busy:
            return
        self._pause_autoplay()
        self.runner.restart()
        self.status = "Fresh game; same weights and settings"
        self._refresh_broadcast(scroll_ledger=True)

    def action_change_weights(self) -> None:
        if self.busy:
            return
        self._pause_autoplay()
        self.exit(True)

    def action_exit_app(self) -> None:
        self._pause_autoplay()
        if self.busy:
            self._pending_exit = True
            self.status = "Quit requested — waiting for active move…"
            self._refresh_broadcast()
            return
        self.exit(False)

    def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        if (
            event.worker is not self._active_worker
            or event.state is not WorkerState.SUCCESS
        ):
            return
        result = cast(MoveChoice, event.worker.result)
        self.runner.apply(result)
        self._active_worker = None
        self.busy = False
        self.status = (
            f"ChessLM chose {result.move.uci()} at vocabulary rank {result.decision.selected_rank}"
            if result.decision is not None
            else f"Stockfish played {result.move.uci()}"
        )
        if self.runner.session.is_terminal:
            self._pause_autoplay()
            self.status = "Game over"
        self._refresh_broadcast(scroll_ledger=True)
        if self._pending_exit:
            self.exit(False)
        else:
            self._schedule_autoplay()

    def _pause_autoplay(self) -> None:
        self.autoplay = False
        self._cancel_autoplay_timer()

    def _schedule_autoplay(self) -> None:
        if self.autoplay and not self.busy and not self.runner.session.is_terminal:
            self._cancel_autoplay_timer()
            self._autoplay_timer = self.set_timer(
                self.runner.settings.delay, self.action_advance
            )

    def _cancel_autoplay_timer(self) -> None:
        if self._autoplay_timer is not None:
            self._autoplay_timer.stop()
            self._autoplay_timer = None

    def _refresh_broadcast(self, *, scroll_ledger: bool = False) -> None:
        session = self.runner.session
        self._board_widget.show_position(session.board_at_cursor(), session.viewed_move)
        self._evaluation_bar.show_evaluation(
            session.viewed_evaluation, pending=self.busy
        )
        badge = self.query_one("#edge-badge", Label)
        if session.at_live_edge:
            badge.update("LIVE EDGE")
            badge.remove_class("review")
        else:
            badge.update(f"REVIEW -{session.live_ply - session.cursor}")
            badge.add_class("review")
        self.query_one("#ledger", Static).update(self._ledger_text())
        self.query_one("#diagnostics", Static).update(self._diagnostic_text())
        self.query_one("#match-status", Static).update(
            f"PLY {session.cursor}/{session.live_ply}  •  {self.status}"
        )
        autoplay = self.query_one("#autoplay", Button)
        autoplay.set_class(self.autoplay, "on")
        autoplay.label = "A / PAUSE" if self.autoplay else "A / AUTO"
        for button_id in ("review", "advance", "live", "restart", "weights"):
            self.query_one(f"#{button_id}", Button).disabled = self.busy
        self.query_one("#quit", Button).disabled = self._pending_exit
        if scroll_ledger:
            self.call_after_refresh(self._scroll_ledger_to_cursor)

    def _scroll_ledger_to_cursor(self) -> None:
        scroll = self.query_one("#ledger-scroll", VerticalScroll)
        selected_row = max(0, self.runner.session.cursor - 1)
        scroll.scroll_to(
            y=max(0, selected_row - scroll.size.height // 2), animate=False
        )

    def _ledger_text(self) -> Text:
        output = Text()
        if not self.runner.session.moves:
            return Text("  Initial position", style="italic #71877b")
        for record in self.runner.session.moves:
            selected = record.ply == self.runner.session.cursor
            marker = "▶" if selected else " "
            move_number = (record.ply + 1) // 2
            side = f"{move_number}." if record.ply % 2 else f"{move_number}…"
            actor = "CHESSLM" if record.actor == "model" else "STOCKFISH"
            color = _CYAN if record.actor == "model" else _AMBER
            line_style = Style(bgcolor="#22342e") if selected else Style()
            output.append(f"{marker} {side:<4} {record.san:<8} ", style=line_style)
            output.append(f"{actor:<9}", style=Style(color=color, bold=True))
            output.append(f" {record.uci}\n", style=line_style)
        return output

    def _diagnostic_text(self) -> Text:
        session = self.runner.session
        board = session.board_at_cursor()
        turn = (
            "ChessLM"
            if board.turn == self.runner.settings.model_is_white
            else "Stockfish"
        )
        model_side = self.runner.settings.model_color.upper()
        engine_side = "BLACK" if model_side == "WHITE" else "WHITE"
        output = Text(overflow="ellipsis", no_wrap=True)
        output.append("CHESSLM   ", style=f"bold {_CYAN}")
        output.append(
            f"{model_side} / {self.runner.weights_path.name} / {self.runner.device_label}\n"
        )
        output.append("STOCKFISH ", style=f"bold {_AMBER}")
        output.append(
            f"{engine_side} / {compact_count(self.runner.settings.nodes)} play nodes\n"
        )
        output.append(
            f"POSITION  {session.cursor}/{session.live_ply} / {turn} to move\n"
        )
        evaluation = session.viewed_evaluation
        output.append("EVAL      ", style="bold #8da098")
        output.append(
            "PENDING"
            if self.busy
            else evaluation.label
            if evaluation
            else "unavailable"
        )
        output.append(f" / {compact_count(self.runner.settings.eval_nodes)} nodes\n")
        decision = session.viewed_decision
        if decision is None:
            output.append("MODEL     no decision at/before this position\n")
        else:
            output.append(
                f"REJECTED  {decision.rejected_this_move} this / {decision.rejected_total} game"
            )
            if decision.highest_rejected is not None:
                rejected = decision.highest_rejected
                output.append(f" / {rejected.token}: {rejected.reason}")
            output.append("\n")
            for index, candidate in enumerate(decision.candidates, start=1):
                output.append(
                    f"TOP {index:<2}   {candidate.san:<8} [{candidate.uci}] {candidate.probability:.2%}\n"
                )
        output.append(
            f"RESULT    {session.result or 'in progress'} / {session.reason or '—'}"
        )
        return output


def compact_count(value: int) -> str:
    """Format large counters without wrapping diagnostics."""

    grouped = f"{value:,}"
    if len(grouped) <= 9:
        return grouped
    digits = str(value)
    mantissa = f"{digits[0]}.{digits[1:3]}".rstrip("0").rstrip(".")
    return f"{mantissa}e+{len(digits) - 1}"
