"""Validated immutable match records."""

from typing import Literal, Self

import chess
from pydantic import BaseModel, ConfigDict, Field, model_validator


class PositionEvaluation(BaseModel):
    """A White-relative engine score or terminal result."""

    model_config = ConfigDict(frozen=True)

    centipawns: int | None = None
    mate: int | None = None
    terminal: str | None = None
    winner: chess.Color | None = None

    @model_validator(mode="after")
    def validate_score_kind(self) -> Self:
        represented = sum(
            value is not None for value in (self.centipawns, self.mate, self.terminal)
        )
        if represented != 1:
            raise ValueError("evaluation must represent exactly one score kind")
        if self.terminal is None and self.winner is not None:
            raise ValueError("only terminal evaluations may have a winner")
        return self

    @property
    def label(self) -> str:
        if self.terminal is not None:
            return self.terminal
        if self.mate is not None:
            prefix = "−" if self.mate < 0 else ""
            return f"{prefix}M{abs(self.mate)}"
        assert self.centipawns is not None
        return f"{self.centipawns / 100:+.2f}".replace("-", "−")


class MoveCandidate(BaseModel):
    """One legal move and its raw full-vocabulary probability."""

    model_config = ConfigDict(frozen=True)

    uci: str
    san: str
    probability: float = Field(ge=0, le=1)


class RejectedToken(BaseModel):
    """The highest-probability unusable token before the selected move."""

    model_config = ConfigDict(frozen=True)

    token: str
    probability: float = Field(ge=0, le=1)
    reason: str


class DecisionTrace(BaseModel):
    """Auditable details from one unmasked ChessLM selection."""

    model_config = ConfigDict(frozen=True)

    candidates: tuple[MoveCandidate, ...]
    selected_rank: int = Field(gt=0)
    rejected_this_move: int = Field(ge=0)
    rejected_total: int = Field(default=0, ge=0)
    highest_rejected: RejectedToken | None = None


class MoveRecord(BaseModel):
    """One immutable move and the evaluation of its resulting position."""

    model_config = ConfigDict(frozen=True)

    ply: int = Field(gt=0)
    uci: str
    san: str
    actor: Literal["model", "engine"]
    evaluation: PositionEvaluation
    decision: DecisionTrace | None = None
