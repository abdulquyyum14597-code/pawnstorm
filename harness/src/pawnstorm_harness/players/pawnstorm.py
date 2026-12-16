"""Portable-weight ChessLM inference and unmasked move selection."""

from pathlib import Path

import chess
import torch

from pawnstorm.checkpoint import load_portable_weights
from pawnstorm.model import ChessLM
from pawnstorm.vocabulary import Vocabulary
from pawnstorm_harness.match import DecisionTrace, MoveCandidate, RejectedToken


class ChessLMPlayer:
    """Loaded ChessLM policy for deterministic highest-ranked legal selection."""

    def __init__(
        self,
        model: ChessLM,
        vocabulary: Vocabulary,
        device: torch.device,
    ) -> None:
        self._model = model
        self._vocabulary = vocabulary
        self._device = device

    @classmethod
    def load(cls, path: Path, device: torch.device) -> "ChessLMPlayer":
        vocabulary = Vocabulary()
        model = load_portable_weights(path, vocabulary, device)
        return cls(model, vocabulary, device)

    @property
    def device_label(self) -> str:
        return str(self._device)

    def choose(
        self, board: chess.Board, move_history: tuple[str, ...]
    ) -> tuple[chess.Move, DecisionTrace]:
        history = ("<bos>", *move_history)
        if len(history) > self._model.spec.max_context_length:
            raise RuntimeError("ChessLM context exhausted")
        input_ids = torch.tensor(
            [self._vocabulary.encode(history)],
            dtype=torch.long,
            device=self._device,
        )
        with torch.no_grad():
            logits = self._model(input_ids)[0, -1]
        return select_legal_move(board, self._vocabulary, logits)


def select_legal_move(
    board: chess.Board, vocabulary: Vocabulary, logits: torch.Tensor
) -> tuple[chess.Move, DecisionTrace]:
    """Rank the full distribution and choose the first legal UCI token."""

    if logits.ndim != 1 or logits.shape[0] != len(vocabulary):
        raise ValueError("logits must have shape (vocabulary_size,)")
    probabilities = torch.softmax(logits.float(), dim=0)
    ranked_ids = torch.argsort(logits, descending=True).tolist()
    ranked_tokens = vocabulary.decode(ranked_ids)
    candidates: list[MoveCandidate] = []
    selected: chess.Move | None = None
    selected_rank = 0
    rejected: list[RejectedToken] = []

    for rank, (token_id, token) in enumerate(
        zip(ranked_ids, ranked_tokens, strict=True), start=1
    ):
        probability = float(probabilities[token_id].item())
        reason: str | None = None
        if token.startswith("<"):
            reason = "special/result token"
        else:
            try:
                move = chess.Move.from_uci(token)
            except ValueError:
                reason = "not a UCI move"
            else:
                if move not in board.legal_moves:
                    reason = "illegal move"
                else:
                    candidates.append(
                        MoveCandidate(
                            uci=token, san=board.san(move), probability=probability
                        )
                    )
                    if selected is None:
                        selected = move
                        selected_rank = rank
        if selected is None and reason is not None:
            rejected.append(
                RejectedToken(token=token, probability=probability, reason=reason)
            )
        if selected is not None and len(candidates) == 5:
            break

    if selected is None:
        raise RuntimeError("no legal move token exists in the vocabulary")
    return selected, DecisionTrace(
        candidates=tuple(candidates),
        selected_rank=selected_rank,
        rejected_this_move=len(rejected),
        highest_rejected=rejected[0] if rejected else None,
    )
