import chess
import torch
from pawnstorm_harness.players import select_legal_move

from pawnstorm.vocabulary import Vocabulary


def test_selection_rejects_unmasked_tokens_and_reports_top_five() -> None:
    vocabulary = Vocabulary()
    logits = torch.full((len(vocabulary),), -100.0)
    ranked = ["<bos>", "e2e5", "e2e4", "d2d4", "g1f3", "c2c4", "b1c3"]
    for score, token in zip(range(20, 13, -1), ranked, strict=True):
        logits[vocabulary.encode([token])[0]] = float(score)

    move, trace = select_legal_move(chess.Board(), vocabulary, logits)

    assert move == chess.Move.from_uci("e2e4")
    assert trace.selected_rank == 3
    assert trace.rejected_this_move == 2
    assert trace.highest_rejected is not None
    assert trace.highest_rejected.token == "<bos>"
    assert trace.highest_rejected.reason == "special/result token"
    assert [candidate.uci for candidate in trace.candidates] == ranked[2:7]
    assert sum(candidate.probability for candidate in trace.candidates) < 1
