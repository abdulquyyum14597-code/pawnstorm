from pawnstorm.dataset import GameSplits, split_fingerprint
from pawnstorm.game import Game, GameResult


def game(game_id: str, *moves: str) -> Game:
    return Game(game_id=game_id, moves=moves, result=GameResult.DRAW)


def test_split_fingerprint_captures_ordered_content_and_membership() -> None:
    first = game("first", "e2e4", "e7e5")
    second = game("second", "d2d4")
    baseline = GameSplits(train=(first, second), validation=(), test=())

    reordered = GameSplits(train=(second, first), validation=(), test=())
    changed_move = GameSplits(
        train=(game("first", "e2e4", "c7c5"), second),
        validation=(),
        test=(),
    )
    changed_membership = GameSplits(train=(first,), validation=(second,), test=())

    assert split_fingerprint(baseline) == split_fingerprint(baseline)
    assert len(split_fingerprint(baseline)) == 64
    assert split_fingerprint(reordered) != split_fingerprint(baseline)
    assert split_fingerprint(changed_move) != split_fingerprint(baseline)
    assert split_fingerprint(changed_membership) != split_fingerprint(baseline)
