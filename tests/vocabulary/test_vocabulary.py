import pytest

from pawnstorm.vocabulary import Vocabulary

SPECIAL_TOKENS = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<white_win>",
    "<black_win>",
    "<draw>",
]


def test_representative_tokens_encode_and_decode() -> None:
    vocabulary = Vocabulary()
    tokens = [*SPECIAL_TOKENS, "e2e4", "e7e5", "a7b8q"]

    ids = vocabulary.encode(tokens)

    assert len(set(ids)) == len(tokens)
    assert vocabulary.decode(ids) == tokens


def test_same_square_move_is_unknown() -> None:
    vocabulary = Vocabulary()

    with pytest.raises(KeyError, match="a1a1"):
        vocabulary.encode(["a1a1"])


@pytest.mark.parametrize("castling_move", ["e1g1", "e1c1", "e8g8", "e8c8"])
def test_castling_moves_exist(castling_move: str) -> None:
    vocabulary = Vocabulary()

    token_id = vocabulary.encode([castling_move])[0]

    assert vocabulary.decode([token_id]) == [castling_move]


def test_vocabulary_has_exact_expected_size() -> None:
    assert len(Vocabulary()) == 4_214


def test_unknown_token_fails_clearly() -> None:
    vocabulary = Vocabulary()

    with pytest.raises(KeyError, match="not-a-chess-token"):
        vocabulary.encode(["not-a-chess-token"])


@pytest.mark.parametrize("invalid_id", [-1, 4_214])
def test_invalid_id_fails_clearly(invalid_id: int) -> None:
    vocabulary = Vocabulary()

    with pytest.raises(IndexError, match=str(invalid_id)):
        vocabulary.decode([invalid_id])
