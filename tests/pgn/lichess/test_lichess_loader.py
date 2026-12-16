from pathlib import Path

import pytest
import zstandard

from pawnstorm.dataset import ChessDataset
from pawnstorm.game import Game, GameResult
from pawnstorm.pgn import LichessLoader
from pawnstorm.vocabulary import Vocabulary


def lichess_pgn(
    game_id: str,
    moves: str,
    *,
    header_overrides: dict[str, str] | None = None,
) -> str:
    headers = {
        "Event": "Rated Rapid game",
        "Site": f"https://lichess.org/{game_id}",
        "Result": "1-0",
        "WhiteElo": "1700",
        "BlackElo": "1700",
        "TimeControl": "600+0",
        "Termination": "Normal",
    }
    headers.update(header_overrides or {})
    header_text = "\n".join(f'[{name} "{value}"]' for name, value in headers.items())
    return f"{header_text}\n\n{moves}\n\n"


def write_zstandard_archive(tmp_path: Path, *games: str) -> Path:
    archive_path = tmp_path / "games.pgn.zst"
    archive_path.write_bytes(
        zstandard.ZstdCompressor().compress("".join(games).encode("utf-8"))
    )
    return archive_path


def test_loads_scholars_mate_as_a_source_neutral_game(tmp_path: Path) -> None:
    archive = write_zstandard_archive(
        tmp_path,
        lichess_pgn(
            "scholar1",
            "1. e4 e5 2. Bc4 Nc6 3. Qh5 Nf6 4. Qxf7# 1-0",
        ),
    )

    result = LichessLoader().load(archive)

    assert result.accepted_count == 1
    assert result.rejection_counts == {}
    assert result.games == (
        Game(
            game_id="scholar1",
            moves=(
                "e2e4",
                "e7e5",
                "f1c4",
                "b8c6",
                "d1h5",
                "g8f6",
                "h5f7",
            ),
            result=GameResult.WHITE_WIN,
        ),
    )


def test_loader_output_can_be_encoded_by_chess_dataset(tmp_path: Path) -> None:
    archive = write_zstandard_archive(
        tmp_path,
        lichess_pgn(
            "integration1",
            "1. e4 e5 2. Nf3 Nc6 0-1",
            header_overrides={"Result": "0-1"},
        ),
    )
    loaded = LichessLoader().load(archive)
    vocabulary = Vocabulary()

    input_ids, target_ids = ChessDataset(loaded.games, vocabulary)[0]

    assert vocabulary.decode(input_ids.tolist()) == [
        "<bos>",
        "e2e4",
        "e7e5",
        "g1f3",
        "b8c6",
        "<black_win>",
    ]
    assert vocabulary.decode(target_ids.tolist()) == [
        "e2e4",
        "e7e5",
        "g1f3",
        "b8c6",
        "<black_win>",
        "<eos>",
    ]


def test_rejects_games_outside_the_dataset_policy(tmp_path: Path) -> None:
    archive = write_zstandard_archive(
        tmp_path,
        lichess_pgn(
            "casual1",
            "1. e4 e5 2. Nf3 Nc6 1-0",
            header_overrides={"Event": "Casual Rapid game"},
        ),
        lichess_pgn(
            "variant1",
            "1. e4 e5 2. Nf3 Nc6 1-0",
            header_overrides={"Variant": "Chess960"},
        ),
        lichess_pgn(
            "rating1",
            "1. e4 e5 2. Nf3 Nc6 1-0",
            header_overrides={"BlackElo": "1599"},
        ),
        lichess_pgn(
            "fast1",
            "1. e4 e5 2. Nf3 Nc6 1-0",
            header_overrides={"TimeControl": "300+0"},
        ),
        lichess_pgn(
            "timeout1",
            "1. e4 e5 2. Nf3 Nc6 1-0",
            header_overrides={"Termination": "Time forfeit"},
        ),
        lichess_pgn(
            "unknownresult1",
            "1. e4 e5 2. Nf3 Nc6 *",
            header_overrides={"Result": "*"},
        ),
    )

    result = LichessLoader().load(archive)

    assert result.accepted_count == 0
    assert result.rejection_counts == {
        "non_standard": 1,
        "not_rated": 1,
        "rating_below_minimum": 1,
        "termination_not_normal": 1,
        "too_fast": 1,
        "unrecognized_result": 1,
    }


def test_applies_ply_and_complete_sequence_length_boundaries(tmp_path: Path) -> None:
    archive = write_zstandard_archive(
        tmp_path,
        lichess_pgn("short1", "1. e4 e5 2. Nf3 1-0"),
        lichess_pgn("boundary1", "1. e4 e5 2. Nf3 Nc6 1-0"),
    )

    default_result = LichessLoader().load(archive)
    length_limited_result = LichessLoader(maximum_sequence_length=6).load(archive)

    assert [game.game_id for game in default_result.games] == ["boundary1"]
    assert default_result.rejection_counts == {"too_short": 1}
    assert length_limited_result.accepted_count == 0
    assert length_limited_result.rejection_counts == {"too_long": 1, "too_short": 1}


def test_stops_after_the_accepted_game_limit(tmp_path: Path) -> None:
    archive = write_zstandard_archive(
        tmp_path,
        *(
            lichess_pgn(f"limit{index}", "1. e4 e5 2. Nf3 Nc6 1-0")
            for index in range(3)
        ),
    )

    result = LichessLoader().load(archive, limit=2)

    assert [game.game_id for game in result.games] == ["limit0", "limit1"]


def test_rejects_duplicate_game_ids(tmp_path: Path) -> None:
    archive = write_zstandard_archive(
        tmp_path,
        lichess_pgn("duplicate1", "1. e4 e5 2. Nf3 Nc6 1-0"),
        lichess_pgn("duplicate1", "1. d4 d5 2. Nf3 Nc6 1-0"),
    )

    result = LichessLoader().load(archive)

    assert [game.game_id for game in result.games] == ["duplicate1"]
    assert result.rejection_counts == {"duplicate_game_id": 1}


@pytest.mark.parametrize(
    ("result_header", "expected_result"),
    [
        ("1-0", GameResult.WHITE_WIN),
        ("0-1", GameResult.BLACK_WIN),
        ("1/2-1/2", GameResult.DRAW),
    ],
)
def test_maps_recognized_results_to_the_game_domain(
    tmp_path: Path, result_header: str, expected_result: GameResult
) -> None:
    archive = write_zstandard_archive(
        tmp_path,
        lichess_pgn(
            "result1",
            f"1. e4 e5 2. Nf3 Nc6 {result_header}",
            header_overrides={"Result": result_header},
        ),
    )

    result = LichessLoader().load(archive)

    assert result.games[0].result is expected_result
