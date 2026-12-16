from pathlib import Path

from pawnstorm.pgn import PgnLoader


def write_pgn_file(tmp_path: Path, contents: str) -> Path:
    pgn_path = tmp_path / "games.pgn"
    pgn_path.write_text(contents, encoding="utf-8")
    return pgn_path


def test_loads_plain_pgn_without_lichess_policy(tmp_path: Path) -> None:
    pgn_path = write_pgn_file(
        tmp_path,
        """[Event "Local club game"]
[Site "Community center"]
[Result "1/2-1/2"]

1. d4 d5 2. c4 e6 1/2-1/2

""",
    )

    result = PgnLoader().load(pgn_path)

    assert result.malformed_count == 0
    assert result.games[0].headers["Event"] == "Local club game"
    assert result.games[0].moves == ("d2d4", "d7d5", "c2c4", "e7e6")


def test_converts_representative_special_moves_to_uci(tmp_path: Path) -> None:
    pgn_path = write_pgn_file(
        tmp_path,
        """[Result "1/2-1/2"]

1. e4 d5 2. Nf3 Nc6 3. Be2 Bf5 4. O-O Qd7 5. d3 O-O-O 1/2-1/2

[Result "1-0"]

1. e4 a6 2. e5 d5 3. exd6 1-0

[Result "1/2-1/2"]

1. a4 h5 2. a5 h4 3. a6 h3 4. axb7 hxg2 5. bxa8=Q gxh1=Q 1/2-1/2

""",
    )

    result = PgnLoader().load(pgn_path)

    assert "e1g1" in result.games[0].moves
    assert "e8c8" in result.games[0].moves
    assert "e5d6" in result.games[1].moves
    assert "b7a8q" in result.games[2].moves
    assert "g2h1q" in result.games[2].moves


def test_counts_malformed_games(tmp_path: Path) -> None:
    pgn_path = write_pgn_file(
        tmp_path,
        """[Result "1-0"]

1. e4 e5 2. e5 1-0

""",
    )

    result = PgnLoader().load(pgn_path)

    assert result.games == ()
    assert result.malformed_count == 1
