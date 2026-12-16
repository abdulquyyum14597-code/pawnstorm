"""Canonical semantic identity for ordered game splits."""

from hashlib import sha256

from pawnstorm.dataset.split import GameSplits

_FINGERPRINT_VERSION = "pawnstorm-splits-v1"


def split_fingerprint(splits: GameSplits) -> str:
    """Hash split membership and ordered semantic game content."""

    digest = sha256()

    def add(value: str) -> None:
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, byteorder="big"))
        digest.update(encoded)

    add(_FINGERPRINT_VERSION)
    for split_name, games in (
        ("train", splits.train),
        ("validation", splits.validation),
        ("test", splits.test),
    ):
        add(split_name)
        add(str(len(games)))
        for game in games:
            add(game.game_id)
            add(game.result.value)
            add(str(len(game.moves)))
            for move in game.moves:
                add(move)
    return digest.hexdigest()
