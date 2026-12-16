"""Token-to-ID mapping for the bundled chess move vocabulary."""

from collections.abc import Iterable
from hashlib import sha256
from importlib.resources import files


class Vocabulary:
    """Encode and decode tokens from the bundled vocabulary file."""

    def __init__(self) -> None:
        vocabulary_file = files("pawnstorm.vocabulary").joinpath("tokens.txt")
        tokens = []

        for line in vocabulary_file.read_text(encoding="utf-8").splitlines():
            token = line.strip()
            if token and not token.startswith("#"):
                tokens.append(token)

        self._tokens = tuple(tokens)
        self._token_to_id = {
            token: token_id for token_id, token in enumerate(self._tokens)
        }

        if len(self._token_to_id) != len(self._tokens):
            raise ValueError("Vocabulary contains duplicate tokens")

    def __len__(self) -> int:
        """Return the number of tokens in the vocabulary."""

        return len(self._tokens)

    @property
    def sha256(self) -> str:
        """Hash the ordered effective tokens using unambiguous length framing."""

        digest = sha256()
        for token in self._tokens:
            encoded = token.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, byteorder="big"))
            digest.update(encoded)
        return digest.hexdigest()

    def encode(self, tokens: Iterable[str]) -> list[int]:
        """Return IDs for tokens, raising ``KeyError`` for an unknown token."""

        return [self._token_to_id[token] for token in tokens]

    def decode(self, ids: Iterable[int]) -> list[str]:
        """Return tokens for IDs, raising ``IndexError`` for an invalid ID."""

        tokens = []
        for token_id in ids:
            if token_id < 0 or token_id >= len(self):
                raise IndexError(f"Vocabulary ID out of range: {token_id}")
            tokens.append(self._tokens[token_id])
        return tokens
