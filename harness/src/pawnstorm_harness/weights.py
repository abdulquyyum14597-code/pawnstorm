"""Weight artifact discovery for the startup picker."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class WeightArtifact:
    """Validation-free display metadata for one portable artifact."""

    path: Path
    relative_path: Path
    size: int
    modified_at: datetime

    @property
    def size_label(self) -> str:
        size = float(self.size)
        for suffix in ("B", "KiB", "MiB", "GiB"):
            if size < 1024 or suffix == "GiB":
                return (
                    f"{size:.0f} {suffix}" if suffix == "B" else f"{size:.1f} {suffix}"
                )
            size /= 1024
        raise AssertionError("unreachable")

    @property
    def modified_label(self) -> str:
        return self.modified_at.astimezone().strftime("%Y-%m-%d %H:%M")


def discover_weights(data_dir: Path) -> tuple[WeightArtifact, ...]:
    """Discover portable artifacts recursively, newest first, without loading them."""

    if not data_dir.is_dir():
        return ()
    artifacts = []
    for path in data_dir.rglob("*.weights.pt"):
        if not path.is_file():
            continue
        stat = path.stat()
        artifacts.append(
            WeightArtifact(
                path=path,
                relative_path=path.relative_to(data_dir),
                size=stat.st_size,
                modified_at=datetime.fromtimestamp(stat.st_mtime).astimezone(),
            )
        )
    return tuple(
        sorted(artifacts, key=lambda artifact: artifact.modified_at, reverse=True)
    )
