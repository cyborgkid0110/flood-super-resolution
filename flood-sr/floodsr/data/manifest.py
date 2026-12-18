from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Self

import yaml


@dataclass
class Manifest:
    source: str
    scale: int
    channels: int
    variables: list[str]
    normalizer: dict[str, Any]
    splits: dict[str, list[dict[str, Any]]]
    meta: dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(asdict(self), sort_keys=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Self:
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))
