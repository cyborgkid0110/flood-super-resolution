from dataclasses import dataclass
from typing import Literal, Self


@dataclass
class Normalizer:
    kind: Literal["png", "depth"]
    scale: float

    def normalize(self, x):
        return x / self.scale

    def denormalize(self, x):
        value = x * self.scale
        if self.kind == "depth":
            if isinstance(value, (float, int)):
                return max(value, 0.0)
            return value.clip(0, None)
        return value

    def to_dict(self) -> dict[str, str | float]:
        return {"kind": self.kind, "scale": float(self.scale)}

    @classmethod
    def from_dict(cls, d: dict) -> Self:
        return cls(kind=d["kind"], scale=float(d["scale"]))
