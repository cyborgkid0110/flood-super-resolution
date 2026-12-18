from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def _show(ax, img: np.ndarray, title: str, **kw) -> None:
    ax.imshow(img, **kw)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def _as_image(x: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    if x.shape[0] == 3:
        return np.clip(x.transpose(1, 2, 0), 0, 1)
    img = x[0].astype(np.float32)
    return img if valid is None else np.where(valid, img, np.nan)


def save_comparison(
    path: str | Path, *, lr: np.ndarray, hr: np.ndarray, sr: np.ndarray, mask: np.ndarray, vmax: float, title: str = ""
) -> None:
    valid = mask[0].astype(bool)
    err = np.where(valid, np.abs(sr - hr).mean(axis=0), np.nan)
    fig = Figure(figsize=(12, 3.2))
    axes = fig.subplots(1, 4)
    rgb = hr.shape[0] == 3
    kw = {} if rgb else {"cmap": "turbo", "vmin": 0.0, "vmax": vmax, "interpolation": "nearest"}
    _show(axes[0], _as_image(hr, valid), "HR", **kw)
    _show(axes[1], _as_image(lr), "LR", **kw)
    _show(axes[2], _as_image(sr, valid), "SR", **kw)
    _show(axes[3], err, "|SR - HR|", cmap="magma", interpolation="nearest")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)
