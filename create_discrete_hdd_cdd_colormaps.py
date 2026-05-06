#!/usr/bin/env python3
"""
Build Terracotta custom colormaps (255 x 4 uint8 RGBA) for Planette HDD/CDD mean.

Writes 6 files:

  planette_hdd_mean_w_rgba.npy   → Terracotta: colormap=planette_hdd_mean_w
  planette_hdd_mean_m_rgba.npy
  … (6 files total)

Ranges and 20 equal bins per file:
  w: [0, 100]    (21 edges, 20 bins)
  m: [0, 400]
  s: [0, 1200]

HDD uses matplotlib "Blues", CDD uses "Oranges".

Usage:
  python scripts/build_planette_hdd_cdd_mean_cmaps.py --out /path/to/cmaps
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


def allocate_rows(edges: np.ndarray, total_rows: int = 255) -> np.ndarray:
    widths = np.diff(edges.astype(float))
    span = float(edges[-1] - edges[0])
    fracs = widths / span
    raw = fracs * total_rows
    n = np.floor(raw).astype(int)
    n = np.maximum(n, 1)
    deficit = int(total_rows - n.sum())
    if deficit > 0:
        rem = raw - np.floor(raw)
        order = np.argsort(-rem, kind="stable")
        for i in range(deficit):
            n[order[i % len(order)]] += 1
    while int(n.sum()) > total_rows:
        j = int(np.argmax(n))
        if n[j] > 1:
            n[j] -= 1
        else:
            break
    while int(n.sum()) < total_rows:
        j = int(np.argmax(widths))
        n[j] += 1
    assert int(n.sum()) == total_rows
    return n


def rgba_from_cmap(cmap_name: str, t: float) -> np.ndarray:
    from matplotlib import colormaps

    cmap = colormaps[cmap_name]
    r, g, b, a = cmap(np.clip(t, 0.0, 1.0))
    return np.array(
        [int(round(r * 255)), int(round(g * 255)), int(round(b * 255)), int(round(a * 255))],
        dtype=np.uint8,
    )


def build_lut_equal_bins(
    vmin: float,
    vmax: float,
    n_bins: int,
    cmap_name: str,
    n_rows: np.ndarray,
) -> np.ndarray:
    edges = np.linspace(vmin, vmax, n_bins + 1, dtype=float)
    lut = np.zeros((255, 4), dtype=np.uint8)
    row = 0
    for k in range(n_bins):
        nk = int(n_rows[k])
        low, high = float(edges[k]), float(edges[k + 1])
        center = 0.5 * (low + high)
        t = (center - vmin) / (vmax - vmin) if abs(vmax - vmin) > 1e-12 else 0.5
        color = rgba_from_cmap(cmap_name, t)
        lut[row : row + nk, :] = color
        row += nk
    assert row == 255
    return lut


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "planette_hdd_cdd_mean_cmap_out",
        help="Directory to write *_rgba.npy files",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=20,
        help="Number of equal-width bins (default: 20)",
    )
    args = parser.parse_args()

    import matplotlib as mpl

    mpl.use("Agg")

    args.out.mkdir(parents=True, exist_ok=True)

    period_range: Dict[str, Tuple[float, float]] = {
        "w": (0.0, 100.0),
        "m": (0.0, 400.0),
        "s": (0.0, 1200.0),
    }
    cmap_by_var = {"hdd": "Blues", "cdd": "Oranges"}
    n_bins = args.bins

    for var, cmap_name in cmap_by_var.items():
        for period, (vmin, vmax) in period_range.items():
            edges = np.linspace(vmin, vmax, n_bins + 1, dtype=float)
            n_rows = allocate_rows(edges, 255)
            lut = build_lut_equal_bins(vmin, vmax, n_bins, cmap_name, n_rows)
            fname = f"planette_{var}_mean_{period}_rgba.npy"
            path = args.out / fname
            np.save(path, lut)
            print(
                f"Wrote {fname}  stretch_range=[{vmin:g},{vmax:g}]  "
                f"bins={n_bins}  cmap={cmap_name!r}"
            )

    print("---")
    print("Terracotta colormap= names omit _rgba, e.g. planette_hdd_mean_w")
    print("Files written: 6")


if __name__ == "__main__":
    main()
