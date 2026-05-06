"""
Build Terracotta custom colormaps (255 x 4 uint8 RGBA) using custom HEX stops.

- Uses bin-aware allocation (LEVELS)
- Preserves smooth gradients within bins
- Outputs .npy files for Terracotta

Usage:
  python build_planette_custom_cmaps.py
  python build_planette_custom_cmaps.py --out /path/to/cmaps
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


# ---------------------------
# YOUR CUSTOM COLOR STOPS
# ---------------------------

t2m = [
    (0.00, "#E5D9F7"), (0.05, "#845EC2"), (0.15, "#283593"), (0.30, "#1E88E5"),
    (0.40, "#BBDEFB"), (0.50, "#F7F7F7"), (0.60, "#F6C57A"), (0.72, "#F47C20"),
    (0.85, "#C62828"), (0.95, "#E91E63"), (1.00, "#3A0000"),
]

pr = [
    (0.00, "#4B2E1F"), (0.15, "#A8322E"), (0.24, "#FF7300"), (0.32, "#BB9B13"),
    (0.39, "#FFE042"), (0.45, "#FFF9B1"), (0.50, "#FFFFFF"), (0.55, "#D9F2D3"),
    (0.61, "#7BD37F"), (0.68, "#2F9E44"), (0.76, "#1F7A6D"), (0.85, "#0B4F6C"),
    (1.00, "#FF80CB"),
]

ws = [
    (0.00, "#000018"), (0.09, "#02026B"), (0.22, "#3639FF"), (0.35, "#968CFF"),
    (0.50, "#FFFFFF"), (0.65, "#FBB4FF"), (0.78, "#FFD700"), (0.88, "#E03E00"),
    (1.00, "#BE0032"),
]


# ---------------------------
# BIN LEVELS (unchanged)
# ---------------------------

LEVELS = [
    -12, -11, -10, -9, -8, -7, -6, -5, -4,
    -3.5, -3, -2.5, -2, -1.5, -1, -0.75,
    -0.5, -0.25, 0.25, 0.5, 0.75, 1, 1.5,
    2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 9, 10, 11, 12,
]


# ---------------------------
# HELPERS
# ---------------------------

def hex_to_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i+2], 16) for i in (0, 2, 4)], dtype=float)


def make_stop_colormap(stops):
    xs = np.array([s[0] for s in stops], dtype=float)
    cols = np.array([hex_to_rgb(s[1]) for s in stops], dtype=float)

    def sample(t: float) -> np.ndarray:
        t = float(np.clip(t, 0.0, 1.0))
        rgb = np.array([np.interp(t, xs, cols[:, i]) for i in range(3)])
        rgba = np.append(rgb, 255.0)
        return np.clip(np.round(rgba), 0, 255).astype(np.uint8)

    return sample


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


def build_lut(edges: np.ndarray, n_rows: np.ndarray, sampler) -> np.ndarray:
    """
    Build LUT with smooth gradients INSIDE each bin.
    """
    lut = np.zeros((255, 4), dtype=np.uint8)

    vmin, vmax = float(edges[0]), float(edges[-1])
    row = 0

    for k in range(len(n_rows)):
        nk = int(n_rows[k])
        low, high = float(edges[k]), float(edges[k + 1])

        for i in range(nk):
            frac = (i + 0.5) / nk
            value = low + frac * (high - low)
            t = (value - vmin) / (vmax - vmin)

            lut[row + i] = sampler(t)

        row += nk

    assert row == 255
    return lut


# ---------------------------
# MAIN
# ---------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("./planette_cmap_out"),
        help="Output directory",
    )
    args = parser.parse_args()

    edges = np.array(LEVELS, dtype=float)
    n_rows = allocate_rows(edges, 255)

    # Build samplers from your stops
    t2m_sampler = make_stop_colormap(t2m)
    pr_sampler = make_stop_colormap(pr)
    ws_sampler = make_stop_colormap(ws)

    # Build LUTs
    lut_t2m = build_lut(edges, n_rows, t2m_sampler)
    lut_pr = build_lut(edges, n_rows, pr_sampler)
    lut_ws = build_lut(edges, n_rows, ws_sampler)

    # Write output
    args.out.mkdir(parents=True, exist_ok=True)

    np.save(args.out / "planette_t2m_anom_rgba.npy", lut_t2m)
    np.save(args.out / "planette_pr_anom_rgba.npy", lut_pr)
    np.save(args.out / "planette_ws10m_anom_rgba.npy", lut_ws)

    print("Wrote colormaps to:", args.out)
    print("Shape:", lut_t2m.shape, "dtype:", lut_t2m.dtype)
    print("Stretch range:", [float(edges[0]), float(edges[-1])])
    print("Row distribution per bin:", n_rows.tolist())


if __name__ == "__main__":
    main()
