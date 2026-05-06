#!/usr/bin/env python3
"""
Build Terracotta custom colormaps (255 x 4 uint8 RGBA) for Planette anomalies.

Writes 12 files (4 variables × 3 periods w/m/s):

  planette_t2m_anom_w_rgba.npy   → Terracotta: colormap=planette_t2m_anom_w
  … same pattern for _m, _s, and for pr, ws10m, dswrf

Bin edges (same 35 bins for every file):
  - Start from canonical weekly edge list BASE_LEVELS on [-12, 12] (36 edges).
  - Multiply every edge by a scale factor (same bin count; only numeric span changes).

Scale factors (matches your spec):
  - t2m, pr:   w ×1,   m ×0.5,  s ×0.25
  - ws10m:     w ×4/5, m ×2/5,  s ×1/5   (week = ×(4/5); each step to m/s halves again)
  - dswrf:     w ×8,   m ×4,    s ×2     (week = ×8; each step to m/s halves again)

Colors (planette mode):
  - Stops are (position 0–100, #RRGGBB); position is percent along the stretched min→max axis.
  - For each bin, use bin center in [vmin, vmax], map to t∈[0,1], convert to percent, interpolate.

stretch_range to use with Terracotta for each file: [edges[0], edges[-1]] (printed when run).

Usage:
  python scripts/build_planette_terracotta_cmaps.py --out /path/to/cmaps

Optional:
  python scripts/build_planette_terracotta_cmaps.py --out ./out --matplotlib
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import colormaps as mpl_colormaps

    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

# Canonical weekly edges (36 values → 35 bins). All variables/periods scale this list.
BASE_LEVELS: List[float] = [
    -12,
    -11,
    -10,
    -9,
    -8,
    -7,
    -6,
    -5,
    -4,
    -3.5,
    -3,
    -2.5,
    -2,
    -1.5,
    -1,
    -0.75,
    -0.5,
    -0.25,
    0.25,
    0.5,
    0.75,
    1,
    1.5,
    2,
    2.5,
    3,
    3.5,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
]

PERIODS = ("w", "m", "s")

MPL_CMAP_BY_VAR: Dict[str, str] = {
    "t2m": "RdBu_r",
    "pr": "BrBG",
    "ws10m": "coolwarm",
    "dswrf": "inferno",
}


def edge_scale_for(variable: str, period: str) -> float:
    if variable in ("t2m", "pr"):
        return {"w": 1.0, "m": 0.5, "s": 0.25}[period]
    if variable == "ws10m":
        return {"w": 4.0 / 5.0, "m": 2.0 / 5.0, "s": 1.0 / 5.0}[period]
    if variable == "dswrf":
        return {"w": 8.0, "m": 4.0, "s": 2.0}[period]
    raise ValueError(f"unknown variable {variable!r}")


def allocate_rows(edges: np.ndarray, total_rows: int = 255) -> np.ndarray:
    """Largest-remainder: bin width fractions → integer row counts, sum == total_rows."""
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


def _lerp_rgba(c0: np.ndarray, c1: np.ndarray, u: float) -> np.ndarray:
    u = float(np.clip(u, 0.0, 1.0))
    out = (1.0 - u) * c0.astype(np.float64) + u * c1.astype(np.float64)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _hex_to_rgba(h: str) -> np.ndarray:
    h = h.strip().lstrip("#")
    r = int(h[0:2], 16)
    g = int(h[2:4], 16)
    b = int(h[4:6], 16)
    return np.array([r, g, b, 255], dtype=np.float64)


# Stop positions are 0–100 (percent along bar: low data → high data).
PLANETTE_T2M_ANOM_STOPS: List[Tuple[float, str]] = [
    (0.0, "#E5D9F7"),
    (5.0, "#845EC2"),
    (15.0, "#283593"),
    (30.0, "#1E88E5"),
    (40.0, "#BBDEFB"),
    (50.0, "#F7F7F7"),
    (60.0, "#F6C57A"),
    (72.0, "#F47C20"),
    (85.0, "#C62828"),
    (95.0, "#E91E63"),
    (100.0, "#3A0000"),
]

PLANETTE_PR_ANOM_STOPS: List[Tuple[float, str]] = [
    (0.0, "#4B2E1F"),
    (15.0, "#A8322E"),
    (24.0, "#FF7300"),
    (32.0, "#BB9B13"),
    (39.0, "#FFE042"),
    (45.0, "#FFF9B1"),
    (50.0, "#FFFFFF"),
    (55.0, "#D9F2D3"),
    (61.0, "#7BD37F"),
    (68.0, "#2F9E44"),
    (76.0, "#1F7A6D"),
    (85.0, "#0B4F6C"),
    (100.0, "#FF80CB"),
]

PLANETTE_WS10M_ANOM_STOPS: List[Tuple[float, str]] = [
    (0.0, "#000018"),
    (9.0, "#02026B"),
    (22.0, "#3639FF"),
    (35.0, "#968CFF"),
    (50.0, "#FFFFFF"),
    (65.0, "#FBB4FF"),
    (78.0, "#FFD700"),
    (88.0, "#E03E00"),
    (100.0, "#BE0032"),
]

# solar == dswrf (downward shortwave)
PLANETTE_DSW_ANOM_STOPS: List[Tuple[float, str]] = [
    (0.0, "#1C1428"),
    (5.0, "#2E2244"),
    (15.0, "#524880"),
    (30.0, "#7B8EB8"),
    (40.0, "#B4C2D8"),
    (50.0, "#FFFFFF"),
    (60.0, "#FFF8D6"),
    (72.0, "#FFD700"),
    (85.0, "#FF9500"),
    (95.0, "#E84800"),
    (100.0, "#9E2100"),
]

STOPS_BY_VAR: Dict[str, List[Tuple[float, str]]] = {
    "t2m": PLANETTE_T2M_ANOM_STOPS,
    "pr": PLANETTE_PR_ANOM_STOPS,
    "ws10m": PLANETTE_WS10M_ANOM_STOPS,
    "dswrf": PLANETTE_DSW_ANOM_STOPS,
}


def rgba_from_css_stops(stops: List[Tuple[float, str]], t: float) -> np.ndarray:
    pct = float(np.clip(t, 0.0, 1.0)) * 100.0
    positions = [p for p, _ in stops]
    if pct <= positions[0]:
        return _hex_to_rgba(stops[0][1]).astype(np.uint8)
    if pct >= positions[-1]:
        return _hex_to_rgba(stops[-1][1]).astype(np.uint8)
    for i in range(len(stops) - 1):
        p0, c0 = stops[i]
        p1, c1 = stops[i + 1]
        if p0 <= pct <= p1:
            span = p1 - p0
            u = 0.0 if span < 1e-9 else (pct - p0) / span
            return _lerp_rgba(_hex_to_rgba(c0), _hex_to_rgba(c1), u)
    return _hex_to_rgba(stops[-1][1]).astype(np.uint8)


def rgba_from_cmap(cmap_name: str, t: float) -> np.ndarray:
    cmap = mpl_colormaps[cmap_name]
    r, g, b, a = cmap(np.clip(t, 0.0, 1.0))
    return np.array(
        [int(round(r * 255)), int(round(g * 255)), int(round(b * 255)), int(round(a * 255))],
        dtype=np.uint8,
    )


def build_lut(
    edges: np.ndarray,
    n_rows: np.ndarray,
    variable: str,
    *,
    color_mode: str,
) -> np.ndarray:
    lut = np.zeros((255, 4), dtype=np.uint8)
    vmin, vmax = float(edges[0]), float(edges[-1])
    row = 0
    mpl_name = MPL_CMAP_BY_VAR[variable]
    stops = STOPS_BY_VAR[variable]
    for k in range(len(n_rows)):
        nk = int(n_rows[k])
        low, high = float(edges[k]), float(edges[k + 1])
        center = 0.5 * (low + high)
        t = (center - vmin) / (vmax - vmin) if abs(vmax - vmin) > 1e-12 else 0.5
        if color_mode == "planette":
            color = rgba_from_css_stops(stops, t)
        elif color_mode == "matplotlib":
            color = rgba_from_cmap(mpl_name, t)
        else:
            raise ValueError(color_mode)
        lut[row : row + nk, :] = color
        row += nk
    assert row == 255
    return lut


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "planette_cmap_out",
        help="Directory to write *_rgba.npy files",
    )
    parser.add_argument(
        "--matplotlib",
        action="store_true",
        help="Use matplotlib ramps per variable instead of Planette hex stops",
    )
    args = parser.parse_args()

    color_mode = "matplotlib" if args.matplotlib else "planette"
    if args.matplotlib and not _HAS_MPL:
        raise SystemExit("matplotlib is required for --matplotlib.")

    args.out.mkdir(parents=True, exist_ok=True)

    variables = ("t2m", "pr", "ws10m", "dswrf")

    for var in variables:
        for period in PERIODS:
            scale = edge_scale_for(var, period)
            edges = np.array(BASE_LEVELS, dtype=float) * scale
            n_rows = allocate_rows(edges, 255)
            lut = build_lut(edges, n_rows, var, color_mode=color_mode)
            fname = f"planette_{var}_anom_{period}_rgba.npy"
            path = args.out / fname
            np.save(path, lut)
            print(
                f"Wrote {fname}  stretch_range=[{edges[0]:.6g},{edges[-1]:.6g}]  "
                f"scale={scale}  mode={color_mode}"
            )

    print("---")
    print("Terracotta colormap= names omit _rgba, e.g. planette_t2m_anom_w")
    print("Files written:", len(variables) * len(PERIODS))


if __name__ == "__main__":
    main()
