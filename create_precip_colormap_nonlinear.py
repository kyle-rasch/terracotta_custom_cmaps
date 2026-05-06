#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np

BASE_LEVELS: List[float] = [
    -14,
    -12.5,
    -11,
    -10,
    -9,
    -8,
    -7,
    -6,
    -5,
    -4,
    -3.25,
    -2.75,
    -2.25,
    -1.7,
    -1.2,
    -0.8,
    -0.6,
    -0.35,
    0.35,
    0.6,
    0.8,
    1.2,
    1.7,
    2.25,
    2.75,
    3.25,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12.5,
    14,
]

PERIODS = ("w", "m", "s")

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


def edge_scale_for(period: str) -> float:
    return {"w": 1.0, "m": 0.5, "s": 0.25}[period]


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


def build_lut(edges: np.ndarray, n_rows: np.ndarray) -> np.ndarray:
    lut = np.zeros((255, 4), dtype=np.uint8)
    vmin, vmax = float(edges[0]), float(edges[-1])
    row = 0
    for k in range(len(n_rows)):
        nk = int(n_rows[k])
        low, high = float(edges[k]), float(edges[k + 1])
        center = 0.5 * (low + high)
        t = (center - vmin) / (vmax - vmin) if abs(vmax - vmin) > 1e-12 else 0.5
        color = rgba_from_css_stops(PLANETTE_PR_ANOM_STOPS, t)
        lut[row : row + nk, :] = color
        row += nk
    assert row == 255
    return lut


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "planette_pr_cmap_out",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    for period in PERIODS:
        scale = edge_scale_for(period)
        edges = np.array(BASE_LEVELS, dtype=float) * scale
        n_rows = allocate_rows(edges, 255)
        lut = build_lut(edges, n_rows)
        fname = f"planette_pr_anom_{period}_rgba.npy"
        np.save(args.out / fname, lut)
        print(
            f"Wrote {fname}  stretch_range=[{edges[0]:.6g},{edges[-1]:.6g}]  "
            f"scale={scale}"
        )

    print("---")
    print("Terracotta colormap= names omit _rgba, e.g. planette_pr_anom_w")
    print("Files written:", len(PERIODS))


if __name__ == "__main__":
    main()
