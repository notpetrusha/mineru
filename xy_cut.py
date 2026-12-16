"""
xy_cut.py — линии страницы по проекционным разрывам (XY-cut), без OCR и без детектора.

Из песочницы (auto-normcontrol: layout_analysis/preprocess.py, xy_cut_algo.py, group_objects.py, page_layout.py),
урезано до того, что нужно правилам по линиям: сетка плотности → Y-полосы → X-сегменты внутри полосы (атомарные
объекты: слово, рисунок, номер) → объекты с близкими Y-диапазонами → линия. Сохранение layout_analysis.json,
варианты grid / strip и визуализации песочницы не перенесены.

    page_lines(image)      изображение страницы → список Line (координаты — px изображения)
    lines_frame(lines)     → DataFrame (line_no, left, top, right, bottom)

Параметры по умолчанию — LayoutParams песочницы (layout_pipeline/step.py), на них считались признаки линий
rule_refine (geo_rules, lines.py).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from PIL import Image

from src.vlm_instruct.labels_tools import BOX

# --- сетка и порог (LayoutParams песочницы) ---
# 400 × 400 ячеек: страница 150 dpi (~1240 × 1750 px) → ячейка ~3 × 4 px, межстрочный пробел (~8–10 px) — 2–3 пустых
# ячейки по Y, пробел между словами — 1–2 по X. Меньше ячеек — строки слипаются по Y.
N_BINS = 400
# Любой непрерывный участок — объект, любой пустой бин — разрыв (как в песочнице)
MIN_BLOCK_BINS = 1
MIN_GAP_BINS = 1
# Граница «пусто / контент» — 0.15 медианы ненулевой плотности: размазанная между бинами строка (≈0.5 медианы)
# проходит, серый шум скана (< 0.1) — нет
NOISE_FRACTION = 0.15
# Крутизна сигмоиды и её центр (0.5): бин — контент, если плотность выше границы
SIGMOID_STEEPNESS = 10.0
ACTIVATION_THRESHOLD = 0.5
# --- линии ---
# Объекты с разрывом по Y ≤ 5 px — одна линия: надстрочные / подстрочные знаки, сдвиг базовой линии
MAX_LINE_GAP_PX = 5.0


@dataclass(frozen=True)
class Line:
    """Линия страницы: объединение атомарных объектов одной Y-полосы, px изображения."""
    left: float
    top: float
    right: float
    bottom: float
    n_objects: int

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.bottom - self.top


def density_grid(image: Image.Image | np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Средняя инвертированная яркость в ячейке n_bins × n_bins: белый фон → 0, чёрный → 1."""
    gray = np.asarray(image.convert("L") if isinstance(image, Image.Image) else image, dtype=np.float64)
    if gray.ndim == 3:
        gray = gray[..., :3] @ np.array([0.2989, 0.5870, 0.1140])
    ink = (255.0 - gray) / 255.0
    h, w = ink.shape
    rows = np.minimum(np.arange(h) * n_bins // h, n_bins - 1)
    cols = np.minimum(np.arange(w) * n_bins // w, n_bins - 1)
    # суммы по ячейкам: сначала по строкам изображения внутри строки сетки, затем по столбцам
    # (изображение меньше n_bins по стороне — часть ячеек пустая, их сумма 0)
    r0, c0 = np.flatnonzero(np.diff(rows, prepend=-1)), np.flatnonzero(np.diff(cols, prepend=-1))
    sums = np.zeros((n_bins, n_bins))
    sums[np.ix_(rows[r0], cols[c0])] = np.add.reduceat(np.add.reduceat(ink, r0, axis=0), c0, axis=1)
    counts = np.outer(np.bincount(rows, minlength=n_bins), np.bincount(cols, minlength=n_bins))
    return sums / np.maximum(counts, 1)


def _activate(profile: np.ndarray, steepness: float, noise_fraction: float) -> np.ndarray:
    """Сигмоида с центром на noise_fraction · медиана ненулевой плотности: ≈1 — контент, ≈0 — пусто."""
    nonzero = profile[profile > 0]
    if not nonzero.size:
        return np.zeros_like(profile)
    floor = noise_fraction * np.median(nonzero)
    return 1.0 / (1.0 + np.exp(-steepness * (profile / floor - 1.0)))


def _regions(activated: np.ndarray, min_block: int, min_gap: int, threshold: float) -> list[tuple[int, int]]:
    """Непрерывные участки контента (start, end — эксклюзивный); участки с разрывом < min_gap сливаются."""
    on = np.concatenate([[False], activated >= threshold, [False]])
    edges = np.flatnonzero(on[1:] != on[:-1])
    raw = [(s, e) for s, e in zip(edges[::2], edges[1::2]) if e - s >= min_block]
    merged: list[tuple[int, int]] = []
    for s, e in raw:
        if merged and s - merged[-1][1] < min_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


def page_objects(grid: np.ndarray, bin_h: float, bin_w: float) -> list[Line]:
    """Y-полосы по профилю страницы (max по строке сетки), в каждой — X-сегменты по её срезу: атомарные объекты."""
    out = []
    y_act = _activate(grid.max(axis=1), SIGMOID_STEEPNESS, NOISE_FRACTION)
    for y0, y1 in _regions(y_act, MIN_BLOCK_BINS, MIN_GAP_BINS, ACTIVATION_THRESHOLD):
        x_act = _activate(grid[y0:y1].mean(axis=0), SIGMOID_STEEPNESS, NOISE_FRACTION)
        for x0, x1 in _regions(x_act, MIN_BLOCK_BINS, MIN_GAP_BINS, ACTIVATION_THRESHOLD):
            out.append(Line(x0 * bin_w, y0 * bin_h, x1 * bin_w, y1 * bin_h, 1))
    return out


def group_lines(objects: list[Line], max_gap: float = MAX_LINE_GAP_PX) -> list[Line]:
    """Объекты по Y-центру; объект — в текущей линии, если её Y-диапазон перекрывается с ним или ближе max_gap."""
    lines: list[list[Line]] = []
    for o in sorted(objects, key=lambda o: (o.top + o.bottom) / 2):
        if lines:
            cur = lines[-1]
            top, bottom = min(x.top for x in cur), max(x.bottom for x in cur)
            if o.top - bottom <= max_gap and top - o.bottom <= max_gap:
                cur.append(o)
                continue
        lines.append([o])
    return [Line(min(o.left for o in g), min(o.top for o in g), max(o.right for o in g), max(o.bottom for o in g),
                 len(g)) for g in lines]


def page_lines(image: Image.Image | np.ndarray, n_bins: int = N_BINS) -> list[Line]:
    """Страница → линии сверху вниз (px изображения)."""
    grid = density_grid(image, n_bins)
    h, w = (image.height, image.width) if isinstance(image, Image.Image) else image.shape[:2]
    return group_lines(page_objects(grid, h / n_bins, w / n_bins))


def lines_frame(lines: list[Line]) -> pd.DataFrame:
    return pd.DataFrame([{"line_no": i, **dict(zip(BOX, (ln.left, ln.top, ln.right, ln.bottom))),
                          "n_objects": ln.n_objects} for i, ln in enumerate(lines)],
                        columns=["line_no", *BOX, "n_objects"])
