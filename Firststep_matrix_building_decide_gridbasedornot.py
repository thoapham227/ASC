# Python/gridbased_matrix_building_V10.py
from __future__ import annotations

"""
V10 refactor of V9.

Behavior-preserving simplifications:
- Drop layer-detection Method A (histogram peaks). Keep only Method B (greedy 1D cluster).
- Drop `max_incomplete_layers_from_top` (was never used).
- Drop dead code: build_matrix_from_columns_old, kmeans2_1d (use kmeans_1d_k(k=2)),
  layers_from_assign (replaced by layers_from_labels), _print_matrices_as_text, cli_main.
- Slim analyze_pallet's debug subtree (keep only fields used downstream).

Behavioral changes (intentional, agreed):
- detect_middle_front_back is stricter and symmetric:
    * column counts must be balanced (max - min <= 1)
    * center column must be a clear outlier vs both sides -- either much
      larger (middle closer to camera, "front") OR much smaller (middle
      farther, "back"). Either direction implies perspective offset
      between the middle and side columns' cy, which breaks row-based
      layer clustering. Column-based matrix build handles both
      directions identically.
- analyze_pallet returns a SINGLE matrix (rows top->bottom, cols left->right):
    * middle_front_back side -> column-based matrix (k columns by cx kmeans,
      bottom-aligned with None padding at the top of shorter columns)
    * other sides            -> layer-based matrix (one row per detected layer)
  No more dual-matrix + post-hoc swap.
- build_pallet_side_matrices short-circuits gridbased=1 if any side is
  middle_front_back (domain rule: middle_front_back implies grid).
- decide_grid_based no longer carries middle_front_back-handling logic;
  caller filters the input so it only sees normal sides.

All math/parameters that were preserved in V9 (kmeans_1d_k, decide_two_type,
detect_layers_cluster, score_layers, label_width_types, slant correction,
side-code mapping, file pairing) are unchanged.
"""

import os
import re
import sys
import json
import argparse
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import pandas as pd

try:
    from PIL import Image
except ImportError:
    Image = None


# --------------------------------------------------------------------
# Robust statistics helpers
# --------------------------------------------------------------------

def mad(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return 0.0
    return float(np.median(np.abs(x - np.median(x))))


def robust_sigma(x: np.ndarray, mode: str = "mad") -> float:
    x = np.asarray(x, dtype=float)
    if x.size <= 1:
        return 0.0
    if mode == "std":
        return float(np.std(x, ddof=1))
    if mode == "mad":
        return float(1.4826 * mad(x))
    raise ValueError("spread_mode must be 'std' or 'mad'")


def fit_line(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if x.size < 2:
        return 0.0, float(np.median(y)) if y.size else 0.0
    A = np.vstack([x, np.ones_like(x)]).T
    m, b = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(m), float(b)


def corr_abs(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 2 or np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return 0.0
    return float(abs(np.corrcoef(x, y)[0, 1]))


# --------------------------------------------------------------------
# IO
# --------------------------------------------------------------------

def load_detections(path: str) -> pd.DataFrame:
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path, engine="openpyxl")
    else:
        # utf-8-sig strips a BOM if the file was saved with one. Batch-2
        # CSVs from the new pipeline include a BOM that would otherwise
        # turn the first column name into "﻿class_id".
        df = pd.read_csv(path, encoding="utf-8-sig")

    for c in ["x1", "x2", "y1", "y2", "confidence", "id"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["x1", "x2", "y1", "y2"]).copy()
    if "id" not in df.columns:
        df["id"] = np.arange(len(df))
    return df


def get_image_height(image_path: Optional[str], df: pd.DataFrame) -> float:
    if image_path and Image is not None and os.path.exists(image_path):
        return float(Image.open(image_path).size[1])
    return float(df["y2"].max())


# --------------------------------------------------------------------
# 1-D k-means (general k). Used for cx column splits and width typing (k=2).
# --------------------------------------------------------------------

def kmeans_1d_k(x: np.ndarray, k: int = 3, n_init: int = 10, max_iter: int = 50, seed: int = 42):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size < k:
        return None

    rng = np.random.default_rng(seed)
    best_sse = np.inf
    best_labels = None
    best_centers = None

    for _ in range(n_init):
        ps = np.linspace(10, 90, k)
        centers = np.percentile(x, ps).astype(float)
        if np.allclose(centers, centers[0]):
            centers = rng.choice(x, size=k, replace=False)

        for _it in range(max_iter):
            d = np.abs(x[:, None] - centers[None, :])
            labels = np.argmin(d, axis=1)
            new = centers.copy()
            for j in range(k):
                if np.any(labels == j):
                    new[j] = float(np.mean(x[labels == j]))
            if np.allclose(new, centers):
                centers = new
                break
            centers = new

        sse = float(np.sum((x - centers[labels]) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_labels = labels.copy()
            best_centers = centers.copy()

    order = np.argsort(best_centers)
    remap = np.zeros_like(order)
    remap[order] = np.arange(k)
    return {
        "labels": remap[best_labels],
        "centers": best_centers[order],
        "sse": best_sse,
    }


# --------------------------------------------------------------------
# Width typing: w / l / s
# --------------------------------------------------------------------

def decide_two_type(
    values: np.ndarray,
    ratio_min: float = 1.20,
    sep_mult: float = 2.0,
    spread_mode: str = "mad",
) -> Tuple[bool, Dict[str, Any], Optional[np.ndarray]]:
    values = np.asarray(values, dtype=float)
    km = kmeans_1d_k(values, k=2)
    if km is None:
        return False, {"reason": "too_few"}, None

    labels = km["labels"]
    if np.isnan(values).any():
        full = np.full(values.shape, -1, dtype=int)
        full[~np.isnan(values)] = labels
        labels = full

    idx0 = labels == 0
    idx1 = labels == 1
    if idx0.sum() == 0 or idx1.sum() == 0:
        return False, {"reason": "empty_cluster"}, None

    mean0 = float(np.mean(values[idx0]))
    mean1 = float(np.mean(values[idx1]))
    if mean0 <= mean1:
        small_idx, large_idx = idx0, idx1
        mean_small, mean_large = mean0, mean1
    else:
        small_idx, large_idx = idx1, idx0
        mean_small, mean_large = mean1, mean0

    ratio = (mean_large / mean_small) if abs(mean_small) > 1e-9 else np.inf
    sp_small = robust_sigma(values[small_idx], mode=spread_mode)
    sp_large = robust_sigma(values[large_idx], mode=spread_mode)
    sep = abs(mean_large - mean_small)

    ok = bool((ratio >= ratio_min) and (sep > sep_mult * max(sp_small, sp_large)))

    labels01 = np.zeros(values.shape, dtype=int)
    labels01[large_idx] = 1

    dbg = {
        "mean_small": mean_small, "mean_large": mean_large,
        "ratio": ratio, "spread_small": sp_small, "spread_large": sp_large,
        "sep": sep, "ratio_min": ratio_min, "sep_mult": sep_mult,
        "spread_mode": spread_mode, "ok": ok,
    }
    return ok, dbg, labels01


def label_width_types(
    df: pd.DataFrame,
    ratio_min: float,
    sep_mult: float,
    spread_mode: str,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    w = df["w"].to_numpy(dtype=float)
    ok, dbg, labels01 = decide_two_type(w, ratio_min=ratio_min, sep_mult=sep_mult, spread_mode=spread_mode)
    if not ok or labels01 is None:
        return np.array(["s"] * len(df), dtype=object), {"width_mode": "single", "width_debug": dbg}
    lab = np.array(["w"] * len(df), dtype=object)
    lab[labels01 == 1] = "l"
    return lab, {"width_mode": "two_type", "width_debug": dbg}


# --------------------------------------------------------------------
# Layer detection (Method B only): greedy 1-D clustering on cy
# --------------------------------------------------------------------

def greedy_cluster_1d(v: np.ndarray, eps: float) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = v.size
    if n == 0:
        return np.array([], dtype=int)

    order = np.argsort(v)
    labels = np.full(n, -1, dtype=int)
    cur = 0
    cur_idx: List[int] = []
    cur_med: Optional[float] = None

    for idx in order:
        if not cur_idx:
            cur_idx = [int(idx)]
            cur_med = float(v[idx])
            labels[idx] = cur
            continue
        if abs(float(v[idx]) - cur_med) <= eps:
            cur_idx.append(int(idx))
            labels[idx] = cur
            cur_med = float(np.median(v[cur_idx]))
        else:
            cur += 1
            cur_idx = [int(idx)]
            cur_med = float(v[idx])
            labels[idx] = cur
    return labels


def detect_layers_cluster(
    v: np.ndarray,
    median_h: float,
    eps_factor: float = 0.35,
    gap_ratio_thresh: float = 0.55,
) -> Dict[str, Any]:
    v = np.asarray(v, dtype=float)
    if v.size == 0:
        return {"eps": 0.0, "labels": np.array([], dtype=int), "gap_mode": "empty"}

    vs = np.sort(v)
    dif = np.diff(vs)
    eps_h = eps_factor * median_h

    if dif.size == 0:
        return {"eps": float(max(1.0, eps_h)), "labels": np.zeros(v.shape, dtype=int), "gap_mode": "degenerate"}

    d25 = float(np.quantile(dif, 0.25))
    d50 = float(np.quantile(dif, 0.50))
    d75 = float(np.quantile(dif, 0.75))
    gap_ratio = d25 / d75 if d75 > 1e-9 else 1.0

    if gap_ratio < gap_ratio_thresh:
        eps = max(eps_h, 1.5 * d25)
        gap_mode = "bimodal-ish"
    else:
        eps = max(1.0, min(eps_h, 0.45 * d50))
        gap_mode = "unimodal-ish"

    return {
        "eps": float(eps),
        "labels": greedy_cluster_1d(v, eps),
        "gap_mode": gap_mode,
        "d25": d25, "d50": d50, "d75": d75,
        "gap_ratio": gap_ratio, "gap_ratio_thresh": gap_ratio_thresh,
    }


def layers_from_labels(labels: np.ndarray, v_used: np.ndarray) -> List[List[int]]:
    layers = [np.where(labels == lid)[0].tolist() for lid in np.unique(labels)]
    meds = [float(np.median(v_used[idx])) for idx in layers]
    return [layers[i] for i in np.argsort(meds)]


def score_layers(
    v_used: np.ndarray,
    layers: List[List[int]],
    spread_mode: str = "mad",
    max_boxes_per_layer: int = 5,
) -> Dict[str, Any]:
    if not layers:
        return {"score": 0.0}
    meds = np.array([np.median(v_used[idx]) for idx in layers], dtype=float)
    spreads = [robust_sigma(v_used[idx], mode=spread_mode) for idx in layers]
    counts = [len(idx) for idx in layers]

    within = float(np.median(spreads)) if spreads else 0.0
    between = float(np.median(np.diff(np.sort(meds)))) if meds.size >= 2 else 0.0
    base = between / (within + 1e-6)

    over = sum(c - max_boxes_per_layer for c in counts if c > max_boxes_per_layer)
    penalty = 0.85 ** over if over else 1.0

    return {"score": float(base * penalty), "within_median": within, "between_median": between, "counts": counts}


# --------------------------------------------------------------------
# Middle-front detection (strict)
# --------------------------------------------------------------------

def detect_middle_front_back(
    df: pd.DataFrame,
    min_per_col: int = 3,
    area_ratio_thresh: float = 1.18,
    w_ratio_thresh: float = 1.10,
    h_ratio_thresh: float = 1.05,
    cluster_gap_min_frac: float = 0.5,
    spread_mode: str = "mad",
) -> Tuple[bool, Dict[str, Any]]:
    """Detect sides with a 3-column structure where the middle column is
    physically offset in depth (closer to OR farther from the camera).

    Two directions:
      - "front": middle column is closer -> middle boxes appear larger.
      - "back":  middle column is farther -> middle boxes appear smaller.

    Both physical cases produce the same problem for layer detection:
    the middle column's cy is perspective-offset from the side columns'
    cy at the same physical layer, so row-based clustering fails. The
    fix is the same in both cases: use column-based matrix build. So we
    fire the flag for either direction and let downstream code handle
    both identically.
    """
    if len(df) < 9:
        return False, {"reason": "too_few_boxes"}

    cx = df["cx"].to_numpy(dtype=float)
    km = kmeans_1d_k(cx, k=3, n_init=12)
    if km is None:
        return False, {"reason": "kmeans_failed"}

    labels = km["labels"]
    centers = km["centers"]
    area = (df["w"] * df["h"]).to_numpy(dtype=float)
    w = df["w"].to_numpy(dtype=float)
    h = df["h"].to_numpy(dtype=float)

    stats = []
    for j in range(3):
        idx = labels == j
        cnt = int(np.sum(idx))
        if cnt == 0:
            stats.append({"count": 0})
            continue
        stats.append({
            "count": cnt,
            "cx_center": float(centers[j]),
            "area_med": float(np.median(area[idx])),
            "w_med": float(np.median(w[idx])),
            "h_med": float(np.median(h[idx])),
        })

    # Guard 1: every column must have enough boxes
    if any(s.get("count", 0) < min_per_col for s in stats):
        return False, {"reason": "insufficient_per_column", "stats": stats}

    counts = [s["count"] for s in stats]
    # Guard 2: balanced columns (same physical stack count)
    if max(counts) - min(counts) > 1:
        return False, {"reason": "unbalanced_columns", "counts": counts, "stats": stats}

    # Guard 3: cluster centers must be far enough apart to plausibly
    # represent distinct columns. Two adjacent columns of touching
    # (non-overlapping) boxes have centers ~1.0 * box_width apart, so a
    # gap < 0.5 * box_width would require >50% overlap -- not physical.
    # This rejects false positives where YOLO produces one wide
    # detection per layer and k=3 kmeans splits the cx noise band into
    # three artificial sub-clusters.
    centers_sorted = sorted(s["cx_center"] for s in stats)
    gaps = [centers_sorted[i + 1] - centers_sorted[i] for i in range(2)]
    min_gap = min(gaps)
    median_w = float(np.median(w))
    gap_to_w = min_gap / (median_w + 1e-9)
    if gap_to_w < cluster_gap_min_frac:
        return False, {
            "reason": "cluster_centers_too_close",
            "min_gap": float(min_gap),
            "median_box_width": median_w,
            "gap_to_width_ratio": float(gap_to_w),
            "cluster_gap_min_frac": cluster_gap_min_frac,
            "centers": centers_sorted,
            "stats": stats,
        }

    left, mid, right = stats[0], stats[1], stats[2]
    # "front" case uses max(side) so mid must beat the bigger side too.
    # "back" case uses min(side) so mid must be smaller than the smaller
    # side -- both directions require the middle to be a clear outlier
    # against BOTH sides, not just one.
    side_area_max = max(left["area_med"], right["area_med"])
    side_area_min = min(left["area_med"], right["area_med"])
    side_w_max = max(left["w_med"], right["w_med"])
    side_w_min = min(left["w_med"], right["w_med"])
    side_h_max = max(left["h_med"], right["h_med"])
    side_h_min = min(left["h_med"], right["h_med"])

    # Front case (middle bigger than both sides).
    area_ratio_front = mid["area_med"] / (side_area_max + 1e-9)
    w_ratio_front = mid["w_med"] / (side_w_max + 1e-9)
    h_ratio_front = mid["h_med"] / (side_h_max + 1e-9)
    front_ok = (
        mid["area_med"] >= left["area_med"]
        and mid["area_med"] >= right["area_med"]
        and area_ratio_front >= area_ratio_thresh
        and (w_ratio_front >= w_ratio_thresh or h_ratio_front >= h_ratio_thresh)
    )

    # Back case (middle smaller than both sides) -- mirror of front.
    area_ratio_back = side_area_min / (mid["area_med"] + 1e-9)
    w_ratio_back = side_w_min / (mid["w_med"] + 1e-9)
    h_ratio_back = side_h_min / (mid["h_med"] + 1e-9)
    back_ok = (
        mid["area_med"] <= left["area_med"]
        and mid["area_med"] <= right["area_med"]
        and area_ratio_back >= area_ratio_thresh
        and (w_ratio_back >= w_ratio_thresh or h_ratio_back >= h_ratio_thresh)
    )

    flag = bool(front_ok or back_ok)
    direction = "front" if front_ok else ("back" if back_ok else "none")

    dbg = {
        "centers": centers.tolist(),
        "counts": counts,
        "direction": direction,
        "area_ratio_front": float(area_ratio_front),
        "w_ratio_front": float(w_ratio_front),
        "h_ratio_front": float(h_ratio_front),
        "area_ratio_back": float(area_ratio_back),
        "w_ratio_back": float(w_ratio_back),
        "h_ratio_back": float(h_ratio_back),
        "gap_to_width_ratio": float(gap_to_w),
        "median_box_width": float(median_w),
        "thresholds": {
            "min_per_col": min_per_col,
            "area_ratio_thresh": area_ratio_thresh,
            "w_ratio_thresh": w_ratio_thresh,
            "h_ratio_thresh": h_ratio_thresh,
            "cluster_gap_min_frac": cluster_gap_min_frac,
        },
        "stats": stats,
    }
    return flag, dbg


# --------------------------------------------------------------------
# Matrix builders
# --------------------------------------------------------------------

def build_matrix_from_layers(df: pd.DataFrame, layers: List[List[int]]) -> Tuple[List[List[int]], List[List[str]]]:
    """Layers come in top->bottom order from layers_from_labels (ascending median cy).
    Within each layer, sort left->right by cx. Output matrix is top->bottom rows."""
    matrix_ids: List[List[int]] = []
    matrix_types: List[List[str]] = []
    for idx in layers:
        sub = df.iloc[idx].sort_values("cx")
        matrix_ids.append(sub["id"].astype(int).tolist())
        matrix_types.append(sub["type_label"].astype(str).tolist())
    return matrix_ids, matrix_types


def build_matrix_from_columns(
    df: pd.DataFrame, k: int = 3, n_init: int = 12,
) -> Tuple[Optional[List[List[Optional[int]]]], Optional[List[List[str]]], Dict[str, Any]]:
    """For middle-front-back sides: split boxes into k columns (cx kmeans), stack each column
    top->bottom by cy asc, then compose rows top->bottom across all columns.

    Columns are **bottom-aligned**: when a column is shorter than the
    tallest, the missing top rows are filled with ``None`` so that every
    column's bottom box lands on the bottom matrix row.
    """
    cx = df["cx"].to_numpy(dtype=float)
    dbg: Dict[str, Any] = {"requested_k": int(k), "n_points": int(cx.size)}

    km = kmeans_1d_k(cx, k=k, n_init=n_init)
    if km is None:
        dbg.update({"built": False, "reason": "kmeans_failed_or_too_few_points"})
        return None, None, dbg

    centers = np.array(km["centers"], dtype=float)
    labels_raw = np.asarray(km["labels"], dtype=int)
    order = np.argsort(centers)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    labels = remap[labels_raw]

    stacks_ids: List[List[int]] = []
    stacks_types: List[List[str]] = []
    for col in range(k):
        idx = np.where(labels == col)[0]
        if idx.size == 0:
            stacks_ids.append([])
            stacks_types.append([])
            continue
        sub = df.iloc[idx].sort_values("cy", ascending=True)  # top first (small cy)
        stacks_ids.append(sub["id"].astype(int).tolist())
        stacks_types.append(sub["type_label"].astype(str).tolist())

    H = max((len(s) for s in stacks_ids), default=0)
    matrix_ids: List[List[Optional[int]]] = []
    matrix_types: List[List[str]] = []
    for h in range(H):
        row_ids: List[Optional[int]] = []
        row_types: List[str] = []
        for col in range(k):
            stack_ids = stacks_ids[col]
            stack_types = stacks_types[col]
            gap = H - len(stack_ids)  # empty rows at the TOP of this column
            if h < gap:
                row_ids.append(None)
                row_types.append("")
            else:
                local = h - gap
                row_ids.append(int(stack_ids[local]))
                row_types.append(str(stack_types[local]))
        matrix_ids.append(row_ids)
        matrix_types.append(row_types)

    dbg.update({
        "built": True,
        "rows": int(H),
        "centers": centers.tolist(),
        "stacks_sizes": [len(s) for s in stacks_ids],
    })
    return matrix_ids, matrix_types, dbg


# --------------------------------------------------------------------
# Params
# --------------------------------------------------------------------

@dataclass
class Params:
    spread_mode: str = "mad"

    # slant gating
    slant_corr_thresh: float = 0.25
    slant_xspan_factor: float = 0.60

    # method B (layer cluster)
    eps_factor: float = 0.35
    gap_ratio_thresh: float = 0.55

    # sanity
    max_boxes_per_layer: int = 5

    # width typing
    width_ratio_min: float = 1.20
    width_sep_mult: float = 2.0

    # middle-front-or-back detector (3-column with perspective offset,
    # either direction)
    middle_front_back_min_per_col: int = 3
    middle_front_back_area_ratio: float = 1.18
    middle_front_back_w_ratio: float = 1.10
    middle_front_back_h_ratio: float = 1.05
    # min gap between adjacent cluster centers (as a fraction of the
    # median box width). Rejects false positives where k=3 splits the
    # cx-noise band of wide single-row detections into 3 artificial
    # sub-clusters. 0.5 = "boxes would have to overlap by 50%" -- not
    # physical for two distinct columns.
    middle_front_back_cluster_gap_min_frac: float = 0.5


# --------------------------------------------------------------------
# Per-side analysis
# --------------------------------------------------------------------

def _detect_layers(df: pd.DataFrame, v_signal: np.ndarray, median_h: float, params: Params) -> List[List[int]]:
    res = detect_layers_cluster(
        v_signal, median_h,
        eps_factor=params.eps_factor,
        gap_ratio_thresh=params.gap_ratio_thresh,
    )
    return layers_from_labels(res["labels"], v_signal)


def analyze_pallet(
    detections_path: str,
    image_path: Optional[str] = None,
    params: Params = Params(),
) -> Dict[str, Any]:
    df = load_detections(detections_path)
    df["w"] = df["x2"] - df["x1"]
    df["h"] = df["y2"] - df["y1"]
    df["cx"] = (df["x1"] + df["x2"]) / 2.0
    df["cy"] = (df["y1"] + df["y2"]) / 2.0

    # Width typing first (used by both matrix builders)
    type_labels, width_info = label_width_types(
        df,
        ratio_min=params.width_ratio_min,
        sep_mult=params.width_sep_mult,
        spread_mode=params.spread_mode,
    )
    df["type_label"] = type_labels

    # Middle-front-or-back detection (3-column perspective, either dir)
    middle_front_back, mf_dbg = detect_middle_front_back(
        df,
        min_per_col=params.middle_front_back_min_per_col,
        area_ratio_thresh=params.middle_front_back_area_ratio,
        w_ratio_thresh=params.middle_front_back_w_ratio,
        h_ratio_thresh=params.middle_front_back_h_ratio,
        cluster_gap_min_frac=params.middle_front_back_cluster_gap_min_frac,
        spread_mode=params.spread_mode,
    )

    # Build the right matrix for this side
    if middle_front_back:
        matrix_ids, matrix_types, col_dbg = build_matrix_from_columns(df, k=3, n_init=12)
        if matrix_ids is None:
            # Fallback to layer build if column kmeans somehow failed.
            middle_front_back = False
            mf_dbg = {**mf_dbg, "demoted_reason": "column_build_failed", "column_debug": col_dbg}

    if not middle_front_back:
        H = get_image_height(image_path, df)
        median_h = float(np.median(df["h"].to_numpy(dtype=float)))
        cx = df["cx"].to_numpy(dtype=float)
        cy = df["cy"].to_numpy(dtype=float)

        xspan = float(np.max(cx) - np.min(cx)) if cx.size else 0.0
        w_med = float(np.median(df["w"].to_numpy(dtype=float)))
        c = corr_abs(cx, cy)
        use_slant = (xspan > params.slant_xspan_factor * w_med) and (c >= params.slant_corr_thresh)

        # Pick best signal: raw cy or slant-corrected cy
        layers_raw = _detect_layers(df, cy, median_h, params)
        score_raw = score_layers(cy, layers_raw, params.spread_mode, params.max_boxes_per_layer)

        if use_slant:
            m, b = fit_line(cx, cy)
            cy_adj = cy - m * cx
            layers_adj = _detect_layers(df, cy_adj, median_h, params)
            score_adj = score_layers(cy_adj, layers_adj, params.spread_mode, params.max_boxes_per_layer)
            if score_adj["score"] > score_raw["score"]:
                chosen_layers = layers_adj
                chosen_tag = "slant_adj"
            else:
                chosen_layers = layers_raw
                chosen_tag = "raw_cy"
        else:
            chosen_layers = layers_raw
            chosen_tag = "raw_cy"

        matrix_ids, matrix_types = build_matrix_from_layers(df, chosen_layers)
        method_used = f"layers::{chosen_tag}"
        layer_dbg = {"H": H, "median_h": median_h, "xspan": xspan, "median_w": w_med,
                     "corr_abs_cx_cy": c, "slant_used": bool(use_slant)}
    else:
        method_used = "middle_front_back_columns"
        layer_dbg = {}

    return {
        "num_layers": len(matrix_ids),
        "matrix_ids": matrix_ids,
        "matrix_types": matrix_types,
        "method_used": method_used,
        "middle_front_back": bool(middle_front_back),
        "width_mode": width_info["width_mode"],
        "debug": {
            "middle_front_back_debug": mf_dbg,
            "layer_debug": layer_dbg,
            "width_debug": width_info.get("width_debug"),
            "params": params.__dict__,
        },
    }


# --------------------------------------------------------------------
# Side-code mapping & file pairing (unchanged from V8/V9)
# --------------------------------------------------------------------

_SIDE_CODE_TO_NAME: Dict[str, str] = {
    "152_0": "Side1",   # front
    "152_90": "Side2",  # left
    "122_0": "Side3",   # back
    "122_90": "Side4",  # right
    "245_0": "Side5",   # top1
    "245_90": "Side6",  # top2
}
_ORDERED_CODES: List[str] = ["152_0", "152_90", "122_0", "122_90", "245_0", "245_90"]
_ORDERED_SIDES: List[str] = [_SIDE_CODE_TO_NAME[c] for c in _ORDERED_CODES]

# Stack-view sides: rows in their matrices represent vertical stack layers.
# Top-view sides (Side5, Side6) photograph the pallet from above; their "rows"
# are footprint rows, not stack layers, so grid-based rules about layers and
# row-width consistency don't apply to them.
_STACK_VIEW_SIDES = frozenset({"Side1", "Side2", "Side3", "Side4"})
_STACK_VIEW_ORDER = ("Side1", "Side2", "Side3", "Side4")  # clockwise


# --------------------------------------------------------------------
# Grid-based per-layer box count (uses the pallet's own bottom layer
# as the standard since grid pallets have uniform layers).
# --------------------------------------------------------------------

def compute_grid_box_count_per_layer(
    matrices_by_side: Dict[str, List[List[Any]]],
) -> Dict[str, Any]:
    """For a grid-based pallet, derive per-layer box capacity from the
    bottom layer and mark each layer as full (capacity) or different
    from bottom (-1).

    Matrices are top->bottom, so each side's last row is its view of
    the bottom layer. Capacity = (front-facing width) * (left-facing
    depth), where:
      - front_width = max(|Side1[-1]|, |Side3[-1]|)
      - depth       = max(|Side2[-1]|, |Side4[-1]|)
    Max is used instead of min to be robust against single-side
    under-detection.

    A layer matches the bottom iff every available side has, at that
    height, a row whose length equals the side's own bottom-row length.

    Output ``box_count_per_layer`` is bottom->top, length =
    max(len(SideK)) across the four sides. -1 marks a layer that
    differs from the bottom. There is no -99 sentinel: grid uses the
    pallet's own bottom layer as the standard so nothing is "beyond
    max".
    """
    sides: Dict[str, List[List[Any]]] = {
        s: list(matrices_by_side.get(s, [])) for s in _STACK_VIEW_ORDER
    }
    present_lens = [len(v) for v in sides.values() if len(v) > 0]
    if not present_lens:
        return {
            "box_count_per_layer": [],
            "per_layer_capacity": 0,
            "front_width": 0,
            "depth": 0,
            "reason": "no_stack_view_sides",
        }

    front_lens = [len(sides[s][-1]) for s in ("Side1", "Side3") if sides[s]]
    depth_lens = [len(sides[s][-1]) for s in ("Side2", "Side4") if sides[s]]
    front_width = max(front_lens) if front_lens else 0
    depth = max(depth_lens) if depth_lens else 0
    capacity = front_width * depth

    N = max(present_lens)
    box_count: List[int] = []
    for i in range(N):  # i=0 is bottom, i=N-1 is top
        matched = True
        for s_name in _STACK_VIEW_ORDER:
            mat = sides[s_name]
            m = len(mat)
            if m == 0:
                continue  # side not detected; don't penalize
            bottom_len = len(mat[-1])
            row_idx = m - 1 - i
            if row_idx < 0:
                # this side is shorter than i; layer not represented here
                matched = False
                break
            if len(mat[row_idx]) != bottom_len:
                matched = False
                break
        box_count.append(capacity if matched else -1)

    return {
        "box_count_per_layer": box_count,
        "per_layer_capacity": capacity,
        "front_width": front_width,
        "depth": depth,
        "bottom_lens_by_side": {
            s: (len(sides[s][-1]) if sides[s] else None)
            for s in _STACK_VIEW_ORDER
        },
    }

_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
_DET_EXTS = (".csv", ".xlsx", ".xls")


def _extract_side_code_from_name(filename: str) -> Optional[str]:
    base = os.path.basename(filename)
    for code in _ORDERED_CODES:
        if re.search(rf"(?:^|[^0-9]){re.escape(code)}(?:[^0-9]|$)", base):
            return code
    m = re.search(r"(?:^|[^0-9])(\d{2,3}_\d{1,2})(?:[^0-9]|$)", base)
    return m.group(1) if m else None


def _find_files_containing_id(root_dir: str, pallet_id: str) -> Tuple[List[str], List[str]]:
    pid = str(pallet_id).lower()
    dets: List[str] = []
    imgs: List[str] = []
    for dirpath, _dn, filenames in os.walk(root_dir):
        for fn in filenames:
            fn_low = fn.lower()
            if pid not in fn_low:
                continue
            # The Batch-2 folder contains *_depth_raw.csv / *_depth_corrected.csv
            # alongside the YOLO detection CSVs. Those aren't detections;
            # skip them so analyze_pallet doesn't try to parse them.
            if "depth" in fn_low and fn_low.endswith(".csv"):
                continue
            full = os.path.join(dirpath, fn)
            if full.lower().endswith(_DET_EXTS):
                dets.append(full)
            elif full.lower().endswith(_IMAGE_EXTS):
                imgs.append(full)
    return dets, imgs


def _normalize_stem(stem: str) -> str:
    s = stem.lower()
    s = re.sub(r"(?:_box_coord|_boxcoords|_box_coordinates|_boxes|_bbox|_bboxes)$", "", s)
    s = re.sub(r"(?:_det|_detection|_pred|_result|_results|_label|_labels)$", "", s)
    s = re.sub(r"(?:_img|_image)$", "", s)
    s = re.sub(r"__+", "_", s)
    return s


def _pair_detection_with_image(detection_path: str, image_paths: List[str]) -> Optional[str]:
    det_dir = os.path.dirname(detection_path)
    det_stem = _normalize_stem(os.path.splitext(os.path.basename(detection_path))[0])
    same_dir = [p for p in image_paths if os.path.dirname(p) == det_dir]

    def exact(cands):
        for p in cands:
            if _normalize_stem(os.path.splitext(os.path.basename(p))[0]) == det_stem:
                return p
        return None

    def prefix(cands):
        for p in cands:
            s = _normalize_stem(os.path.splitext(os.path.basename(p))[0])
            if s.startswith(det_stem) or det_stem.startswith(s):
                return p
        return None

    return exact(same_dir) or prefix(same_dir) or exact(image_paths) or prefix(image_paths)


# --------------------------------------------------------------------
# Grid-based decision (operates on NORMAL sides only — caller filters)
# --------------------------------------------------------------------

_TOP_LAYERS_INCOMPLETE_ALLOWANCE = 2  # top N layers may be incomplete; excluded from row-width consistency check


def _row_widths_consistent(mat: List[List[Any]], top_skip: int = _TOP_LAYERS_INCOMPLETE_ALLOWANCE) -> Tuple[bool, Optional[List[int]]]:
    """
    Check that row widths in the 'stable' portion of a side matrix are equal.
    The 'stable' portion is everything except the top `top_skip` layers
    (rows are bottom->top, so we drop the last `top_skip`).
    Returns (consistent, stable_row_lens). stable_row_lens is None if the side
    is too short to have any stable rows (then we treat as 'no evidence' = True).
    """
    if not mat:
        return True, None
    n = len(mat)
    if n <= top_skip:
        return True, None  # entirely within incomplete-top zone; no stable info
    stable = mat[: n - top_skip]
    lens = [len(r) if isinstance(r, list) else 0 for r in stable]
    return (max(lens) - min(lens) == 0), lens


def decide_grid_based(matrices_by_side: Dict[str, List[List[Any]]]) -> Dict[str, Any]:
    """
    Pure grid-based check, no middle-front-back handling.
    Caller MUST exclude middle-front-back sides before calling, OR short-
    circuit gridbased=1 when any side is middle-front-back (per domain rule).

    Rules:
      1. At least one side has >=3 columns (max row length >=3).
      2. At least 2 sides have >=3 layers (rows).
      3. Layer count dispersion across sides is small (median absolute deviation <=1.5)
         AND median layer count >=2.
      4. Opposite-side pairs (Side1<->Side3, Side2<->Side4) are similar in shape:
         |row_diff|<=1 and |med_col_diff|<=1 for at least half of pairs.
      5. Per-side row-width consistency in the stable portion (all rows except
         the top 2, which may be incomplete). At least 2 sides must pass.
         Sides with <=2 rows are skipped (no stable info).
    Decision: gridbased = rule4 AND rule5 AND (rule1 OR rule2 OR rule3).
    """
    def stats(side: str):
        mat = matrices_by_side.get(side) or []
        row_lens = [len(r) if isinstance(r, list) else 0 for r in mat]
        consistent, stable_lens = _row_widths_consistent(mat)
        return {
            "n_rows": len(mat),
            "row_lens": row_lens,
            "max_cols": max(row_lens) if row_lens else 0,
            "med_cols": int(np.median(row_lens)) if row_lens else 0,
            "stable_row_lens": stable_lens,
            "row_widths_consistent": bool(consistent),
        }

    sides = list(matrices_by_side.keys())
    if not sides:
        return {"gridbased": 0, "reason": "no_sides", "side_stats": {}}

    stats_all = {s: stats(s) for s in sides}

    rule1 = any(v["max_cols"] >= 3 for v in stats_all.values())
    rule2 = sum(1 for v in stats_all.values() if v["n_rows"] >= 3) >= 2

    nrows = [v["n_rows"] for v in stats_all.values()]
    med = float(np.median(nrows))
    disp = float(np.median([abs(x - med) for x in nrows]))
    rule3 = (disp <= 1.5) and (med >= 2)

    failed_pairs: List[str] = []
    similar = total = 0
    for a, b in [("Side1", "Side3"), ("Side2", "Side4")]:
        if a not in stats_all or b not in stats_all:
            continue
        sa, sb = stats_all[a], stats_all[b]
        total += 1
        if abs(sa["n_rows"] - sb["n_rows"]) <= 1 and abs(sa["med_cols"] - sb["med_cols"]) <= 1:
            similar += 1
        else:
            failed_pairs.append(
                f"{a} vs {b}: n_rows {sa['n_rows']} vs {sb['n_rows']}, "
                f"med_cols {sa['med_cols']} vs {sb['med_cols']}"
            )
    pair_ratio = (similar / total) if total else 0.0
    rule4 = pair_ratio >= 0.5

    # Rule 5: per-side row-width consistency in the stable portion.
    # Only count sides that actually have stable info.
    sides_with_stable = [s for s, v in stats_all.items() if v["stable_row_lens"] is not None]
    sides_consistent = [s for s in sides_with_stable if stats_all[s]["row_widths_consistent"]]
    failed_consistency_sides = [s for s in sides_with_stable if not stats_all[s]["row_widths_consistent"]]
    rule5 = len(sides_consistent) >= 2

    gridbased = int(rule4 and rule5 and (rule1 or rule2 or rule3))
    if gridbased:
        reason = "ok"
    else:
        failed = []
        if not rule4:
            failed.append("rule4_pairwise_similarity_failed")
        if not rule5:
            failed.append("rule5_row_widths_inconsistent")
        if not (rule1 or rule2 or rule3):
            failed.append("no_supporting_rule1_2_3")
        reason = " & ".join(failed) if failed else "undetermined"

    return {
        "gridbased": gridbased,
        "reason": reason,
        "rule1_any_side_many_columns": bool(rule1),
        "rule2_multiple_sides_have_3plus_rows": bool(rule2),
        "rule3_rowcount_dispersion_small": bool(rule3),
        "rule4_pairwise_similarity_ratio": float(pair_ratio),
        "rule5_row_widths_consistent_sides": sides_consistent,
        "failed_pairs": failed_pairs,
        "failed_consistency_sides": failed_consistency_sides,
        "side_stats": stats_all,
    }


# --------------------------------------------------------------------
# Top-level orchestration
# --------------------------------------------------------------------

def build_pallet_side_matrices(
    pallet_id: int | str,
    root_dir: str,
    params: Optional[Params] = None,
) -> Dict[str, Any]:
    pallet_id_str = str(pallet_id)
    params = params or Params()

    det_paths, img_paths = _find_files_containing_id(root_dir, pallet_id_str)

    matrices: Dict[str, List[List[str]]] = {}
    matrix_ids_by_side: Dict[str, List[List[Optional[int]]]] = {}
    debug_by_side: Dict[str, Any] = {}
    side_codes_found: Dict[str, str] = {}

    for det in sorted(det_paths):
        code = _extract_side_code_from_name(det)
        if not code:
            continue
        side_name = _SIDE_CODE_TO_NAME.get(code)
        if not side_name:
            continue

        img = _pair_detection_with_image(det, img_paths)
        res = analyze_pallet(det, image_path=img, params=params)

        matrices[side_name] = res["matrix_types"]
        matrix_ids_by_side[side_name] = res["matrix_ids"]
        side_codes_found[side_name] = code
        debug_by_side[side_name] = {
            "detections_path": det,
            "image_path": img,
            "side_code": code,
            "num_layers": res["num_layers"],
            "method_used": res["method_used"],
            "middle_front_back": res["middle_front_back"],
            "width_mode": res["width_mode"],
            "debug": res["debug"],
        }

    sides_found = [s for s in _ORDERED_SIDES if s in matrices]
    matrices_ordered = {s: matrices[s] for s in sides_found}
    matrix_ids_ordered = {s: matrix_ids_by_side[s] for s in sides_found}

    sides_middle_front_back = [
        s for s in sides_found if debug_by_side[s]["middle_front_back"]
    ]

    # Domain rule: middle_front_back implies grid-based.
    if sides_middle_front_back:
        grid_info = {
            "gridbased": 1,
            "reason": "middle_front_back_implies_grid",
            "sides_middle_front_back": sides_middle_front_back,
        }
    else:
        # Grid-based decision uses ONLY stack-view sides (Side1-4).
        # Top-view sides (Side5, Side6) are still analyzed and kept in the
        # full result dict, but their rows/cols don't represent stack
        # structure and would corrupt the layer-based rules.
        stack_matrices = {
            s: matrices_ordered[s] for s in sides_found if s in _STACK_VIEW_SIDES
        }
        grid_info = decide_grid_based(stack_matrices)
        grid_info["sides_middle_front_back"] = []
        grid_info["sides_evaluated_for_grid"] = list(stack_matrices.keys())

    # For grid-based pallets, also compute the per-layer box count
    # against the pallet's own bottom layer.
    if grid_info.get("gridbased") == 1:
        stack_matrices_for_count = {
            s: matrices_ordered[s] for s in sides_found if s in _STACK_VIEW_SIDES
        }
        grid_info.update(compute_grid_box_count_per_layer(stack_matrices_for_count))

    return {
        "pallet_id": pallet_id_str,
        "root_dir": root_dir,
        "params": asdict(params),
        "sides_found": sides_found,
        "matrices_by_side": matrices_ordered,
        "matrix_ids_by_side": matrix_ids_ordered,
        "side_codes_found": side_codes_found,
        "middle_front_back_pallet": bool(sides_middle_front_back),
        "sides_middle_front_back": sides_middle_front_back,
        "grid_info": grid_info,
        "debug_by_side": debug_by_side,
        "num_detection_files_found": len(det_paths),
        "num_image_files_found": len(img_paths),
    }


# --------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------

def main(
    pallet_id: int | str | None = None,
    root_dir: str | None = None,
    argv: Optional[List[str]] = None,
) -> Dict[str, Any]:
    if argv is None:
        argv = sys.argv[1:]
    if argv or pallet_id is None or root_dir is None:
        p = argparse.ArgumentParser(description="Scan a folder for a pallet id and build per-side matrices.")
        p.add_argument("pallet_id")
        p.add_argument("root_dir")
        args = p.parse_args(argv)
        pallet_id = args.pallet_id
        root_dir = args.root_dir

    result = build_pallet_side_matrices(pallet_id=pallet_id, root_dir=root_dir, params=Params())
    print(json.dumps(
        {k: v for k, v in result.items() if k != "debug_by_side"},  # debug is large; omit from CLI print
        indent=2,
        default=str,
    ))
    return result


if __name__ == "__main__":
    # Quick IDE-run default: read from .env's PALLET_DATA_ROOT. Override
    # by passing CLI args (pallet_id, root_dir).
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    main_result = main(
        #pallet_id="1768240129",  # middle-front-back
        pallet_id="1768351915", #non grid
        # pallet_id ="1768355562", # grid
        root_dir=os.environ.get("PALLET_DATA_ROOT", "").strip(),
    )

    print("\nMatrices by side:")
    for side, mat in (main_result.get("matrices_by_side") or {}).items():
        print(f"  {side}: {mat}")

    gi = main_result["grid_info"]
    print(f"\ngridbased={gi['gridbased']}  reason={gi['reason']}")
    print(f"middle_front_back_pallet={main_result['middle_front_back_pallet']}  "
          f"sides_middle_front_back={main_result['sides_middle_front_back']}")
