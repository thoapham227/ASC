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
from dataclasses import dataclass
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

    # YOLO's "no detection" placeholder row has x1=x2=y1=y2=0 -- not a
    # NaN, so dropna doesn't catch it. Drop any row whose bbox has zero
    # (or negative) width or height; those can't be real boxes and would
    # otherwise make a side look populated when it isn't, defeating the
    # UKN gate.
    df = df[(df["x2"] > df["x1"]) & (df["y2"] > df["y1"])].copy()

    if "id" not in df.columns:
        df["id"] = np.arange(len(df))
    return df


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

    # Preferred path: split the cy-gaps into "within-layer" (small) and
    # "between-layer" (large) modes and drop eps in the VALLEY between
    # them. This is derived purely from the box centers -- it deliberately
    # does NOT use the bounding-box height. Boxes are oversized, so
    # median_h is ~2x the true layer spacing; the old eps_h floor
    # (max(eps_h, 1.5*d25)) overshot the real inter-layer gap and made the
    # greedy clusterer chain a slightly-high box (e.g. a perspective-tilted
    # right-column box) up into the layer above. The valley sits safely
    # between the largest within-layer gap and the smallest between-layer
    # gap, so ordinary within-layer tilt no longer triggers a false merge.
    ok, gap_dbg, gap_labels = decide_two_type(dif, ratio_min=1.8, sep_mult=1.5, spread_mode="mad")
    if ok and gap_labels is not None:
        within = dif[gap_labels == 0]
        between = dif[gap_labels == 1]
        eps = 0.5 * (float(within.max()) + float(between.min()))
        gap_mode = "gap_valley"
    elif gap_ratio < gap_ratio_thresh:
        # Bimodal-looking but the two-mode split wasn't confident: keep the
        # legacy formula so pallets that already work are unaffected.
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


# --------------------------------------------------------------------
# Middle-front detection (strict)
# --------------------------------------------------------------------

def detect_middle_front_back(
    df: pd.DataFrame,
    min_per_col: int = 1,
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

    Minimum 4 boxes per side: a 3-bottom + 1-partial-top layout is the
    smallest physically valid middle-front-back signal. Below that
    there's no 3-column structure to detect.
    """
    if len(df) < 4:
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
    side_area_max = max(left["area_med"], right["area_med"])
    side_area_min = min(left["area_med"], right["area_med"])
    side_w_max = max(left["w_med"], right["w_med"])
    side_w_min = min(left["w_med"], right["w_med"])
    side_h_max = max(left["h_med"], right["h_med"])
    side_h_min = min(left["h_med"], right["h_med"])

    # Consensus test: a real depth offset shrinks/grows the middle
    # column's area, width AND height together. So instead of a single
    # hard area gate (brittle -- a mild offset can miss it by a hair while
    # w/h clearly agree), we require:
    #   1. the middle is the UNANIMOUS extreme -- larger than both sides on
    #      every dimension (front) or smaller on every dimension (back), and
    #   2. at least 2 of the 3 per-dimension ratios clear their (gentle)
    #      thresholds.
    # The balanced-columns and gap_to_width guards above already ensure
    # this only runs on three genuinely separated, evenly-stacked columns,
    # so the softer bars can't fire on a uniform side split by noise.
    min_votes = 2

    # Front case (middle bigger than both sides on area / w / h).
    area_ratio_front = mid["area_med"] / (side_area_max + 1e-9)
    w_ratio_front = mid["w_med"] / (side_w_max + 1e-9)
    h_ratio_front = mid["h_med"] / (side_h_max + 1e-9)
    front_unanimous = (
        mid["area_med"] >= side_area_max
        and mid["w_med"] >= side_w_max
        and mid["h_med"] >= side_h_max
    )
    front_votes = (
        int(area_ratio_front >= area_ratio_thresh)
        + int(w_ratio_front >= w_ratio_thresh)
        + int(h_ratio_front >= h_ratio_thresh)
    )
    front_ok = front_unanimous and front_votes >= min_votes

    # Back case (middle smaller than both sides) -- mirror of front.
    area_ratio_back = side_area_min / (mid["area_med"] + 1e-9)
    w_ratio_back = side_w_min / (mid["w_med"] + 1e-9)
    h_ratio_back = side_h_min / (mid["h_med"] + 1e-9)
    back_unanimous = (
        mid["area_med"] <= side_area_min
        and mid["w_med"] <= side_w_min
        and mid["h_med"] <= side_h_min
    )
    back_votes = (
        int(area_ratio_back >= area_ratio_thresh)
        + int(w_ratio_back >= w_ratio_thresh)
        + int(h_ratio_back >= h_ratio_thresh)
    )
    back_ok = back_unanimous and back_votes >= min_votes

    flag = bool(front_ok or back_ok)
    direction = "front" if front_ok else ("back" if back_ok else "none")

    dbg = {
        "centers": centers.tolist(),
        "counts": counts,
        "direction": direction,
        "front_votes": front_votes,
        "back_votes": back_votes,
        "min_votes": min_votes,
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

    # layer cluster (eps is chosen from the cy-gap valley; these only
    # feed the degenerate fallback in detect_layers_cluster)
    eps_factor: float = 0.35
    gap_ratio_thresh: float = 0.55

    # width typing
    width_ratio_min: float = 1.20
    width_sep_mult: float = 2.0

    # middle-front-or-back detector (3-column with perspective offset,
    # either direction)
    middle_front_back_min_per_col: int = 1
    # Per-dimension outlier bars for the middle column. Gentle, because
    # detect_middle_front_back now requires the middle to be the unanimous
    # extreme on all three dims AND to clear >=2 of these bars (consensus),
    # rather than passing a single hard area gate.
    middle_front_back_area_ratio: float = 1.10
    middle_front_back_w_ratio: float = 1.05
    middle_front_back_h_ratio: float = 1.05
    # min gap between adjacent cluster centers (as a fraction of the
    # median box width). Rejects false positives where k=3 splits the
    # cx-noise band of wide single-row detections into 3 artificial
    # sub-clusters. 0.5 = "boxes would have to overlap by 50%" -- not
    # physical for two distinct columns.
    middle_front_back_cluster_gap_min_frac: float = 0.5

    # background-pallet removal (stack-view sides only): a pallet standing
    # behind this one shows dramatically shorter boxes, leaving a large
    # multiplicative jump in the sorted box heights. Split at the biggest
    # jump and keep the taller group only when the jump is at least this
    # ratio. Within-pallet height varies only by perspective (<=~1.3x incl.
    # top-thinning), well under this bar; distant pallets are >=1.6x.
    background_height_ratio: float = 1.5

    # background-pallet removal by cx aisle (stack sides, after the height
    # filter). Catches a pallet standing off to one side, whose boxes the
    # height filter misses (they aren't shorter). A separate pallet sits
    # beyond an empty aisle -- an x-strip covered by NO box. We measure
    # empty space between box EDGES (not centre spacing) so mixing w/l
    # facings can't fool it: within a pallet, adjacent columns' boxes touch
    # or overlap in x regardless of orientation, leaving no strip.
    #   background_cx_empty_frac      -- aisle must be >= this * median box
    #     width to count (1.0 = "a whole box could fit in the empty gap").
    #     Raise it to be stricter (remove fewer); lower to be more
    #     aggressive.
    #   background_cx_minority_max_frac -- only the smaller side of the
    #     aisle is dropped, and only if it's <= this fraction of all boxes,
    #     so a roughly-even split (e.g. two real pallets) is never cut.
    background_cx_empty_frac: float = 1.0
    background_cx_minority_max_frac: float = 0.34


# --------------------------------------------------------------------
# Per-side analysis
# --------------------------------------------------------------------

def _drop_background_boxes(df: pd.DataFrame, ratio_thresh: float) -> Tuple[pd.DataFrame, List[int]]:
    """Remove detections belonging to a pallet standing behind this one.

    A distant pallet's boxes appear much shorter, so the sorted box
    heights show one big multiplicative jump between the near (real) boxes
    and the far ones. Split at that jump and keep the taller group.

    Only valid on stack-view sides: there box height is the true vertical
    box height (orientation-invariant, since every box stands the same
    height regardless of its w/l facing). On top-view (ceiling) images box
    height flips with box orientation and this would false-trigger.

    Returns ``(kept_df, dropped_ids)``.
    """
    if len(df) < 2:
        return df, []
    h = df["h"].to_numpy(dtype=float)
    hs = np.sort(h)
    ratios = hs[1:] / np.maximum(hs[:-1], 1e-9)
    i = int(np.argmax(ratios))
    if float(ratios[i]) < ratio_thresh:
        return df, []
    cut = 0.5 * (hs[i] + hs[i + 1])
    keep = df["h"] >= cut
    dropped_ids = df.loc[~keep, "id"].astype(int).tolist()
    return df[keep].copy(), dropped_ids


def _drop_edge_background_by_cx(
    df: pd.DataFrame, empty_frac: float, minority_max_frac: float,
) -> Tuple[pd.DataFrame, List[int]]:
    """Remove a pallet standing off to one side (catches "near-background"
    boxes the height filter misses because they aren't shorter).

    A side-offset pallet sits beyond an empty **aisle** -- a vertical strip
    of the image covered by NO box. We look for the widest such strip. This
    measures empty space between box *edges*, not centre spacing, so mixed
    w/l facings can't create a false aisle: within a pallet, adjacent
    columns' boxes touch or overlap in x whatever their orientation.

    Only the smaller side of the aisle is dropped, and only when the aisle
    is at least ``empty_frac * median_box_width`` wide and that side is a
    clear minority -- biased toward keeping background over cutting a real
    box. Returns ``(kept_df, dropped_ids)``.
    """
    n = len(df)
    if n < 4:
        return df, []
    median_w = float((df["x2"] - df["x1"]).median())
    b = df[["x1", "x2"]].to_numpy(dtype=float)
    b = b[np.argsort(b[:, 0])]  # sort by left edge

    # Sweep left→right tracking the running max right-edge; a gap opens
    # wherever the next box starts beyond everything seen so far.
    run = b[0, 1]
    best_gap, gap_start, gap_end = 0.0, None, None
    for k in range(1, len(b)):
        if b[k, 0] > run:
            g = b[k, 0] - run
            if g > best_gap:
                best_gap, gap_start, gap_end = g, run, b[k, 0]
        run = max(run, b[k, 1])

    if best_gap < empty_frac * median_w:
        return df, []

    left = df[df["x2"] <= gap_start]   # boxes entirely left of the aisle
    right = df[df["x1"] >= gap_end]    # boxes entirely right of the aisle
    minority = left if len(left) <= len(right) else right
    if len(minority) / n > minority_max_frac:
        return df, []  # not a clear edge minority -- don't cut
    dropped_ids = minority["id"].astype(int).tolist()
    return df.drop(minority.index).copy(), dropped_ids


def analyze_pallet(
    detections_path: str,
    image_path: Optional[str] = None,
    params: Params = Params(),
    drop_background: bool = False,
    force_middle_front_back: bool = False,
) -> Dict[str, Any]:
    df = load_detections(detections_path)

    # Empty df (no real detections — every row was a zero-bbox placeholder
    # or NaN). Skip the stats pipeline entirely; downstream the UKN gate
    # in build_pallet_side_matrices catches sides with empty matrices.
    # This also silences "Mean of empty slice" RuntimeWarnings that
    # np.median / np.max would emit on the empty arrays below.
    if len(df) == 0:
        return {
            "num_layers": 0,
            "matrix_ids": [],
            "matrix_types": [],
            "method_used": "empty_detections",
            "middle_front_back": False,
            "width_mode": "single",
            "debug": {
                "middle_front_back_debug": {"reason": "empty_detections"},
                "layer_debug": {},
                "width_debug": {"reason": "empty_detections"},
            },
        }

    df["w"] = df["x2"] - df["x1"]
    df["h"] = df["y2"] - df["y1"]
    df["cx"] = (df["x1"] + df["x2"]) / 2.0
    df["cy"] = (df["y1"] + df["y2"]) / 2.0

    # Drop boxes from other pallets (stack sides only): first a pallet
    # behind this one (shorter boxes -> height gap), then a pallet off to
    # one side (empty cx aisle).
    background_dropped: List[int] = []
    if drop_background:
        df, dropped_h = _drop_background_boxes(df, params.background_height_ratio)
        df, dropped_cx = _drop_edge_background_by_cx(
            df, params.background_cx_empty_frac, params.background_cx_minority_max_frac,
        )
        background_dropped = dropped_h + dropped_cx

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

    # Cross-side inference: if a paired opposite side fired MFB, this side
    # views the same middle-column depth offset and should use the column
    # build too. The offset can look much milder from the opposite camera
    # and fall under the outlier vote, so honor MFB here -- but only when
    # this side is structurally eligible (reached the vote stage: three
    # balanced columns with a real gap). mf_dbg carries a "direction" key
    # only when those structural guards passed.
    if force_middle_front_back and not middle_front_back and "direction" in mf_dbg:
        middle_front_back = True
        mf_dbg = {**mf_dbg, "forced_by_cross_side": True}

    # Build the right matrix for this side
    if middle_front_back:
        matrix_ids, matrix_types, col_dbg = build_matrix_from_columns(df, k=3, n_init=12)
        if matrix_ids is None:
            # Fallback to layer build if column kmeans somehow failed.
            middle_front_back = False
            mf_dbg = {**mf_dbg, "demoted_reason": "column_build_failed", "column_debug": col_dbg}

    if not middle_front_back:
        median_h = float(np.median(df["h"].to_numpy(dtype=float)))
        cy = df["cy"].to_numpy(dtype=float)

        # Layer clustering on the box centers (cy). eps is chosen from the
        # cy-gap valley inside detect_layers_cluster -- never from the
        # (oversized) bounding-box height.
        cluster = detect_layers_cluster(
            cy, median_h,
            eps_factor=params.eps_factor,
            gap_ratio_thresh=params.gap_ratio_thresh,
        )
        chosen_layers = layers_from_labels(cluster["labels"], cy)
        matrix_ids, matrix_types = build_matrix_from_layers(df, chosen_layers)
        method_used = "layers"
        layer_dbg = {
            "median_h": median_h,
            "eps": cluster["eps"],
            "gap_mode": cluster["gap_mode"],
        }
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
            "background_dropped": background_dropped,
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

# Adaptive top-skip: top layers are often partial and shouldn't be held to
# the same per-layer uniformity standard as the rest of the stack.
#   layers >= 3 -> skip top 2 (canonical Lexington partial zone)
#   layers == 2 -> skip top 1
#   layers <= 1 -> skip 0 (nothing to skip; the whole side is the bottom)
def _adaptive_top_skip(n_layers: int) -> int:
    if n_layers >= 3:
        return 2
    if n_layers == 2:
        return 1
    return 0


# Tolerance (in box count) for opposite-side pair agreement. ±1 forgives
# YOLO missing or double-detecting a single box on one of two paired sides.
_PAIR_LEN_TOL = 1
_PAIR_NROWS_TOL = 1


def _per_side_consistent(mat: List[List[Any]]) -> Tuple[bool, bool, List[int]]:
    """Rule A per side: in the non-exception (stable) rows, every row has
    the same box count.

    Returns ``(has_evidence, consistent, stable_lens)``:
      - has_evidence: True iff there is at least one stable (non-exception)
        row to inspect. A side with no evidence neither passes nor fails;
        it just doesn't vote.
      - consistent: max(stable_lens) == min(stable_lens). Undefined (True)
        when has_evidence is False.
      - stable_lens: box counts of the stable rows (bottom-aligned).
    """
    n = len(mat)
    if n == 0:
        return False, True, []
    skip = _adaptive_top_skip(n)
    stable = mat[skip:]  # matrices are top->bottom, so skip drops top rows
    if not stable:
        return False, True, []
    lens = [len(r) if isinstance(r, list) else 0 for r in stable]
    return True, (max(lens) - min(lens) == 0), lens


def _pair_agrees(matA: List[List[Any]], matB: List[List[Any]]) -> Tuple[bool, Dict[str, Any]]:
    """Rule B per pair: the two opposite sides agree per-layer in box count
    within ±1, in the bottom-aligned stable portion.

    A pair only agrees when:
      - both sides exist (non-empty matrix)
      - |n_rows_A - n_rows_B| <= _PAIR_NROWS_TOL
      - for every layer in the bottom-aligned stable block (skip the top
        of the shorter side per ``_adaptive_top_skip``), per-row box
        counts differ by at most ``_PAIR_LEN_TOL``.

    A pair with no stable rows (both sides too short) passes vacuously -
    no evidence to reject on.
    """
    info: Dict[str, Any] = {"nA": len(matA), "nB": len(matB)}
    if not matA or not matB:
        info["reason"] = "one_or_both_sides_missing"
        return False, info
    if abs(len(matA) - len(matB)) > _PAIR_NROWS_TOL:
        info["reason"] = f"row_count_mismatch_>{_PAIR_NROWS_TOL}"
        return False, info

    common = min(len(matA), len(matB))
    skip = _adaptive_top_skip(common)
    stable_n = common - skip
    if stable_n <= 0:
        info["reason"] = "no_stable_rows_to_compare"
        return True, info  # vacuously pass

    # Bottom-aligned: take the last stable_n rows from each side.
    a_block = matA[-stable_n:]
    b_block = matB[-stable_n:]
    diffs = [abs(len(ra) - len(rb)) for ra, rb in zip(a_block, b_block)]
    info["per_row_diffs"] = diffs
    if any(d > _PAIR_LEN_TOL for d in diffs):
        info["reason"] = f"per_row_box_count_diff_>{_PAIR_LEN_TOL}"
        return False, info
    return True, info


def decide_grid_based(matrices_by_side: Dict[str, List[List[Any]]]) -> Dict[str, Any]:
    """Pure grid-based check, no middle-front-back handling.
    Caller MUST short-circuit gridbased=1 when any side is middle-front-
    back (per domain rule) before calling this.

    Two rules, both required:

      A. **Per-side internal consistency.** For each stack-view side, the
         non-exception rows (after adaptive top-skip) must all have the
         same box count. Sides with no stable rows (too short) abstain.
         Rule A passes iff no side with evidence is inconsistent.

      B. **Opposite-side pair agreement.** For Side1<->Side3 and
         Side2<->Side4: row counts within ±1, and per-row box counts
         within ±1 in the bottom-aligned stable block. Rule B passes
         iff at least half of the evaluable pairs agree.

    No minimum-size gate (1x1 stacks are valid grids). The detector also
    no longer requires "≥3 columns" or "≥3 rows" - small grids count.

    Decision: gridbased = ruleA AND ruleB.
    """
    def stats(side: str) -> Dict[str, Any]:
        mat = matrices_by_side.get(side) or []
        row_lens = [len(r) if isinstance(r, list) else 0 for r in mat]
        has_ev, consistent, stable_lens = _per_side_consistent(mat)
        return {
            "n_rows": len(mat),
            "row_lens": row_lens,
            "max_cols": max(row_lens) if row_lens else 0,
            "med_cols": int(np.median(row_lens)) if row_lens else 0,
            "stable_row_lens": stable_lens if has_ev else None,
            "has_evidence": bool(has_ev),
            "side_consistent": bool(consistent),
        }

    sides = list(matrices_by_side.keys())
    if not sides:
        return {"gridbased": 0, "reason": "no_sides", "side_stats": {}}

    stats_all = {s: stats(s) for s in sides}

    # Rule A: every side that has evidence must be internally consistent.
    sides_with_evidence = [s for s, v in stats_all.items() if v["has_evidence"]]
    sides_inconsistent = [s for s in sides_with_evidence if not stats_all[s]["side_consistent"]]
    rule_a = len(sides_inconsistent) == 0

    # Rule B: at least half of evaluable opposite pairs agree.
    pair_results: List[Dict[str, Any]] = []
    for a, b in [("Side1", "Side3"), ("Side2", "Side4")]:
        matA = matrices_by_side.get(a) or []
        matB = matrices_by_side.get(b) or []
        if not matA or not matB:
            continue  # pair not evaluable
        agrees, info = _pair_agrees(matA, matB)
        pair_results.append({"pair": f"{a}<->{b}", "agrees": bool(agrees), **info})

    # UKN path: no opposite pair could even be evaluated (neither
    # Side1<->Side3 nor Side2<->Side4 have both sides detected). Without
    # any cross-check we can't tell if the visible sides are reliable, so
    # the pallet is "unknown" -- distinct from non-grid. gridbased stays
    # 0 so existing downstream code treats it as non-grid until the
    # pipeline learns to handle UKN explicitly.
    if not pair_results:
        # Defensive: caller's UKN gate (build_pallet_side_matrices) should
        # already catch any pallet missing a stack-view side, so this path
        # is mostly unreachable. Kept for safety in case decide_grid_based
        # is invoked directly with degenerate input.
        return {
            "gridbased": -1,
            "status": "ukn",
            "reason": "ukn_no_evaluable_opposite_pairs",
            "rule_a_per_side_consistency": bool(rule_a),
            "rule_b_pair_agreement": False,
            "rule_b_pair_agreement_ratio": 0.0,
            "sides_inconsistent": sides_inconsistent,
            "pair_results": [],
            "side_stats": stats_all,
        }

    agreeing = sum(1 for p in pair_results if p["agrees"])
    pair_ratio = agreeing / len(pair_results)
    rule_b = pair_ratio >= 0.5

    gridbased = int(rule_a and rule_b)
    if gridbased:
        reason = "ok"
        status = "grid"
    else:
        failed = []
        if not rule_a:
            failed.append(f"rule_a_per_side_consistency_failed: {sides_inconsistent}")
        if not rule_b:
            failed.append(f"rule_b_pair_agreement_failed: {pair_ratio:.2f} ratio")
        reason = " & ".join(failed)
        status = "nongrid"

    return {
        "gridbased": gridbased,
        "status": status,
        "reason": reason,
        "rule_a_per_side_consistency": bool(rule_a),
        "rule_b_pair_agreement": bool(rule_b),
        "rule_b_pair_agreement_ratio": float(pair_ratio),
        "sides_inconsistent": sides_inconsistent,
        "pair_results": pair_results,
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
        # Background-pallet removal only on stack-view sides; on top-view
        # (ceiling) sides box height flips with orientation and would
        # false-trigger.
        res = analyze_pallet(
            det, image_path=img, params=params,
            drop_background=(side_name in _STACK_VIEW_SIDES),
        )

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

    # Cross-side MFB inference. Side1<->Side3 and Side2<->Side4 are
    # opposite views of the same physical structure. If one side of a pair
    # fired MFB but its partner didn't (the depth offset can look much
    # milder from the opposite camera and miss the outlier vote), re-run
    # the partner forcing MFB so both use the column build. The force only
    # takes effect if the partner is structurally eligible (three balanced
    # columns) -- otherwise analyze_pallet leaves it as a layer side.
    for a, b in (("Side1", "Side3"), ("Side2", "Side4")):
        for x, y in ((a, b), (b, a)):
            if x not in debug_by_side or y not in debug_by_side:
                continue
            if not debug_by_side[y]["middle_front_back"]:
                continue
            if debug_by_side[x]["middle_front_back"]:
                continue
            dx = debug_by_side[x]
            res_x = analyze_pallet(
                dx["detections_path"], image_path=dx["image_path"], params=params,
                drop_background=(x in _STACK_VIEW_SIDES),
                force_middle_front_back=True,
            )
            if res_x["middle_front_back"]:
                matrices[x] = res_x["matrix_types"]
                matrix_ids_by_side[x] = res_x["matrix_ids"]
                debug_by_side[x] = {
                    "detections_path": dx["detections_path"],
                    "image_path": dx["image_path"],
                    "side_code": dx["side_code"],
                    "num_layers": res_x["num_layers"],
                    "method_used": res_x["method_used"],
                    "middle_front_back": res_x["middle_front_back"],
                    "width_mode": res_x["width_mode"],
                    "debug": res_x["debug"],
                }

    sides_found = [s for s in _ORDERED_SIDES if s in matrices]
    matrices_ordered = {s: matrices[s] for s in sides_found}
    matrix_ids_ordered = {s: matrix_ids_by_side[s] for s in sides_found}

    sides_middle_front_back = [
        s for s in sides_found if debug_by_side[s]["middle_front_back"]
    ]

    # UKN gate: every stack-view side (Side1-4) must contribute at least
    # one detected box. If any of the four is missing from sides_found OR
    # has an empty matrix (CSV present but no boxes after analysis), we
    # don't have enough information to decide grid vs non-grid -- mark
    # the pallet UKN and skip all downstream rule evaluation. gridbased
    # stays 0 so existing consumers treat it as not-grid until the
    # pipeline learns to handle UKN explicitly.
    stack_sides_present = [s for s in sides_found if s in _STACK_VIEW_SIDES]
    stack_sides_with_boxes = [
        s for s in stack_sides_present if len(matrices_ordered.get(s) or []) > 0
    ]
    missing_or_empty_stack_sides = [
        s for s in _STACK_VIEW_ORDER if s not in stack_sides_with_boxes
    ]
    side_width_modes = {
        s: debug_by_side[s]["width_mode"] for s in stack_sides_present
    }

    if missing_or_empty_stack_sides:
        # UKN sentinel: gridbased == -1 distinguishes "unknown / insufficient
        # evidence" from gridbased=0 (non-grid). Downstream callers that
        # special-case UKN read this; legacy callers that only check
        # `gridbased == 1` (the grid branch) still behave correctly.
        grid_info = {
            "gridbased": -1,
            "status": "ukn",
            "reason": f"ukn_missing_stack_sides: {missing_or_empty_stack_sides}",
            "sides_middle_front_back": sides_middle_front_back,
            "side_width_modes": side_width_modes,
            "missing_or_empty_stack_sides": missing_or_empty_stack_sides,
        }
        return {
            "pallet_id": pallet_id_str,
            "root_dir": root_dir,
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

    # Negative check: with all 4 stack-view sides detected, if every one
    # split widths into w+l clusters (no 's' anywhere), the boxes really
    # are heterogeneous regardless of perspective. Reject grid even before
    # the MFB short-circuit. A single 's' on any side is enough to keep
    # the pallet grid-eligible -- angle noise can spuriously split a
    # uniform side into w/l on a single camera, but not on all four
    # simultaneously.
    all_sides_two_type = all(m == "two_type" for m in side_width_modes.values())

    if all_sides_two_type:
        grid_info = {
            "gridbased": 0,
            "status": "nongrid",
            "reason": "negative_check_all_4_stack_sides_two_type_width",
            "sides_middle_front_back": sides_middle_front_back,
            "side_width_modes": side_width_modes,
        }
    elif sides_middle_front_back:
        # Domain rule: middle_front_back implies grid-based.
        grid_info = {
            "gridbased": 1,
            "status": "grid",
            "reason": "middle_front_back_implies_grid",
            "sides_middle_front_back": sides_middle_front_back,
            "side_width_modes": side_width_modes,
        }
    else:
        # Grid-based decision uses ONLY stack-view sides (Side1-4).
        # Top-view sides (Side5, Side6) are still analyzed and kept in the
        # full result dict, but their rows/cols don't represent stack
        # structure and would corrupt the layer-based rules.
        stack_matrices = {
            s: matrices_ordered[s] for s in stack_sides_present
        }
        grid_info = decide_grid_based(stack_matrices)
        grid_info["sides_middle_front_back"] = []
        grid_info["sides_evaluated_for_grid"] = list(stack_matrices.keys())
        grid_info["side_width_modes"] = side_width_modes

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
