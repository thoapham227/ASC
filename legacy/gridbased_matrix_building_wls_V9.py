# Python/gridbased_matrix_building_V9.py
from __future__ import annotations

"""


Scan a directory for detection files and matching images for a given pallet_id.
Per side image, group detected boxes into vertical layers, order boxes left->right within layers, and label width types


Detection file formats: ._DET_EXTS = (.csv, .xlsx, .xls).
Image formats: ._IMAGE_EXTS = (.jpg, .jpeg, .png, .bmp, .tif, .tiff).
load_detections normalizes numeric columns (x1,x2,y1,y2,confidence,id), drops NaNs, adds id if missing.
get_image_height uses PIL image height if available, otherwise y2.max().
Top-level orchestration


build_pallet_side_matrices(pallet_id, root_dir, params):
Finds detection and image files containing pallet_id.
Extracts side_code via _extract_side_code_from_name and maps to side name using _SIDE_CODE_TO_NAME.
Pairs detection file with image via _pair_detection_with_image (normalizes stems with _normalize_stem).
Calls analyze_pallet for each side and collects matrices_by_side, debug_by_side, and metadata.
Returns dict with keys: pallet_id, root_dir, params, sides_found, matrices_by_side, debug_by_side, side_codes_found, middle_front_pallet, sides_middle_front, num_detection_files_found, num_image_files_found, etc.
Side code mapping and ordering


_SIDE_CODE_TO_NAME maps 152_0,152_90,122_0,122_90,245_0,245_90 to Side1..Side6.
_ORDERED_CODES preserves ordering; build_pallet_side_matrices returns sides in that order.
Core per-side analysis (analyze_pallet)


Computes box geometry: w = x2-x1, h = y2-y1, cx, cy.
Detects middle_front (three-column check) via detect_middle_front (kmeans with k=3 on cx, compares medians and spreads).
Computes image height H, median_h, xspan, median width w_med, and absolute correlation corr_abs(cx,cy).
Optionally applies slant correction when (xspan > slant_xspan_factor * w_med) and (corr_abs >= slant_corr_thresh):
Fit line cy = m*cx + b via fit_line, use cy_adj = cy - m*cx.
For each candidate signal (cy and optional cy_adj) run two layer methods and score them; keep best candidate.

Layer detection methods

Method A — histogram peaks (detect_layers_hist_peaks): (Tried)
Bin vertical positions with bin size = clip(bin_factor * median_h, min_bin_px, max_bin_px).
Smooth counts with _smooth1d, find local peaks above min_peak_frac * max.
Enforce minimum peak separation min_sep_factor * median_h.
Assign points to nearest peak; fallback to single median peak if none found.
Method B — greedy clustering (detect_layers_cluster + greedy_cluster_1d): (Works better)
Compute diffs of sorted v, derive eps from eps_factor*median_h and gap quantiles (d25,d50,d75) with gap_ratio_thresh branching.
greedy_cluster_1d scans sorted values, grows cluster when within eps of cluster median.
Convert assignments to ordered layer lists (layers_from_assign, layers_from_labels).
Score candidate layerings with score_layers: score = median(between-layer gaps) / median(within-layer spread) with penalty for layers exceeding max_boxes_per_layer.
Selection and outputs


For each candidate signal, compare method A vs B by score_layers; record winner, agree_internal (whether A and B produce same normalized layers).
Select best candidate across raw_cy and slant_adj by chosen_score["score"].
Compute width types via label_width_types -> decide_two_type -> kmeans2_1d.
Width labels: 's' = single mode, or 'w'/'l' mapped from binary kmeans result.
Output from analyze_pallet includes:
num_layers, layer_method_used (tag::winner), agree_A_B, matrix_ids (per-layer list of id sorted by cx), matrix_types (corresponding width labels), width_mode, middle_front, and debug subtree with all diagnostics and params.
Robust helpers and statistics


mad and robust_sigma(..., mode="mad") (MAD scaled by 1.4826) used for spread measures.
fit_line (least squares), corr_abs (abs Pearson) for slant detection.
1‑D kmeans helpers:
kmeans2_1d (k=2), kmeans_1d_k (general k) with multiple restarts and SSE-based selection.
decide_two_type uses kmeans2 and tests ratio_min and sep_mult * spread to confirm two distinct width types.
Edge cases and fallbacks


Empty inputs return empty arrays or single-layer median fallback.
KMeans returns None for too few points; functions guard against empty clusters.
Histogram no-peak case -> single layer at median.
detect_layers_cluster handles degenerate dif length and sets gap_mode.
Parameters (Params)


Tunables with defaults (must not be changed for compatibility):
spread_mode (mad)
Slant gating: slant_corr_thresh, slant_xspan_factor
Method A: bin_factor, smooth_win_bins, min_peak_frac, min_sep_factor
Method B: eps_factor, gap_ratio_thresh
Sanity: max_boxes_per_layer
Width typing: width_ratio_min, width_sep_mult
Middle-front thresholds: middle_front_min_per_col, middle_front_area_ratio, middle_front_w_ratio, middle_front_h_ratio
Debug and diagnostics


debug contains H, median_h, median_w, xspan, corr_abs_cx_cy, slant_considered, slant_m, slant_b, candidates summary
, chosen method details
, width debug, middle_front_debug, and full params.
build_pallet_side_matrices returns per-side debug_by_side with file paths and summary flags.


Key rules to preserve outputs:
- DO NOT change Params defaults or any math in analyze_pallet (copied from V7).
- DO NOT change V8 side-code extraction, file pairing, or ordering.
- Keep return dict keys and ordering logic the same as V8.

Note on CLI:
"""

# --------------------------------------------------------------------
# BEGIN: Inlined from `Python/gridbased_matrix_building_V7.py`
# IMPORTANT: Keep this section identical in logic to V7.
# Only allowed edits: remove V7's `if __name__ == "__main__":` block,
# and (optionally) adjust import ordering if needed.
# --------------------------------------------------------------------

import os
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import pandas as pd

try:
    from PIL import Image
except ImportError:
    Image = None


def mad(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return 0.0
    m = np.median(x)
    return float(np.median(np.abs(x - m)))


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
    x = x[ok]
    y = y[ok]
    if x.size < 2:
        return 0.0, float(np.median(y)) if y.size else 0.0
    A = np.vstack([x, np.ones_like(x)]).T
    m, b = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(m), float(b)


def corr_abs(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 2:
        return 0.0
    if np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return 0.0
    return float(abs(np.corrcoef(x, y)[0, 1]))


def load_detections(path: str) -> pd.DataFrame:
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path, engine="openpyxl")
    else:
        df = pd.read_csv(path)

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


def _smooth1d(arr: np.ndarray, win: int) -> np.ndarray:
    win = int(win)
    if win <= 1:
        return arr
    if win % 2 == 0:
        win += 1
    kernel = np.ones(win, dtype=float) / win
    return np.convolve(arr, kernel, mode="same")


def detect_layers_hist_peaks(
    v: np.ndarray,
    H: float,
    median_h: float,
    bin_factor: float = 0.35,
    min_bin_px: float = 6.0,
    max_bin_px: Optional[float] = None,
    smooth_win_bins: int = 5,
    min_peak_frac: float = 0.15,
    min_sep_factor: float = 0.55,
) -> Dict[str, Any]:
    v = np.asarray(v, dtype=float)
    if v.size == 0:
        return {"peaks": np.array([]), "assign": np.array([], dtype=int), "hist": None, "params": {}}

    if max_bin_px is None:
        max_bin_px = 0.12 * H

    bin_px = float(np.clip(bin_factor * median_h, min_bin_px, max_bin_px))
    nbins = max(5, int(np.ceil(H / bin_px)))

    counts, edges = np.histogram(v, bins=nbins, range=(0, H))
    centers = (edges[:-1] + edges[1:]) / 2.0

    sm = _smooth1d(counts.astype(float), smooth_win_bins)

    m = sm.max() if sm.size else 0.0
    if m <= 0:
        peak_idx = np.array([int(np.argmax(sm))]) if sm.size else np.array([], dtype=int)
    else:
        thr = min_peak_frac * m
        peak_idx = []
        for i in range(1, len(sm) - 1):
            if sm[i] >= sm[i - 1] and sm[i] > sm[i + 1] and sm[i] >= thr:
                peak_idx.append(i)
        peak_idx = np.array(peak_idx, dtype=int)

    if peak_idx.size == 0:
        peaks = np.array([float(np.median(v))])
        assign = np.zeros(v.shape, dtype=int)
        return {
            "peaks": peaks,
            "assign": assign,
            "hist": {"bin_px": bin_px, "nbins": nbins, "counts": counts, "smooth": sm, "centers": centers},
            "params": {
                "bin_factor": bin_factor,
                "smooth_win_bins": smooth_win_bins,
                "min_peak_frac": min_peak_frac,
                "min_sep_factor": min_sep_factor,
            },
        }

    min_sep_px = min_sep_factor * median_h
    min_sep_bins = max(1, int(np.round(min_sep_px / bin_px)))

    order = np.argsort(sm[peak_idx])[::-1]
    kept = []
    for j in order:
        idx = int(peak_idx[j])
        if all(abs(idx - k) >= min_sep_bins for k in kept):
            kept.append(idx)

    kept = np.array(sorted(kept), dtype=int)
    peaks = centers[kept]

    dist = np.abs(v[:, None] - peaks[None, :])
    assign = np.argmin(dist, axis=1)

    return {
        "peaks": peaks,
        "assign": assign,
        "hist": {"bin_px": bin_px, "nbins": nbins, "counts": counts, "smooth": sm, "centers": centers},
        "params": {
            "bin_factor": bin_factor,
            "smooth_win_bins": smooth_win_bins,
            "min_peak_frac": min_peak_frac,
            "min_sep_factor": min_sep_factor,
        },
    }


def greedy_cluster_1d(v: np.ndarray, eps: float) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = v.size
    if n == 0:
        return np.array([], dtype=int)

    order = np.argsort(v)
    labels = np.full(n, -1, dtype=int)
    cur = 0
    cur_idx: List[int] = []
    cur_med = None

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
        return {"eps": 0.0, "labels": np.array([], dtype=int)}

    vs = np.sort(v)
    dif = np.diff(vs)
    eps_h = eps_factor * median_h

    if dif.size == 0:
        eps = max(1.0, eps_h)
        labels = np.zeros(v.shape, dtype=int)
        return {"eps": float(eps), "labels": labels, "gap_mode": "degenerate"}

    d25 = float(np.quantile(dif, 0.25))
    d50 = float(np.quantile(dif, 0.50))
    d75 = float(np.quantile(dif, 0.75))
    gap_ratio = d25 / d75 if d75 > 1e-9 else 1.0

    if gap_ratio < gap_ratio_thresh:
        eps = max(eps_h, 1.5 * d25)
        gap_mode = "bimodal-ish"
    else:
        eps = min(eps_h, 0.45 * d50)
        eps = max(1.0, eps)
        gap_mode = "unimodal-ish"

    labels = greedy_cluster_1d(v, eps)

    return {
        "eps": float(eps),
        "labels": labels,
        "gap_mode": gap_mode,
        "d25": d25,
        "d50": d50,
        "d75": d75,
        "gap_ratio": gap_ratio,
        "gap_ratio_thresh": gap_ratio_thresh,
    }


def kmeans2_1d(x: np.ndarray, n_init: int = 15, max_iter: int = 60, seed: int = 42):
    x = np.asarray(x, dtype=float)
    ok = ~np.isnan(x)
    x = x[ok]
    if x.size < 2:
        return None

    best_sse = np.inf
    best_labels = None
    best_centers = None

    for _ in range(n_init):
        c1, c2 = np.percentile(x, [25, 75])
        if c1 == c2:
            c1, c2 = float(np.min(x)), float(np.max(x))
        centers = np.array([c1, c2], dtype=float)

        for _it in range(max_iter):
            d0 = np.abs(x - centers[0])
            d1 = np.abs(x - centers[1])
            labels = (d1 < d0).astype(int)
            new = centers.copy()
            for k in (0, 1):
                if np.any(labels == k):
                    new[k] = float(np.mean(x[labels == k]))
            if np.allclose(new, centers):
                centers = new
                break
            centers = new

        sse = float(np.sum((x - centers[labels]) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_labels = labels
            best_centers = centers.copy()

    order = np.argsort(best_centers)
    remap = np.zeros_like(order)
    remap[order] = np.array([0, 1])
    labels_sorted = remap[best_labels]
    centers_sorted = best_centers[order]

    return {"labels": labels_sorted, "centers": centers_sorted}


def decide_two_type(
    values: np.ndarray,
    ratio_min: float = 1.20,
    sep_mult: float = 2.0,
    spread_mode: str = "mad",
) -> Tuple[bool, Dict[str, Any], Optional[np.ndarray]]:
    values = np.asarray(values, dtype=float)
    km = kmeans2_1d(values)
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
        "mean_small": mean_small,
        "mean_large": mean_large,
        "ratio": ratio,
        "spread_small": sp_small,
        "spread_large": sp_large,
        "sep": sep,
        "ratio_min": ratio_min,
        "sep_mult": sep_mult,
        "spread_mode": spread_mode,
        "ok": ok,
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
    labels_sorted = remap[best_labels]
    centers_sorted = best_centers[order]

    return {"labels": labels_sorted, "centers": centers_sorted, "sse": best_sse}


def detect_middle_front(
    df: pd.DataFrame,
    min_per_col: int = 3,
    area_ratio_thresh: float = 1.18,
    w_ratio_thresh: float = 1.10,
    h_ratio_thresh: float = 1.05,
    spread_mode: str = "mad",
) -> Tuple[bool, Dict[str, Any]]:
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
        stats.append(
            {
                "count": cnt,
                "cx_center": float(centers[j]),
                "area_med": float(np.median(area[idx])),
                "w_med": float(np.median(w[idx])),
                "h_med": float(np.median(h[idx])),
                "area_spread": robust_sigma(area[idx], mode=spread_mode),
                "w_spread": robust_sigma(w[idx], mode=spread_mode),
                "h_spread": robust_sigma(h[idx], mode=spread_mode),
            }
        )

    if any(s.get("count", 0) < min_per_col for s in stats):
        return False, {"reason": "insufficient_per_column", "stats": stats}

    left, mid, right = stats[0], stats[1], stats[2]

    side_area = max(left["area_med"], right["area_med"])
    side_w = max(left["w_med"], right["w_med"])
    side_h = max(left["h_med"], right["h_med"])

    area_ratio = mid["area_med"] / (side_area + 1e-9)
    w_ratio = mid["w_med"] / (side_w + 1e-9)
    h_ratio = mid["h_med"] / (side_h + 1e-9)

    flag = (area_ratio >= area_ratio_thresh) and ((w_ratio >= w_ratio_thresh) or (h_ratio >= h_ratio_thresh))

    dbg = {
        "centers": centers.tolist(),
        "area_ratio": float(area_ratio),
        "w_ratio": float(w_ratio),
        "h_ratio": float(h_ratio),
        "thresholds": {
            "min_per_col": min_per_col,
            "area_ratio_thresh": area_ratio_thresh,
            "w_ratio_thresh": w_ratio_thresh,
            "h_ratio_thresh": h_ratio_thresh,
        },
        "stats": stats,
    }

    return bool(flag), dbg


def layers_from_assign(df: pd.DataFrame, assign: np.ndarray, n_layers: int, v_used: np.ndarray) -> List[List[int]]:
    layers = []
    for k in range(n_layers):
        idx = np.where(assign == k)[0]
        if idx.size:
            layers.append(idx.tolist())

    med = [float(np.median(v_used[idx])) for idx in layers]
    order = np.argsort(med)
    layers = [layers[i] for i in order]
    return layers


def layers_from_labels(df: pd.DataFrame, labels: np.ndarray, v_used: np.ndarray) -> List[List[int]]:
    lids = np.unique(labels)
    layers = []
    for lid in lids:
        idx = np.where(labels == lid)[0]
        layers.append(idx.tolist())

    med = [float(np.median(v_used[idx])) for idx in layers]
    order = np.argsort(med)
    layers = [layers[i] for i in order]
    return layers


def score_layers(
    v_used: np.ndarray,
    layers: List[List[int]],
    spread_mode: str = "mad",
    max_boxes_per_layer: int = 5,
) -> Dict[str, Any]:
    if not layers:
        return {"score": 0.0}

    meds = np.array([np.median(v_used[idx]) for idx in layers], dtype=float)
    meds_sorted = np.sort(meds)

    spreads = []
    counts = []
    for idx in layers:
        spreads.append(robust_sigma(v_used[idx], mode=spread_mode))
        counts.append(len(idx))

    within = float(np.median(spreads)) if spreads else 0.0

    if meds_sorted.size >= 2:
        gaps = np.diff(meds_sorted)
        between = float(np.median(gaps))
    else:
        between = 0.0

    base = between / (within + 1e-6)

    penalty = 1.0
    over = [c - max_boxes_per_layer for c in counts if c > max_boxes_per_layer]
    if over:
        penalty *= 0.85 ** sum(over)

    return {
        "score": float(base * penalty),
        "base": float(base),
        "penalty": float(penalty),
        "within_median": within,
        "between_median": between,
        "counts": counts,
    }


def normalize_layers_for_compare(df: pd.DataFrame, layers: List[List[int]]) -> List[List[int]]:
    out = []
    for idx in layers:
        sub = df.iloc[idx].sort_values("cx")
        out.append(sub.index.to_list())
    return out


def layers_agree(df: pd.DataFrame, layers_a: List[List[int]], layers_b: List[List[int]]) -> bool:
    if len(layers_a) != len(layers_b):
        return False
    return normalize_layers_for_compare(df, layers_a) == normalize_layers_for_compare(df, layers_b)


@dataclass
class Params:
    spread_mode: str = "mad"

    # slant gating
    slant_corr_thresh: float = 0.25
    slant_xspan_factor: float = 0.60

    # method A
    bin_factor: float = 0.35
    smooth_win_bins: int = 5
    min_peak_frac: float = 0.15
    min_sep_factor: float = 0.55

    # method B
    eps_factor: float = 0.35
    gap_ratio_thresh: float = 0.55

    # sanity
    max_boxes_per_layer: int = 5

    # width typing
    width_ratio_min: float = 1.20
    width_sep_mult: float = 2.0

    # middle-front detector
    middle_front_min_per_col: int = 3
    middle_front_area_ratio: float = 1.18
    middle_front_w_ratio: float = 1.10
    middle_front_h_ratio: float = 1.05

def build_matrix_from_columns(df: pd.DataFrame, k: int = 3, n_init: int = 12) -> Tuple[Optional[List[List[int]]], Optional[List[List[str]]], Dict[str, Any]]:
    """
    Build matrix_ids and matrix_types by columns (left->right) and stacking bottom->top.
    Returns (matrix_ids, matrix_types, debug). `debug` always present and includes a 'reason'
    when built==False.
    """
    dbg: Dict[str, Any] = {"requested_k": int(k)}
    cx = df["cx"].to_numpy(dtype=float)
    n_pts = cx.size
    dbg["n_points"] = int(n_pts)
    dbg["cx_summary"] = {
        "min": float(np.min(cx)) if n_pts else None,
        "max": float(np.max(cx)) if n_pts else None,
        "unique_approx": int(len(np.unique(np.round(cx, 6)))) if n_pts else 0,
    }

    km = kmeans_1d_k(cx, k=k, n_init=n_init)
    if km is None:
        dbg.update({"built": False, "reason": "kmeans_failed_or_too_few_points"})
        return None, None, dbg

    centers = np.array(km["centers"], dtype=float)
    labels_raw = np.asarray(km["labels"], dtype=int)

    dbg["kmeans"] = {
        "centers": centers.tolist(),
        "sse": float(km.get("sse", np.nan)),
        "counts": {int(i): int(np.sum(labels_raw == i)) for i in np.unique(labels_raw)},
    }

    # remap labels so columns are 0..k-1 left->right by center x
    order = np.argsort(centers)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    labels = remap[labels_raw]

    # build stacks per column: sort by cy descending => bottom first
    stacks_ids: List[List[int]] = []
    stacks_types: List[List[str]] = []
    empty_columns: List[int] = []
    for col in range(k):
        idx = np.where(labels == col)[0]
        if idx.size == 0:
            stacks_ids.append([])
            stacks_types.append([])
            empty_columns.append(int(col))
            continue
        sub = df.iloc[idx].sort_values("cy", ascending=False)  # largest cy = bottom
        # use original df id/index mapping - ensure ints/strings
        stacks_ids.append(sub["id"].astype(int).tolist())
        stacks_types.append(sub["type_label"].astype(str).tolist())

    dbg["empty_columns"] = empty_columns
    dbg["stacks_sizes"] = [int(len(s)) for s in stacks_ids]

    # compute max height and compose rows bottom->top
    H = max((len(s) for s in stacks_ids), default=0)
    matrix_ids: List[List[Optional[int]]] = []
    matrix_types: List[List[str]] = []
    for h in range(H):
        row_ids: List[Optional[int]] = []
        row_types: List[str] = []
        for col in range(k):
            if h < len(stacks_ids[col]):
                row_ids.append(int(stacks_ids[col][h]))
                row_types.append(str(stacks_types[col][h]))
            else:
                row_ids.append(None)
                row_types.append("")
        matrix_ids.append(row_ids)
        matrix_types.append(row_types)

    dbg.update({"built": True, "rows": int(H)})
    return matrix_ids, matrix_types, dbg
def build_matrix_from_columns_old(df: pd.DataFrame, k: int = 3, n_init: int = 12) -> Tuple[Optional[List[List[int]]], Optional[List[List[str]]]]:
    """
    Build matrix_ids and matrix_types by columns (left->right) and stacking bottom->top.
    Returns (matrix_ids, matrix_types) or (None, None) on failure to compute kmeans.
    """
    cx = df["cx"].to_numpy(dtype=float)
    km = kmeans_1d_k(cx, k=k, n_init=n_init)
    if km is None:
        return None, None

    # remap labels so columns are 0..k-1 left->right by center x
    centers = np.array(km["centers"], dtype=float)
    order = np.argsort(centers)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    labels = remap[km["labels"]]

    # build stacks per column: sort by cy descending => bottom first
    stacks_ids: List[List[int]] = []
    stacks_types: List[List[str]] = []
    for col in range(k):
        idx = np.where(labels == col)[0]
        if idx.size == 0:
            stacks_ids.append([])
            stacks_types.append([])
            continue
        sub = df.iloc[idx].sort_values("cy", ascending=False)  # largest cy = bottom
        stacks_ids.append(sub["id"].astype(int).tolist())
        stacks_types.append(sub["type_label"].astype(str).tolist())

    # compute max height and compose rows bottom->top
    H = max((len(s) for s in stacks_ids), default=0)
    matrix_ids: List[List[Optional[int]]] = []
    matrix_types: List[List[str]] = []
    for h in range(H):
        row_ids: List[Optional[int]] = []
        row_types: List[str] = []
        for col in range(k):
            if h < len(stacks_ids[col]):
                row_ids.append(stacks_ids[col][h])
                row_types.append(stacks_types[col][h])
            else:
                row_ids.append(None)
                row_types.append("")
        matrix_ids.append(row_ids)
        matrix_types.append(row_types)

    return matrix_ids, matrix_types



def analyze_pallet(detections_path: str, image_path: Optional[str] = None, params: Params = Params()) -> Dict[str, Any]:
    df = load_detections(detections_path)

    df["w"] = df["x2"] - df["x1"]
    df["h"] = df["y2"] - df["y1"]
    df["cx"] = (df["x1"] + df["x2"]) / 2.0
    df["cy"] = (df["y1"] + df["y2"]) / 2.0

    middle_front, middle_front_dbg = detect_middle_front(
        df,
        min_per_col=params.middle_front_min_per_col,
        area_ratio_thresh=params.middle_front_area_ratio,
        w_ratio_thresh=params.middle_front_w_ratio,
        h_ratio_thresh=params.middle_front_h_ratio,
        spread_mode=params.spread_mode,
    )

    H = get_image_height(image_path, df)
    median_h = float(np.median(df["h"].to_numpy(dtype=float)))

    cy = df["cy"].to_numpy(dtype=float)
    cx = df["cx"].to_numpy(dtype=float)

    xspan = float(np.max(cx) - np.min(cx))
    w_med = float(np.median(df["w"].to_numpy(dtype=float)))
    c = corr_abs(cx, cy)

    use_slant = (xspan > params.slant_xspan_factor * w_med) and (c >= params.slant_corr_thresh)

    candidates = []

    def run_methods(v_signal: np.ndarray, tag: str):
        A = detect_layers_hist_peaks(
            v_signal,
            H,
            median_h,
            bin_factor=params.bin_factor,
            smooth_win_bins=params.smooth_win_bins,
            min_peak_frac=params.min_peak_frac,
            min_sep_factor=params.min_sep_factor,
        )
        layersA = layers_from_assign(df, A["assign"], int(A["peaks"].size), v_signal)
        scoreA = score_layers(
            v_signal,
            layersA,
            spread_mode=params.spread_mode,
            max_boxes_per_layer=params.max_boxes_per_layer,
        )

        B = detect_layers_cluster(
            v_signal,
            median_h,
            eps_factor=params.eps_factor,
            gap_ratio_thresh=params.gap_ratio_thresh,
        )
        layersB = layers_from_labels(df, B["labels"], v_signal)
        scoreB = score_layers(
            v_signal,
            layersB,
            spread_mode=params.spread_mode,
            max_boxes_per_layer=params.max_boxes_per_layer,
        )

        agreeAB = layers_agree(df, layersA, layersB)

        if scoreA["score"] >= scoreB["score"]:
            winner = "A_hist_peaks"
            chosen_layers = layersA
            chosen_score = scoreA
        else:
            winner = "B_cluster"
            chosen_layers = layersB
            chosen_score = scoreB

        return {
            "tag": tag,
            "winner": winner,
            "chosen_layers": chosen_layers,
            "chosen_score": chosen_score,
            "agree_internal": bool(agreeAB),
            "methodA": {
                "num_layers": len(layersA),
                "score": scoreA,
                "peaks": A["peaks"].tolist(),
                "params": A.get("params"),
            },
            "methodB": {
                "num_layers": len(layersB),
                "score": scoreB,
                "eps": B.get("eps"),
                "gap": {k: B.get(k) for k in ["gap_mode", "d25", "d50", "d75", "gap_ratio", "gap_ratio_thresh"]},
            },
        }

    candidates.append(run_methods(cy, tag="raw_cy"))

    m = 0.0
    b = 0.0
    if use_slant:
        m, b = fit_line(cx, cy)
        cy_adj = cy - m * cx
        candidates.append(run_methods(cy_adj, tag="slant_adj"))

    best = max(candidates, key=lambda d: d["chosen_score"]["score"])

    type_labels, width_info = label_width_types(
        df,
        ratio_min=params.width_ratio_min,
        sep_mult=params.width_sep_mult,
        spread_mode=params.spread_mode,
    )
    df["type_label"] = type_labels

    # chosen_layers = best["chosen_layers"]
    #
    # matrix_ids = []
    # matrix_types = []
    # for idx in chosen_layers:
    #     sub = df.iloc[idx].sort_values("cx")
    #     matrix_ids.append(sub["id"].astype(int).tolist())
    #     matrix_types.append(sub["type_label"].astype(str).tolist())
    chosen_layers = best["chosen_layers"]

    matrix_ids = []
    matrix_types = []
    # If middle-front detected, prefer column-based build (left->right, bottom->top)
    # if bool(middle_front):
    #     col_ids, col_types = build_matrix_from_columns(df, k=3, n_init=12)
    #     if col_ids is not None:
    #         matrix_ids = col_ids
    #         matrix_types = col_types
    #         # annotate method used so debug preserves original info plus this path
    #         # best['tag'] remains, but we append a small suffix to indicate the column build
    #         # (this doesn't change other return keys)
    #         layer_method_used = f"{best['tag']}::middle_front_columns"
    #     else:
            # fallback to original layer-based construction if kmeans fails
    for idx in chosen_layers:
        sub = df.iloc[idx].sort_values("cx")
        matrix_ids.append(sub["id"].astype(int).tolist())
        matrix_types.append(sub["type_label"].astype(str).tolist())
    # else:
    #     for idx in chosen_layers:
    #         sub = df.iloc[idx].sort_values("cx")
    #         matrix_ids.append(sub["id"].astype(int).tolist())
    #         matrix_types.append(sub["type_label"].astype(str).tolist())
    #     layer_method_used = f"{best['tag']}::{best['winner']}"

    # Optionally build column-based matrix for middle-front but DO NOT overwrite regular results
    column_matrix_ids = None
    column_matrix_types = None
    column_method_used = None
    column_matrix_debug: Dict[str, Any] = {"built": False}

    if bool(middle_front):
        col_ids, col_types, col_dbg = build_matrix_from_columns(df, k=3, n_init=12)
        column_matrix_debug = col_dbg or {"built": False}
        if col_ids is not None:
            column_matrix_ids = col_ids
            column_matrix_types = col_types
            column_method_used = f"{best['tag']}::middle_front_columns"
    layer_method_used = f"{best['tag']}::{best['winner']}"

    return {
        "num_layers": len(chosen_layers),
        "layer_method_used": layer_method_used,
        "agree_A_B": bool(best["agree_internal"]),
        "matrix_ids": matrix_ids,
        "matrix_types": matrix_types,
        "width_mode": width_info["width_mode"],
        "middle_front": bool(middle_front),
        # expose column build outputs \+ debug
        "column_matrix_ids": column_matrix_ids,
        "column_matrix_types": column_matrix_types,
        "column_method_used": column_method_used,
        "column_matrix_built": bool(column_matrix_types),
        "column_matrix_debug": column_matrix_debug,
        "debug": {
            "column_matrix_debug": column_matrix_debug,
            "H": H,
            "median_h": median_h,
            "median_w": w_med,
            "xspan": xspan,
            "corr_abs_cx_cy": c,
            "slant_considered": bool(use_slant),
            "slant_m": float(m),
            "slant_b": float(b),
            "candidates": [
                {
                    "tag": cnd["tag"],
                    "winner": cnd["winner"],
                    "score": cnd["chosen_score"]["score"],
                    "num_layers": len(cnd["chosen_layers"]),
                    "agree_internal": cnd["agree_internal"],
                }
                for cnd in candidates
            ],
            "chosen": {
                "tag": best["tag"],
                "winner": best["winner"],
                "agree_internal": best["agree_internal"],
                "methodA": best["methodA"],
                "methodB": best["methodB"],
            },
            "width": width_info,
            "middle_front_debug": middle_front_dbg,
            "params": params.__dict__,
        },
    }


# --------------------------------------------------------------------
# END: Inlined from `Python/gridbased_matrix_building_V7.py`
# --------------------------------------------------------------------

# --------------------------------------------------------------------
# BEGIN: Copied from `Python/gridbased_matrix_building_V8.py` (wrapper/orchestration)
# Logic kept the same, only the import from V7 is removed.
# --------------------------------------------------------------------

import argparse
import json
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

_SIDE_CODE_TO_NAME: Dict[str, str] = {
    "152_0": "Side1",  # front
    "152_90": "Side2",  # left
    "122_0": "Side3",  # back
    "122_90": "Side4",  # right
    "245_0": "Side5",  # top1
    "245_90": "Side6",  # top2
}

_ORDERED_CODES: List[str] = ["152_0", "152_90", "122_0", "122_90", "245_0", "245_90"]
_DEFAULT_SIDES_CLOCKWISE = ["Side1", "Side2", "Side3", "Side4"]

_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
_DET_EXTS = (".csv", ".xlsx", ".xls")


def _is_detection_file(path: str) -> bool:
    return path.lower().endswith(_DET_EXTS)


def _is_image_file(path: str) -> bool:
    return path.lower().endswith(_IMAGE_EXTS)


def _extract_side_code_from_name(filename: str) -> Optional[str]:
    """
    Extracts side code tokens like `152_0` or `152_90` from a filename.
    Returns a string token for direct lookup in `_SIDE_CODE_TO_NAME`.
    """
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

    for dirpath, _dirnames, filenames in os.walk(root_dir):
        for fn in filenames:
            if pid not in fn.lower():
                continue

            full = os.path.join(dirpath, fn)
            if _is_detection_file(full):
                dets.append(full)
            elif _is_image_file(full):
                imgs.append(full)

    return dets, imgs


def _normalize_stem(stem: str) -> str:
    """
    Normalize filenames so detection-file stems match image stems.

    Key fix: strip detection-specific suffixes like `_box_coord`.
    """
    s = stem.lower()

    # Strip common detection/result suffixes (repeatable)
    s = re.sub(r"(?:_box_coord|_boxcoords|_box_coordinates|_boxes|_bbox|_bboxes)$", "", s)
    s = re.sub(r"(?:_det|_detection|_pred|_result|_results|_label|_labels)$", "", s)
    s = re.sub(r"(?:_img|_image)$", "", s)

    s = re.sub(r"__+", "_", s)
    return s


def _pair_detection_with_image(detection_path: str, image_paths: List[str]) -> Optional[str]:
    det_dir = os.path.dirname(detection_path)
    det_stem_raw = os.path.splitext(os.path.basename(detection_path))[0]
    det_stem = _normalize_stem(det_stem_raw)

    same_dir = [p for p in image_paths if os.path.dirname(p) == det_dir]
    all_imgs = list(image_paths)

    def exact_match(cands: List[str]) -> Optional[str]:
        for p in cands:
            img_stem = _normalize_stem(os.path.splitext(os.path.basename(p))[0])
            if img_stem == det_stem:
                return p
        return None

    def prefix_match(cands: List[str]) -> Optional[str]:
        for p in cands:
            img_stem = _normalize_stem(os.path.splitext(os.path.basename(p))[0])
            if img_stem.startswith(det_stem) or det_stem.startswith(img_stem):
                return p
        return None

    return (
        exact_match(same_dir)
        or prefix_match(same_dir)
        or exact_match(all_imgs)
        or prefix_match(all_imgs)
        or None
    )


def build_pallet_side_matrices(
    pallet_id: int | str,
    root_dir: str,
    params: Optional[Params] = None,
    sides_clockwise: Optional[List[str]] = None,
    max_incomplete_layers_from_top: int = 2,
) -> Dict[str, Any]:
    pallet_id_str = str(pallet_id)
    params = params or Params()
    sides_clockwise = list(sides_clockwise) if sides_clockwise is not None else list(_DEFAULT_SIDES_CLOCKWISE)

    det_paths, img_paths = _find_files_containing_id(root_dir, pallet_id_str)

    matrices: Dict[str, List[List[str]]] = {}
    debug_by_side: Dict[str, Any] = {}
    side_codes_found: Dict[str, str] = {}

    saved_column_matrices_types: Dict[str, List[List[str]]] = {}
    saved_column_matrices_ids: Dict[str, List[List[int]]] = {}

    for det in sorted(det_paths):
        code = _extract_side_code_from_name(det)
        if not code:
            continue

        side_name = _SIDE_CODE_TO_NAME.get(code)
        if not side_name:
            continue

        img = _pair_detection_with_image(det, img_paths)
        res = analyze_pallet(det, image_path=img, params=params)

        col_types = res.get("column_matrix_types")
        col_ids = res.get("column_matrix_ids")
        if col_types is not None:
            saved_column_matrices_types[side_name] = col_types
        if col_ids is not None:
            saved_column_matrices_ids[side_name] = col_ids

        matrices[side_name] = res.get("matrix_types", [])
        side_codes_found[side_name] = code
        debug_by_side[side_name] = {
            "detections_path": det,
            "image_path": img,
            "side_code": code,
            "num_layers": res.get("num_layers"),
            "layer_method_used": res.get("layer_method_used"),
            "agree_A_B": res.get("agree_A_B"),
            "width_mode": res.get("width_mode"),
            "middle_front": bool(res.get("middle_front", False)),
            "column_matrix_types": res.get("column_matrix_types"),
            "column_matrix_ids": res.get("column_matrix_ids"),
            "column_method_used": res.get("column_method_used"),
            "column_matrix_built": bool(res.get("column_matrix_types")),
        }

    ordered_sides = [_SIDE_CODE_TO_NAME[c] for c in _ORDERED_CODES]

    sides_middle_front = sorted(
        [side for side, dbg in debug_by_side.items() if bool(dbg.get("middle_front"))],
        key=lambda s: ordered_sides.index(s) if s in ordered_sides else 10**9,
    )
    # partial_result = {
    #     "matrices_by_side": {s: matrices.get(s) for s in ordered_sides if s in matrices},
    #     "sides_found": [s for s in ordered_sides if s in matrices],
    # }
    partial_result = {
        "matrices_by_side": {s: matrices.get(s) for s in ordered_sides if s in matrices},
        "sides_found": [s for s in ordered_sides if s in matrices],
        "sides_middle_front": sides_middle_front,  # <-- ADD this key so decide_grid_based knows which to ignore
    }
    grid_info = decide_grid_based(partial_result)
    if grid_info.get("gridbased", 0) == 1 and sides_middle_front:
        for side in sides_middle_front:
            if side in saved_column_matrices_types:
                matrices[side] = saved_column_matrices_types[side]
                prev_layer_used = debug_by_side.get(side, {}).get("layer_method_used")
                debug_by_side[side]["layer_method_used"] = (
                    f"{prev_layer_used}::middle_front_columns" if prev_layer_used else "middle_front_columns"
                )
                debug_by_side[side]["num_layers"] = len(saved_column_matrices_types[side])

    middle_front_pallet = any(bool(dbg.get("middle_front")) for dbg in debug_by_side.values())

    return {
        "pallet_id": pallet_id_str,
        "root_dir": root_dir,
        "params": asdict(params),
        "sides_found": [s for s in ordered_sides if s in matrices],
        "matrices_by_side": {s: matrices.get(s) for s in ordered_sides if s in matrices},
        "debug_by_side": debug_by_side,
        "side_codes_found": side_codes_found,
        "middle_front_pallet": bool(middle_front_pallet),
        "sides_middle_front": sides_middle_front,
        "max_incomplete_layers_from_top": int(max_incomplete_layers_from_top),
        "sides_clockwise": list(sides_clockwise),
        "num_detection_files_found": len(det_paths),
        "num_image_files_found": len(img_paths),
    }


def run_per_pallet(pallet_id: int | str, root_dir: str) -> Dict[str, Any]:
    # Kept for compatibility with V8 usage patterns.
    return build_pallet_side_matrices(
        pallet_id=pallet_id,
        root_dir=root_dir,
        params=Params(),
        max_incomplete_layers_from_top=2,
    )


def _print_matrices_as_text(result: Dict[str, Any]) -> None:
    matrices = result.get("matrices_by_side", {}) or {}
    sides = result.get("sides_found", []) or list(matrices.keys())

    if not matrices:
        print("\nNo matrices to print.")
        return

    print("\nMatrices (text):")
    for side in sides:
        mat = matrices.get(side)
        if mat is None:
            continue

        print(f"\n{side}:")
        if not mat:
            print("(empty)")
            continue

        for row in mat:
            if row is None:
                print("")
                continue
            if isinstance(row, list):
                print("".join(str(x) for x in row))
            else:
                print(str(row))


def main(
    pallet_id: int | str | None = None,
    root_dir: str | None = None,
    max_incomplete_layers_from_top: int = 2,
    argv: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Returns the same result dict as V8.
    This is the function you should call from code if you want the matrices.
    """
    if argv is None:
        argv = sys.argv[1:]

    if argv or pallet_id is None or root_dir is None:
        p = argparse.ArgumentParser(description="Scan a folder for a pallet id and build per-side matrices.")
        p.add_argument("pallet_id", help="Pallet id to search for in filenames.")
        p.add_argument("root_dir", help="Root directory to scan.")
        p.add_argument("--max_incomplete_layers_from_top", type=int, default=max_incomplete_layers_from_top)
        args = p.parse_args(argv)
        pallet_id = args.pallet_id
        root_dir = args.root_dir
        max_incomplete_layers_from_top = args.max_incomplete_layers_from_top

    result = build_pallet_side_matrices(
        pallet_id=pallet_id,
        root_dir=root_dir,
        params=Params(),
        max_incomplete_layers_from_top=max_incomplete_layers_from_top,
    )
    print(json.dumps(result, indent=2))
    return result


def cli_main(argv: Optional[List[str]] = None) -> int:
    """
    Conventional CLI entrypoint that returns an exit code.
    Keeps printing identical JSON, but avoids returning a dict as an exit status.
    """
    _ = main(argv=argv)
    return 0
# python
def decide_grid_based(result: dict) -> dict:
    """
    Decide if a pallet is grid-based.
    - Respects an optional `sides_middle_front` list in `result` (or infers from debug_by_side).
    - RULES 2 and 3 operate only on sides that are NOT middle-front.
    - RULE 4 compares only Side1 vs Side3 and Side2 vs Side4, skipping pairs where either side is middle-front.
    Returns a dict with 'gridbased' (0/1), 'reason', and diagnostics.
    """
    matrices_by_side: dict = result.get("matrices_by_side", {}) or {}
    sides_found: list = result.get("sides_found", list(matrices_by_side.keys()) or [])
    middle_front_set = set(result.get("sides_middle_front", []) or {})
    if not middle_front_set and isinstance(result.get("debug_by_side"), dict):
        middle_front_set = {
            s for s, dbg in result["debug_by_side"].items() if isinstance(dbg, dict) and bool(dbg.get("middle_front"))
        }
    failed_pairs = []
    failed_sides = set()

    def side_stats(side: str):
        mat = matrices_by_side.get(side) or []
        n_rows = len(mat)
        row_lens = [len(r) if isinstance(r, list) else 0 for r in mat]
        max_cols = max(row_lens) if row_lens else 0
        med_cols = int(np.median(row_lens)) if row_lens else 0
        return {"n_rows": n_rows, "max_cols": max_cols, "med_cols": med_cols, "row_lens": row_lens}

    stats_all = {s: side_stats(s) for s in sides_found}
    non_middle_sides = [s for s in sides_found if s not in middle_front_set]
    stats_non_middle = {s: stats_all[s] for s in non_middle_sides}

    if not non_middle_sides:
        return {"gridbased": 0, "reason": "no_non_middle_sides", "middle_front_sides": list(middle_front_set)}

    rule1 = any(v["max_cols"] >= 3 for v in stats_all.values())

    count_sides_with_3rows = sum(1 for v in stats_non_middle.values() if v["n_rows"] >= 3)
    rule2 = count_sides_with_3rows >= 2

    nrows_list = [v["n_rows"] for v in stats_non_middle.values()]
    if nrows_list:
        med = float(np.median(nrows_list))
        disp = float(np.median([abs(x - med) for x in nrows_list]))
        rule3 = disp <= 1.5 and med >= 2
    else:
        rule3 = False

    # Only check the canonical pairs and skip if either side is middle-front or missing
    pairs_to_check = [("Side1", "Side3"), ("Side2", "Side4")]
    similar_pairs = 0
    total_pairs = 0
    for a, b in pairs_to_check:
        # skip if either side is reported as middle front
        if a in middle_front_set or b in middle_front_set:
            continue
        # skip if either side is not present in stats
        if a not in stats_all or b not in stats_all:
            continue
        sa = stats_all[a]
        sb = stats_all[b]
        total_pairs += 1
        row_diff = abs(sa["n_rows"] - sb["n_rows"])
        med_col_diff = abs(sa["med_cols"] - sb["med_cols"])
        if row_diff <= 1 and med_col_diff <= 1:
            similar_pairs += 1
        else:
            failed_pairs.append(
                f"{a} vs {b}: n_rows {sa['n_rows']} vs {sb['n_rows']}, med_cols {sa['med_cols']} vs {sb['med_cols']}"
            )
            failed_sides.update([a, b])

    pairwise_similarity_ratio = (similar_pairs / total_pairs) if total_pairs else 0.0
    rule4 = pairwise_similarity_ratio >= 0.25

    gridbased = 1 if (rule4 and (rule1 or rule2 or rule3)) else 0

    if gridbased:
        reason = "ok"
    else:
        failed = []
        if not rule4:
            failed.append("rule4_pairwise_similarity_failed")
        if not (rule1 or rule2 or rule3):
            failed.append("no_supporting_rule1_2_3")
        reason = " & ".join(failed) if failed else "undetermined"

    return {
        "failed_pairs": failed_pairs,
        "failed_sides": sorted(list(failed_sides)),
        "gridbased": int(gridbased),
        "reason": reason,
        "rule1_any_side_many_columns": bool(rule1),
        "rule2_multiple_non_middle_have_3plus_rows": bool(rule2),
        "rule3_non_middle_rowcount_dispersion_small": bool(rule3),
        "rule4_pairwise_similarity_ratio_non_middle": float(pairwise_similarity_ratio),
        "middle_front_sides": sorted(list(middle_front_set)),
        "sides_evaluated": non_middle_sides,
        "side_stats": stats_all,
    }

if __name__ == "__main__":
    # Example local run (kept similar to V8, but guarded by __main__).
    main_result = main(
        # pallet_id="1768355479",
        pallet_id="1768240129", # middle front
        #pallet_id="1768351915", #non grid
        # pallet_id ="1768355562", # grid
        root_dir=r"C:\Users\sesa655336\Downloads\Images_train_ASC",
        max_incomplete_layers_from_top=2,
    )

    matrices_by_side: Dict[str, List[List[str]]] = main_result.get("matrices_by_side", {}) or {}
    print(matrices_by_side)

    sides_middle_front = main_result.get("sides_middle_front", [])
    middle_front_pallet = bool(sides_middle_front)
    print(f"middle_front: {middle_front_pallet}, sides: {sides_middle_front}")

    grid_info = decide_grid_based(main_result)
    print(f"grid_based: {grid_info['gridbased']}, reason: {grid_info['reason']}")
    print(f"grid_based: {grid_info['gridbased']}, reason: {grid_info.get('reason', '')}")
    if grid_info.get("failed_sides"):
        print("failed_sides:", grid_info["failed_sides"])
    if grid_info.get("failed_pairs"):
        print("failed_pairs:")
        for p in grid_info["failed_pairs"]:
            print("  ", p)

    # dbg_by_side = main_result.get("debug_by_side", {})
    # for side in sides_middle_front:
    #     d = dbg_by_side.get(side, {})
    #     print(f"{side} - middle_front (layer detector): {d.get('middle_front')}")
    #     if d.get("column_matrix_built"):
    #         print(f"{side} - column_method_used: {d.get('column_method_used')}")
    #         print(f"{side} - column_matrix_types: {d.get('column_matrix_types')}")
    #         print(f"{side} - column_matrix_ids: {d.get('column_matrix_ids')}")
    #     else:
    #         print(f"{side} - no column-based matrix built")
    dbg_by_side = main_result.get("debug_by_side", {}) or {}
    for side in sides_middle_front:
        d = dbg_by_side.get(side, {}) or {}
        print(f"{side} - middle_front (layer detector): {d.get('middle_front')}")

        # detailed column build debug (returned by build_matrix_from_columns)
        col_dbg = d.get("column_matrix_debug") or {}
        if col_dbg:
            print(f"{side} - column_matrix_debug.built: {col_dbg.get('built')}")
            if not col_dbg.get("built"):
                print(f"{side} - column_matrix_debug.reason: {col_dbg.get('reason')}")
            print(f"{side} - requested_k: {col_dbg.get('requested_k')}, n_points: {col_dbg.get('n_points')}")
            cx_sum = col_dbg.get("cx_summary")
            if cx_sum:
                print(
                    f"{side} - cx_summary: min={cx_sum.get('min')}, max={cx_sum.get('max')}, unique_approx={cx_sum.get('unique_approx')}"
                )
            kmeans = col_dbg.get("kmeans")
            if kmeans:
                print(
                    f"{side} - kmeans.centers: {kmeans.get('centers')}, counts: {kmeans.get('counts')}, sse: {kmeans.get('sse')}")
            print(
                f"{side} - empty_columns: {col_dbg.get('empty_columns')}, stacks_sizes: {col_dbg.get('stacks_sizes')}, rows: {col_dbg.get('rows')}")
        else:
            print(f"{side} - no column_matrix_debug available")

        # the column matrix results (if built and saved in debug_by_side)
        if d.get("column_matrix_built"):
            print(f"{side} - column_method_used: {d.get('column_method_used')}")
            print(f"{side} - column_matrix_types: {d.get('column_matrix_types')}")
            print(f"{side} - column_matrix_ids: {d.get('column_matrix_ids')}")
        else:
            print(f"{side} - no column-based matrix built")
