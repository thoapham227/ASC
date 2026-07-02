"""Diagnostic: compare layer-clustering methods on one side of one pallet.

Runs, on the real detection CSV (no pipeline changes):
  1. raw_cy        -- current baseline (greedy eps clustering)
  2. slant_adj     -- forced ON (gate ignored) for comparison
  3. y2            -- current height-corrected candidate (affine cy)
  4. fixedk_kmeans -- 1-D k-means on cy with k fixed (cross-side consensus k)
  5. lattice       -- perspective-aware lattice fit + snap (proposed)

Each method's matrix (ids + tokens) is printed and compared against the
expected matrix if one is provided below.

Usage:  python diag_layer_methods.py
"""

from pathlib import Path

import numpy as np

from Firststep_matrix_building_decide_gridbasedornot import (
    Params,
    build_matrix_from_layers,
    corr_abs,
    fit_line,
    get_image_height,
    kmeans_1d_k,
    label_width_types,
    layers_from_labels,
    load_detections,
    _detect_layers,
    score_layers,
)

# ---------------- config ----------------
PID = "1779289160"
ROOT = Path(r"C:\Users\sesa655336\Downloads\OneDrive_2026-05-13\images for kate consolidation\Batch 4")
SIDE_CODE = "152_90"          # Side2
K_CONSENSUS = 8               # layer count agreed by the other 3 sides

# Expected Side2 matrix (top->bottom), from manual inspection.
EXPECTED_IDS = [
    [17, 20],
    [16, 14, 12],
    [24, 11, 21, 23],
    [19, 8, 18, 22],
    [1, 10, 13],
    [0, 2, 15],
    [3, 7, 9],
    [5, 6, 4],
]
EXPECTED_TOKENS = [
    ["l", "l"],
    ["l", "l", "l"],
    ["w", "l", "l", "w"],
    ["w", "l", "l", "w"],
    ["l", "l", "l"],
    ["l", "l", "l"],
    ["l", "l", "l"],
    ["l", "l", "l"],
]


# ---------------- proposed method: lattice fit + snap ----------------

def lattice_layers(cy: np.ndarray, k: int, drop_bottom_in_fit: bool = True):
    """Fit cy_i ~ a + p0*r + c*r^2 over rows r=0..k-1 (top->bottom) and
    snap every box to its nearest lattice row.

    The quadratic term absorbs perspective pitch-shrink (top rows are
    closer together in the image). The bottom row can be excluded from
    the fit (its centers are biased upward by the image lower edge) but
    its boxes still snap to the fitted lattice.
    Iterates fit->assign until stable.
    """
    n = cy.size
    # init: equally spaced rows between min and max cy
    row_centers = np.linspace(cy.min(), cy.max(), k)
    rows = np.argmin(np.abs(cy[:, None] - row_centers[None, :]), axis=1)

    for _ in range(20):
        # fit quadratic lattice through (row_index, median cy of row)
        r_fit, y_fit = [], []
        for r in range(k):
            m = rows == r
            if not m.any():
                continue
            if drop_bottom_in_fit and r == k - 1 and (rows != r).sum() >= 3:
                continue  # exclude biased bottom row from the fit
            r_fit.append(r)
            y_fit.append(float(np.median(cy[m])))
        r_fit = np.asarray(r_fit, dtype=float)
        y_fit = np.asarray(y_fit, dtype=float)
        deg = 2 if r_fit.size >= 4 else 1
        coef = np.polyfit(r_fit, y_fit, deg)
        lattice = np.polyval(coef, np.arange(k, dtype=float))
        new_rows = np.argmin(np.abs(cy[:, None] - lattice[None, :]), axis=1)
        if np.array_equal(new_rows, rows):
            break
        rows = new_rows

    layers = [np.where(rows == r)[0].tolist() for r in range(k) if (rows == r).any()]
    # order top->bottom by median cy (matches layers_from_labels convention)
    meds = [float(np.median(cy[idx])) for idx in layers]
    return [layers[i] for i in np.argsort(meds)], lattice


# ---------------- helpers ----------------

def show(name, matrix_ids, matrix_types, score=None):
    ok_ids = matrix_ids == EXPECTED_IDS
    ok_tok = matrix_types == EXPECTED_TOKENS
    verdict = "MATCH" if (ok_ids and ok_tok) else ("tokens-match" if ok_tok else "different")
    s = f"  score={score:.3f}" if score is not None else ""
    print(f"\n--- {name}{s}  [{verdict}] ---")
    for ids, toks in zip(matrix_ids, matrix_types):
        print(f"  {toks}   ids={ids}")
    if not ok_ids:
        for i, (got, exp) in enumerate(zip(matrix_ids, EXPECTED_IDS)):
            if sorted(got) != sorted(exp):
                print(f"  row {i}: got {sorted(got)} expected {sorted(exp)}")
        if len(matrix_ids) != len(EXPECTED_IDS):
            print(f"  row count: got {len(matrix_ids)} expected {len(EXPECTED_IDS)}")


def main():
    det = next(ROOT.rglob(f"img_{SIDE_CODE}_{PID}_box_coord.csv"))
    img_candidates = list(ROOT.rglob(f"img_{SIDE_CODE}_{PID}.jpg"))
    img = str(img_candidates[0]) if img_candidates else None

    df = load_detections(str(det))
    df["w"] = df["x2"] - df["x1"]
    df["h"] = df["y2"] - df["y1"]
    df["cx"] = (df["x1"] + df["x2"]) / 2.0
    df["cy"] = (df["y1"] + df["y2"]) / 2.0

    params = Params()
    type_labels, _ = label_width_types(
        df, ratio_min=params.width_ratio_min,
        sep_mult=params.width_sep_mult, spread_mode=params.spread_mode)
    df["type_label"] = type_labels

    H = get_image_height(img, df)
    cy = df["cy"].to_numpy(dtype=float)
    cx = df["cx"].to_numpy(dtype=float)
    median_h = float(np.median(df["h"].to_numpy(dtype=float)))

    print(f"pallet={PID} side_code={SIDE_CODE} n_boxes={len(df)} "
          f"H={H} median_h={median_h} corr_abs={corr_abs(cx, cy):.3f}")

    # 1. raw_cy (current winner)
    layers = _detect_layers(df, cy, median_h, params)
    sc = score_layers(cy, layers, params.spread_mode, params.max_boxes_per_layer)
    show("raw_cy (current)", *build_matrix_from_layers(df, layers)[::1], score=sc["score"])

    # 2. slant_adj, gate ignored
    m, b = fit_line(cx, cy)
    cy_adj = cy - m * cx
    layers = _detect_layers(df, cy_adj, median_h, params)
    sc = score_layers(cy_adj, layers, params.spread_mode, params.max_boxes_per_layer)
    show(f"slant_adj forced (m={m:.5f})", *build_matrix_from_layers(df, layers), score=sc["score"])

    # 3. y2 (current formula)
    y2 = params.height_corr_beta * (H - cy) + (1 - params.height_corr_beta) * cy
    layers = _detect_layers(df, y2, median_h, params)
    sc = score_layers(y2, layers, params.spread_mode, params.max_boxes_per_layer)
    show("y2 (current formula)", *build_matrix_from_layers(df, layers), score=sc["score"])

    # 4. fixed-k kmeans on cy (consensus k)
    km = kmeans_1d_k(cy, k=K_CONSENSUS, n_init=20)
    layers = layers_from_labels(km["labels"], cy)
    sc = score_layers(cy, layers, params.spread_mode, params.max_boxes_per_layer)
    show(f"fixedk_kmeans k={K_CONSENSUS}", *build_matrix_from_layers(df, layers), score=sc["score"])

    # 5. lattice fit + snap (proposed)
    layers, lattice = lattice_layers(cy, K_CONSENSUS)
    sc = score_layers(cy, layers, params.spread_mode, params.max_boxes_per_layer)
    show("lattice snap (proposed)", *build_matrix_from_layers(df, layers), score=sc["score"])
    pitches = np.diff(lattice)
    print(f"\n  lattice rows (cy): {[round(v, 1) for v in lattice]}")
    print(f"  pitch per row:     {[round(v, 1) for v in pitches]} "
          f"(shrink top vs bottom = {100 * (1 - pitches[0] / pitches[-1]):.1f}%)")


if __name__ == "__main__":
    main()

