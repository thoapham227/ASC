# Thirdstep_ceiling_top_layer_count.py
"""
Step 3 of the pallet pipeline.

Goal
----
Use the ceiling/top-view camera (side code 245_0) to count boxes in the
top 1-3 layers of the pallet. The downstream consolidator combines this
with the side-view box counts from step 1/2 (which are reliable for the
lower, fully-filled layers but uncertain for the top few partial-fill
layers).

Inputs
------
- ``summary`` dict from step 2's ``run_pipeline`` (has gridbased,
  ``box_count_per_layer`` with -1 / -99 sentinels, ``n_layers``,
  ``per_layer_capacity``, ``source``).
- ``pallet_id`` and ``root_dir`` (the PALLET_DATA_ROOT tree).
- ``.env`` provides OFFSET_CSV, PALLET_DATA_ROOT (default for
  root_dir), and total_Depth_from_camera_to_Ground.


Pipeline (in order)
-------------------
1. ``verify_lexington_rules(summary)`` -- if any rule is violated,
   return early with ``violate=True``, ``total_box_count=-999`` and a
   short reason string. Allowed shapes for ``box_count_per_layer``:
   either no -1, or exactly one -1 at the last position, or exactly two
   -1 at the last two positions. Any -99 is an immediate violation.
   ``source=="unresolved"`` is also a violation.
2. Locate the 245_0 depth_raw CSV and box_coord CSV for ``pallet_id``
   under ``PALLET_DATA_ROOT``.
3. ``corrected_depth = depth_raw - offset`` (shapes must match exactly,
   else hard error).
4. For each detected box, compute the median corrected depth over the
   central inset region (default: middle 40% x 40% of the bbox -- a
   group of pixels, not a single point).
5. Assign each box to a physical top-layer using the box height
   (``assign_depth_layers``) -- data-driven, NOT forced to a
   matrix-dictated cluster count. The stack is ``n_layers`` boxes tall
   between the top surface and the ground (``total_depth``), so one box
   height is ``h_box = (total_depth - top_depth) / n_layers`` and each
   box snaps to the nearest shelf (idx 0 = top, 1 = top-1, ...). A
   uniformly-full top stays a single layer instead of being split into
   phantom clusters; ``k_actual`` = deepest occupied shelf + 1.
   ``k_expected`` (from the trailing ``-1`` sentinels) is kept only as
   the reconciliation target that step 4 checks against ``k_actual`` --
   a mismatch is a real matrix-vs-depth disagreement, surfaced rather
   than masked.
6. Build the per-box table (id, depth, layer group, group name) and the
   aggregated counts per group.

The result is a dict that ``run_pipeline`` can fold into its return
value alongside ``firststep``, ``classification``, and ``summary``.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ---------- env loading ----------

def _load_dotenv_simple() -> None:
    """Load env vars into os.environ if not already loaded.

    Search order supports both the standard .env and this repo's
    checked-in daniel.env so local runs work without extra shell setup.
    """
    candidates = [
        Path.cwd() / ".env",
        Path.cwd() / "daniel.env",
        Path(__file__).resolve().parent.parent / ".env",
        Path(__file__).resolve().parent.parent / "daniel.env",
    ]

    try:
        from dotenv import load_dotenv

        for p in candidates:
            if p.is_file():
                load_dotenv(dotenv_path=p, override=False)
                return
    except Exception:
        pass

    for p in candidates:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
        return


# ---------- defaults / constants ----------

CEILING_SIDE_CODE = "245_0"
DEFAULT_INSET_FRAC = 0.30          # keep middle 1 - 2*inset on each axis
MIN_VALID_PIXELS_PER_BOX = 20      # below this, skip the box and log
# Minimum depth gap (metres) that counts as a real layer step, used only
# in the fallback when the rig constant is missing. A real shelf step is a
# box height (~0.1-0.3 m); detector depth noise is ~0.01-0.03 m.
DEFAULT_LAYER_GAP_FLOOR = 0.05


# ---------- Lexington rule check ----------

def verify_lexington_rules(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Validate the side-view per-layer count against the stacking rules.
    Returns {"violate": bool, "reason": Optional[str]}.
    """
    if summary.get("source") == "unresolved":
        return {"violate": True,
                "reason": "step 2 non-grid type classification failed"}

    bcpl = list(summary.get("box_count_per_layer") or [])
    if not bcpl:
        return {"violate": True, "reason": "empty box_count_per_layer"}

    if any(v == -99 for v in bcpl):
        return {"violate": True,
                "reason": "violate stack rule (non-grid): pallet taller "
                          "than standard matrix max (saw -99)"}

    # Allowed -1 patterns: none, last only, or last two only.
    neg_positions = [i for i, v in enumerate(bcpl) if v == -1]
    if len(neg_positions) > 2:
        return {"violate": True,
                "reason": "violate stack rule 1: more than 2 partial layers"}
    # All -1 must be in the last 2 positions.
    n = len(bcpl)
    for i in neg_positions:
        if i < n - 2:
            return {"violate": True,
                    "reason": "violate stack rule 1: a non-top layer is partial"}
    # If top is positive but 2nd-from-top is -1 (physically suspicious).
    if n >= 2 and bcpl[-1] > 0 and bcpl[-2] == -1:
        return {"violate": True,
                "reason": "violate stack rule 1: top is full but layer "
                          "below is partial"}

    return {"violate": False, "reason": None}


# ---------- file discovery ----------

def _list_csvs(root: Path) -> List[Path]:
    return [p for p in root.rglob("*.csv") if p.is_file()]


def find_ceiling_files(
    root_dir: str,
    pallet_id: str,
    side_code: str = CEILING_SIDE_CODE,
) -> Tuple[Path, Path]:
    """Locate the depth_raw and box_coord CSVs for one pallet's ceiling
    view. Errors if either is missing. If multiple match, picks the most
    recently modified.
    """
    root = Path(root_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"root_dir not found: {root}")
    pid = str(pallet_id)

    def _pick(matches: List[Path], kind: str) -> Path:
        if not matches:
            raise FileNotFoundError(
                f"no {kind} CSV found for pallet_id={pid}, side={side_code} "
                f"under {root}"
            )
        matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return matches[0]

    depth_matches: List[Path] = []
    box_matches: List[Path] = []
    for p in _list_csvs(root):
        name = p.name
        if pid not in name or side_code not in name:
            continue
        low = name.lower()
        if "depth_raw" in low:
            depth_matches.append(p)
        elif "box_coord" in low:
            box_matches.append(p)

    depth_path = _pick(depth_matches, "depth_raw")
    box_path = _pick(box_matches, "box_coord")
    return depth_path, box_path


# ---------- offset application ----------

def load_offset_corrected_depth(
    depth_path: Path, offset_path: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load the raw depth grid and the offset-corrected version.
    Returns ``(raw, corrected)`` 2D numpy arrays. Hard-errors on shape
    mismatch (per the design). Both are returned so the downstream
    consumer can show pre-offset and post-offset medians side-by-side
    for debug.
    """
    depth = pd.read_csv(depth_path, header=None, encoding="utf-8-sig").to_numpy(dtype=np.float64)
    offset = pd.read_csv(offset_path, header=None, encoding="utf-8-sig").to_numpy(dtype=np.float64)
    if depth.shape != offset.shape:
        raise ValueError(
            f"shape mismatch: depth {depth.shape} vs offset {offset.shape}"
        )
    # Where offset is NaN (no usable data in calibration), treat as 0 so
    # we don't lose those depth values. The downstream median over the
    # inset will absorb any residual noise.
    offset = np.nan_to_num(offset, nan=0.0)
    return depth, depth - offset


# ---------- per-box depth ----------

def _inset_region(x1: int, x2: int, y1: int, y2: int,
                  H: int, W: int, frac: float) -> Tuple[int, int, int, int]:
    """Shrink the bbox by ``frac`` on each side and clip to image bounds."""
    w = max(0, x2 - x1)
    h = max(0, y2 - y1)
    dx = int(round(w * frac))
    dy = int(round(h * frac))
    xa = max(0, x1 + dx)
    xb = min(W, x2 - dx)
    ya = max(0, y1 + dy)
    yb = min(H, y2 - dy)
    return xa, xb, ya, yb


def per_box_median_depth(
    corrected: np.ndarray,
    x1: int, x2: int, y1: int, y2: int,
    inset_frac: float = DEFAULT_INSET_FRAC,
    min_valid: int = MIN_VALID_PIXELS_PER_BOX,
) -> Optional[float]:
    """Median of finite, non-zero depths inside the central inset.
    Returns None if the region has too few valid pixels.
    """
    H, W = corrected.shape
    xa, xb, ya, yb = _inset_region(x1, x2, y1, y2, H, W, inset_frac)
    if xa >= xb or ya >= yb:
        return None
    patch = corrected[ya:yb, xa:xb]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    if valid.size < min_valid:
        return None
    return float(np.median(valid))


# ---------- clustering ----------

def expected_clusters(box_count_per_layer: List[int]) -> int:
    """k=1, 2, or 3 based on trailing -1 sentinels (after rule check)."""
    n = len(box_count_per_layer)
    if n == 0:
        return 0
    last = box_count_per_layer[-1]
    second = box_count_per_layer[-2] if n >= 2 else None
    if last > 0:
        return 1
    if last == -1 and (second is None or second > 0):
        return 2
    if last == -1 and second == -1:
        return 3
    return 1  # fallback; rule check should have caught everything else


def assign_depth_layers(
    depths: np.ndarray,
    total_depth: float,
    n_layers: int,
    gap_floor: float = DEFAULT_LAYER_GAP_FLOOR,
) -> Tuple[np.ndarray, int, float, Optional[float]]:
    """Assign each ceiling box to a physical top-layer index using the box
    height -- data-driven, NOT forced to a matrix-dictated cluster count.

    The ceiling sees the top-most box of each column; those tops sit on
    shelves one box height apart. The stack is ``n_layers`` boxes tall
    between the top surface (smallest depth) and the ground
    (``total_depth``), so one box height is
    ``h_box = (total_depth - top_depth) / n_layers``. Each box's depth
    snaps to the nearest shelf: ``idx = round((depth - top_depth)/h_box)``
    (idx 0 = top layer, 1 = top-1, ...). A uniformly-full top therefore
    collapses to a single layer instead of being split into phantom
    clusters, and a genuinely partial top shows boxes on deeper shelves.

    Falls back to cutting at raw depth gaps > ``gap_floor`` if the rig
    constant is missing/implausible.

    Returns ``(group_1indexed, k_actual, top_depth, h_box)`` where
    ``group = idx + 1`` and ``k_actual`` = deepest occupied shelf + 1
    (how many layers deep the visible structure goes).
    """
    depths = np.asarray(depths, dtype=float)
    if depths.size == 0:
        return np.array([], dtype=int), 0, 0.0, None
    top_depth = float(np.min(depths))

    h_box: Optional[float] = None
    if total_depth > top_depth and n_layers > 0:
        h_box = (total_depth - top_depth) / n_layers

    if h_box is not None and h_box > gap_floor:
        idx = np.rint((depths - top_depth) / h_box).astype(int)
        idx = np.clip(idx, 0, None)
    else:
        # Fallback: sequential layers cut at raw depth gaps.
        order = np.argsort(depths)
        idx_sorted = np.zeros(depths.size, dtype=int)
        cur = 0
        for i in range(1, depths.size):
            if depths[order[i]] - depths[order[i - 1]] > gap_floor:
                cur += 1
            idx_sorted[i] = cur
        idx = np.empty(depths.size, dtype=int)
        idx[order] = idx_sorted

    groups = idx + 1
    k_actual = int(idx.max()) + 1
    return groups, k_actual, top_depth, h_box


# ---------- main entry ----------

def run_step3(
    summary: Dict[str, Any],
    pallet_id: Optional[str] = None,
    root_dir: Optional[str] = None,
    inset_frac: float = DEFAULT_INSET_FRAC,
    layer_gap_floor: float = DEFAULT_LAYER_GAP_FLOOR,
) -> Dict[str, Any]:
    """Run rule check + offset + clustering. Returns a single dict to
    fold into ``run_pipeline``'s return."""
    _load_dotenv_simple()

    pallet_id = str(pallet_id or summary.get("pallet_id") or "")
    if not pallet_id:
        raise ValueError("pallet_id is required (or must be in summary)")

    if root_dir is None:
        root_dir = os.environ.get("PALLET_DATA_ROOT", "").strip()
    if not root_dir:
        raise ValueError(
            "root_dir not provided and PALLET_DATA_ROOT not in env"
        )

    # 1. Lexington rule check
    verdict = verify_lexington_rules(summary)
    if verdict["violate"]:
        return {
            "pallet_id": pallet_id,
            "violate": True,
            "reason": verdict["reason"],
            "total_box_count": -999,
        }

    # 2. File discovery
    depth_path, box_path = find_ceiling_files(root_dir, pallet_id)
    offset_csv = os.environ.get("OFFSET_CSV", "").strip()
    if not offset_csv:
        raise ValueError("OFFSET_CSV not set in env")

    # 3. Offset application -- keep raw too so callers can show both.
    raw, corrected = load_offset_corrected_depth(depth_path, Path(offset_csv))

    # 4. Per-box median depth, both pre- and post-offset over the same inset.
    boxes_df = pd.read_csv(box_path, encoding="utf-8-sig")
    # Only real cartons count toward the top layer. The ceiling detector
    # can also emit non-box classes (e.g. "cone"), which would inflate the
    # top count and make it disagree with the side-view box count.
    if "class_name" in boxes_df.columns:
        boxes_df = boxes_df[
            boxes_df["class_name"].astype(str).str.strip().str.lower() == "box_rec"
        ]
    per_box_records: List[Dict[str, Any]] = []
    skipped: List[int] = []
    for _, row in boxes_df.iterrows():
        x1, x2 = int(row["x1"]), int(row["x2"])
        y1, y2 = int(row["y1"]), int(row["y2"])
        d_corrected = per_box_median_depth(
            corrected, x1, x2, y1, y2, inset_frac=inset_frac,
        )
        d_raw = per_box_median_depth(
            raw, x1, x2, y1, y2, inset_frac=inset_frac,
        )
        if d_corrected is None:
            skipped.append(int(row["id"]))
            continue
        per_box_records.append({
            "id": int(row["id"]),
            "median_depth_raw": d_raw,
            "median_depth": d_corrected,
        })

    if not per_box_records:
        return {
            "pallet_id": pallet_id,
            "violate": True,
            "reason": "no valid box depths after inset/offset",
            "total_box_count": -999,
        }

    # 5-6. Assign each box to a physical top-layer using the box height
    # (data-driven; NOT forced to a matrix-dictated cluster count). The
    # matrix's k_expected is kept only as the reconciliation target that
    # step 4 checks against k_actual.
    bcpl = list(summary.get("box_count_per_layer") or [])
    k_expected = expected_clusters(bcpl)
    total_depth = float(os.environ.get("total_Depth_from_camera_to_Ground", "0") or 0)
    n_layers = int(summary.get("n_layers") or 0)
    depths = np.array([b["median_depth"] for b in per_box_records])
    labels, k_actual, top_depth, h_box_geom = assign_depth_layers(
        depths, total_depth, n_layers, gap_floor=layer_gap_floor,
    )

    # 7. cluster centres (per-group median depth, ascending) + box height.
    occupied = sorted({int(g) for g in labels})
    sorted_centers = np.array(
        [float(np.median(depths[labels == g])) for g in occupied], dtype=float
    )
    # Prefer the geometry box height; else the observed inter-shelf gap.
    if h_box_geom is not None:
        h_box = float(h_box_geom)
    elif sorted_centers.size >= 2:
        h_box = float(np.median(np.diff(sorted_centers)))
    else:
        h_box = 0.0

    group_names = {1: "top", 2: "top-1", 3: "top-2"}
    per_box_table: List[Dict[str, Any]] = []
    for rec, lbl in zip(per_box_records, labels):
        per_box_table.append({
            "box_id": rec["id"],
            "avg_depth_raw": rec["median_depth_raw"],
            "avg_depth": rec["median_depth"],
            "height_above_ground": total_depth - rec["median_depth"],
            "cluster_group": int(lbl),
            "group_name": group_names.get(int(lbl), f"group{lbl}"),
        })
    per_box_table.sort(key=lambda r: (r["cluster_group"], r["avg_depth"]))

    counts_by_group: Dict[int, int] = {}
    for lbl in labels:
        counts_by_group[int(lbl)] = counts_by_group.get(int(lbl), 0) + 1

    return {
        "pallet_id": pallet_id,
        "violate": False,
        "reason": None,
        "depth_csv": str(depth_path),
        "box_csv": str(box_path),
        "offset_csv": offset_csv,
        "k_expected": k_expected,
        "k_actual": int(k_actual),
        "cluster_centers_depth": sorted_centers.tolist(),
        "h_box_estimate": h_box,
        "top_depth": top_depth,
        "total_depth_from_camera_to_ground": total_depth,
        "per_box": per_box_table,
        "counts_by_group": counts_by_group,
        "skipped_box_ids": skipped,
        "inset_frac": inset_frac,
    }


# ---------- pretty print ----------

def print_step3(result: Dict[str, Any]) -> None:
    print("\n=== step 3 (ceiling top-layer count) ===")
    print(f"pallet_id={result['pallet_id']}")
    if result.get("violate"):
        print(f"VIOLATE: {result['reason']}")
        print(f"total_box_count={result.get('total_box_count')}")
        return
    print(f"depth_csv={result['depth_csv']}")
    print(f"box_csv={result['box_csv']}")
    print(f"k_expected={result['k_expected']}  k_actual={result['k_actual']}  "
          f"h_box_estimate={result['h_box_estimate']:.4f}m")
    print(f"cluster_centers_depth={[round(d, 4) for d in result['cluster_centers_depth']]}")
    print(f"counts_by_group={result['counts_by_group']}")
    if result["skipped_box_ids"]:
        print(f"skipped_box_ids (too few valid pixels): {result['skipped_box_ids']}")
    print("per_box (sorted by cluster, then depth):")
    print(f"  {'box_id':>6} {'depth_raw':>10} {'depth_off':>10} "
          f"{'height':>8}  group_name")
    for r in result["per_box"]:
        raw = r.get('avg_depth_raw')
        raw_s = f"{raw:>10.4f}" if raw is not None else f"{'-':>10}"
        print(f"  {r['box_id']:>6} {raw_s} {r['avg_depth']:>10.4f} "
              f"{r['height_above_ground']:>8.4f}  {r['group_name']}")
