# depth_offset_aggregator.py
#daniel test @4-23-26
#kate @5:04pm 4-23-2026 change radius back to 10
import os
import glob
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

from datetime import datetime

# Try to load .env (use python-dotenv if available, otherwise simple fallback)
def _try_load_dotenv():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        p = os.path.join(os.getcwd(), ".env")
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" in line:
                        k, v = line.split("=", 1)
                        v = v.strip().strip('"').strip("'")
                        os.environ.setdefault(k.strip(), v)

_try_load_dotenv()

try:
    # Python 3.9+
    from zoneinfo import ZoneInfo
    CT_TZ = ZoneInfo("America/Chicago")
except Exception:
    CT_TZ = None


# -----------------------------
# Configuration
# -----------------------------
@dataclass
class Config:
    input_dir: str
    output_dir: Optional[str] = None  # default: same as input_dir

    # Center selection
    center_search_radius: int = 10

    # ROI mode: "percentage_from_center" or "absolute_pixel"
    roi_mode: str = "percentage_from_center"

    # ROI percentage-from-center settings (fractions of width/height, not 0-100)
    # ROI rectangle is centered around the image center:
    # cols: [center_col - left_px, center_col + right_px]
    # rows: [center_row - up_px,   center_row + down_px]
    roi_left_frac: float = 0.20
    roi_right_frac: float = 0.20
    roi_up_frac: float = 0.20
    roi_down_frac: float = 0.20

    # ROI absolute pixel indices (end-exclusive, Python slicing)
    roi_x1: int = 0
    roi_x2: int = 0
    roi_y1: int = 0
    roi_y2: int = 0

    # Usability / outlier
    std_threshold_outlier: float = 3.0

    # If ROI has no non-zero values or std==0, how to handle?
    # options: "accept_all_nonzero", "reject_all", "mean_only"
    std_zero_policy: str = "accept_all_nonzero"

    # Output fill when count==0: "nan" or "zero"
    offset_fill: str = "nan"

    # Save per-image stats file
    save_per_image_stats: bool = True

    # Always save outputs?
    save_outputs: bool = True


# -----------------------------
# Helpers
# -----------------------------
def ct_prefix() -> str:
    """Return YYYYMMDD_HH_MM in Central Time."""
    if CT_TZ is not None:
        now = datetime.now(CT_TZ)
    else:
        # Fallback: local time if zoneinfo unavailable
        now = datetime.now()
    return now.strftime("%Y%m%d_%H_%M")


def list_csv_files(input_dir: str) -> List[str]:
    # files = sorted(glob.glob(os.path.join(input_dir, "*.csv")))
    
    # for both 0 and 90 degree
    files = sorted(glob.glob(os.path.join(input_dir, "img*.csv")))    # de-dupe by absolute path

    # for 0 only
    # files = sorted(glob.glob(os.path.join(input_dir, "img_*_0_*.csv")))

    # for 90 only
    #files = sorted(glob.glob(os.path.join(input_dir, "img_*_90_*.csv")))
    # Inside function : 90 degree or 0 
    seen = set()
    unique = []
    for f in files:
        af = os.path.abspath(f)
        if af not in seen:
            seen.add(af)
            unique.append(af)
    return unique


def read_depth_csv(path: str) -> pd.DataFrame:
    """Read CSV with no header/index, numeric only."""
    df = pd.read_csv(path, header=None)
    return df.astype(np.float32)


def validate_shapes(dfs: Dict[str, pd.DataFrame]) -> Tuple[int, int]:
    shapes = {k: v.shape for k, v in dfs.items()}
    unique_shapes = set(shapes.values())
    if len(unique_shapes) != 1:
        msg_lines = ["ERROR: Not all CSVs share the same shape:"]
        for k, shp in shapes.items():
            msg_lines.append(f"  {os.path.basename(k)}: {shp}")
        raise ValueError("\n".join(msg_lines))
    (h, w) = next(iter(unique_shapes))
    return h, w

# New function find the point closest to avg of the searching area.
def find_center_value(arr: np.ndarray, radius: int) -> Tuple[float,int,int]:
    h, w = arr.shape
    cr, cc = h // 2, w // 2
    center_val = float(arr[cr, cc])

    r0 = max(0, cr - radius)
    r1 = min(h - 1, cr + radius)
    c0 = max(0, cc - radius)
    c1 = min(w - 1, cc + radius)

    # collect valid pixels: (r, c, val, dist2)
    vals = []
    for r in range(r0, r1 + 1):
        dr = r - cr
        for c in range(c0, c1 + 1):
            val = float(arr[r, c])
            if val <= 1 or val > 2.5:
                continue
            dc = c - cc
            dist2 = dr * dr + dc * dc
            vals.append((r, c, val, dist2))

    if not vals:
        return 0.0, 0, 0

    # average of valid values
    avg = float(sum(v[2] for v in vals) / len(vals))

    # choose pixel with minimal absolute difference to avg; tie-breaker: minimal dist2
    best = None  # (abs_diff, dist2, r, c, val)
    for r, c, val, dist2 in vals:
        abs_diff = abs(val - avg)
        key = (abs_diff, dist2)
        if best is None or key < (best[0], best[1]):
            best = (abs_diff, dist2, r, c, val)

    _, _, br, bc, bval = best
    return float(bval), int(bc), int(br)
def find_center_value_old(arr: np.ndarray, radius: int) -> Tuple[float,int,int]:
    """
    Center pixel is (rows//2, cols//2).
    If zero, search within +/- radius and choose closest (Euclidean) pixel with value > 0.
    If none found, return 0.
    """
    h, w = arr.shape
    cr, cc = h // 2, w // 2
    center_val = float(arr[cr, cc])
    #if center_val > 0 and center_val < 2.5:
    #    return center_val

    r0 = max(0, cr - radius)
    r1 = min(h - 1, cr + radius)
    c0 = max(0, cc - radius)
    c1 = min(w - 1, cc + radius)

    best = None  # (dist2, r, c, val)
    for r in range(r0, r1 + 1):
        dr = r - cr
        for c in range(c0, c1 + 1):
            val = float(arr[r, c])
            #print(f"val:",{val})
            if val <= 1 or val > 2.5:
                continue
            dc = c - cc
            dist2 = dr * dr + dc * dc
            if best is None or val < best[3]:
                best = (dist2, r, c, val)
                #print(f"best:",{best[3]})
        

    if best is not None:
        return best[3],best[2],best[1]
    else:
        return 0.0,0,0


def compute_roi_bounds(cfg: Config, h: int, w: int) -> Tuple[int, int, int, int]:
    """
    Returns ROI bounds (r0, r1, c0, c1) using Python slicing semantics:
    rows r0:r1, cols c0:c1 (end-exclusive).
    """
    cr, cc = h // 2, w // 2
    mode = cfg.roi_mode.lower()

    if mode in ("percentage_from_center", "roi_percentage_from_center", "percentage"):
        left_px = int(round(cfg.roi_left_frac * w))
        right_px = int(round(cfg.roi_right_frac * w))
        up_px = int(round(cfg.roi_up_frac * h))
        down_px = int(round(cfg.roi_down_frac * h))

        c0 = cc - left_px
        c1 = cc + right_px + 1
        r0 = cr - up_px
        r1 = cr + down_px + 1

    elif mode in ("absolute_pixel", "roi_absolute_pixel", "absolute"):
        c0, c1 = cfg.roi_x1, cfg.roi_x2
        r0, r1 = cfg.roi_y1, cfg.roi_y2
    else:
        raise ValueError(f"Unknown roi_mode: {cfg.roi_mode}")

    # clamp
    c0 = max(0, c0)
    r0 = max(0, r0)
    c1 = min(w, c1)
    r1 = min(h, r1)

    # validate
    if not (0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w):
        raise ValueError(
            f"Invalid ROI bounds after clamp: rows({r0}:{r1}) cols({c0}:{c1}) for image shape {(h, w)}"
        )

    return r0, r1, c0, c1


def roi_stats(arr: np.ndarray, r0: int, r1: int, c0: int, c1: int) -> Tuple[float, float, int]:
    """Compute mean/std from non-zero ROI values only."""
    roi = arr[r0:r1, c0:c1]
    nz = roi[(roi > 0) & (roi < 2.5)]
    if nz.size == 0:
        return 0.0, 0.0, 0
    return float(nz.mean()), float(nz.std(ddof=0)), int(nz.size)


def usability_mask(arr: np.ndarray, mean_: float, std_: float, cfg: Config) -> np.ndarray:
    """
    Pixel unusable if:
      v == 0 OR abs(v - mean) > k*std
    """
    v = arr
    nonzero = v > 0

    if std_ > 0:
        ok = np.abs(v - mean_) <= (cfg.std_threshold_outlier * std_)
        return nonzero & ok

    # std_ == 0 or ROI empty -> policy
    pol = cfg.std_zero_policy.lower()
    if pol == "accept_all_nonzero":
        return nonzero
    if pol == "reject_all":
        return np.zeros_like(v, dtype=bool)
    if pol == "mean_only":
        return nonzero & (np.abs(v - mean_) <= 0.0)
    raise ValueError(f"Unknown std_zero_policy: {cfg.std_zero_policy}")


# -----------------------------
# Public function
# -----------------------------
def aggregate_depth_offsets(cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame], pd.DataFrame, pd.DataFrame]:
# def aggregate_depth_offsets(cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Compute:
      - df_off_set: per-pixel average depth offset relative to each image’s center depth
      - df_usable: per-pixel usability fraction across images
    Optionally returns per-image stats dataframe if cfg.save_per_image_stats True.

    If cfg.save_outputs True, saves:
      prefix_df_off_set.csv
      prefix_df_usable.csv
      prefix_per_image_stats.csv (optional)

    Returns:
      (df_off_set, df_usable, df_stats_or_None)
    """
    input_dir = cfg.input_dir
    output_dir = cfg.output_dir or input_dir
    if cfg.save_outputs:
        os.makedirs(output_dir, exist_ok=True)

    files = list_csv_files(input_dir)
    if not files:
        raise FileNotFoundError(f"No .csv files found in: {input_dir}")
    print("checking if files exist")
    # Load all CSVs
    dfs: Dict[str, pd.DataFrame] = {}
    print("reading depth files")
    for f in files:
        dfs[f] = read_depth_csv(f)
    print("reading depth files done")
    print("validating shapes")
    # Validate shapes
    h, w = validate_shapes(dfs)
    print("validating shapes done")
    # Pre-allocate accumulators
    sum_offset = np.zeros((h, w), dtype=np.float64)
    count_offset = np.zeros((h, w), dtype=np.int32)
    max_offset = np.full((h, w), -np.inf, dtype=np.float64)
    print("computing ROI bounds")
    # ROI bounds (constant for same shape)
    r0, r1, c0, c1 = compute_roi_bounds(cfg, h, w)
    print("computing ROI bounds done")
    per_image_rows = []
    processed_images = 0

    for idx, (path, df) in enumerate(dfs.items(), start=1):
        arr = df.to_numpy(dtype=np.float32, copy=False)

        # center depth
        #print(f"finding center for: {os.path.basename(path)}")
        center_val,column_center,row_center = find_center_value(arr, cfg.center_search_radius)
        # skip images with no valid center
        if float(center_val) == 0.0:
            print(f"Skipping {os.path.basename(path)}: center_val==0")
            continue

        # mark this image as processed
        processed_images += 1
        # ROI stats
        pal_avg, pal_std, roi_n = roi_stats(arr, r0, r1, c0, c1)

        # usability mask
        usable = usability_mask(arr, pal_avg, pal_std, cfg)

        # offsets relative to center (even if center=0; usability will gate contributions)
        offset = arr.astype(np.float64)-float(center_val)
        mask = usable & (offset > max_offset)
        max_offset[mask] = offset[mask]

        # accumulate only usable pixels
        usable_i = usable.astype(np.int32)
        sum_offset += offset * usable_i
        count_offset += usable_i

        image_usable_ratio = float(usable_i.sum()) / float(h * w)

        if cfg.save_per_image_stats:
            per_image_rows.append({
                "filename": os.path.basename(path),
                "center_row": row_center,
                "center_col": column_center,
                "center_value": center_val,
                "center_search_radius": cfg.center_search_radius,
                "roi_mode": cfg.roi_mode,
                "roi_r0": r0, "roi_r1": r1, "roi_c0": c0, "roi_c1": c1,
                "roi_nonzero_n": roi_n,
                "pallet_avg": pal_avg,
                "pallet_std": pal_std,
                "std_threshold_outlier": cfg.std_threshold_outlier,
                "std_zero_policy": cfg.std_zero_policy,
                "image_usable_ratio": image_usable_ratio,
            })

        if idx % 25 == 0 or idx == len(dfs):
            print(f"Processed {idx}/{len(dfs)}: {os.path.basename(path)} (image_usable_ratio={image_usable_ratio:.1f})")

    N = len(dfs)
    max_offset[np.isneginf(max_offset)] = np.nan
    # Final aggregated outputs
    with np.errstate(divide="ignore", invalid="ignore"):
        off = sum_offset / np.where(count_offset == 0, np.nan, count_offset)

    if cfg.offset_fill.lower() == "zero":
        off = np.nan_to_num(off, nan=0.0)
        max_offset = np.nan_to_num(max_offset, nan=0.0)

    usable_frac = count_offset.astype(np.float64) / float(N)
    df_off_set_max = pd.DataFrame(max_offset)

    df_off_set = pd.DataFrame(off)
    df_usable = pd.DataFrame(usable_frac)
    df_off_set_usable = df_off_set.where(df_usable > 0, other=0.0) #offset search threshold for usable pixels.
    df_offset_max_usable = df_off_set_max.where(df_usable > 0, other=0.0)

    df_stats = None
    if cfg.save_per_image_stats:
        df_stats = pd.DataFrame(per_image_rows)

    # Save outputs
    if cfg.save_outputs:
        prefix = ct_prefix()
        out_off = os.path.join(output_dir, f"{prefix}_df_off_set.csv")
        out_use = os.path.join(output_dir, f"{prefix}_df_usable.csv")
        out_off_usable = os.path.join(output_dir, f"{prefix}_df_off_set_usable.csv")

        df_off_set.to_csv(out_off, header=False, index=False)
        df_usable.to_csv(out_use, header=False, index=False)
        df_off_set_usable.to_csv(out_off_usable, header=False, index=False)

        print(f"\nSaved:\n  {out_off}\n  {out_use}")

        out_off_max = os.path.join(output_dir, f"{prefix}_df_off_set_max.csv")
        df_offset_max_usable.to_csv(out_off_max, header=False, index=False)
        print(f"  {out_off_max}")

        if cfg.save_per_image_stats and df_stats is not None:
            out_stats = os.path.join(output_dir, f"{prefix}_per_image_stats.csv")
            df_stats.to_csv(out_stats, index=False)
            print(f"  {out_stats}")

    return df_off_set, df_usable, df_stats, df_off_set_usable, df_offset_max_usable


#
# Summary of Python/off_set_function_v1.py — 12 steps / functions:
# File-level setup — imports, NumPy/Pandas, and Central Time handling (zoneinfo) for timestamping.
# Configuration — dataclass Config defines input/output, ROI modes, thresholds, policies, and save flags.
# Timestamp helper — ct_prefix() returns a Central-Time YYYYMMDD_HH_MM string for output filenames.
# File discovery — list_csv_files(input_dir) finds unique CSVs using the img*.csv pattern and returns sorted absolute paths.
# CSV reader — read_depth_csv(path) loads a headerless numeric CSV into a pandas.DataFrame with float32.
# Shape validation — validate_shapes(dfs) ensures all loaded CSVs share the same shape and returns (h, w).
# Center selection — find_center_value(arr, radius) finds the center pixel (or nearest nonzero within radius) and returns its value.
# ROI calculation — compute_roi_bounds(cfg, h, w) returns ROI slice bounds (r0, r1, c0, c1) for configured mode (percentage or absolute) with clamping and validation.
# ROI statistics — roi_stats(arr, r0, r1, c0, c1) computes mean, std, and nonzero count over nonzero ROI pixels.
# Usability mask logic — usability_mask(arr, mean_, std_, cfg) returns a boolean mask marking pixels usable (nonzero and not outlier) honoring std_zero_policy.
# Main aggregator — aggregate_depth_offsets(cfg):
# discovers files (list_csv_files) and loads them (read_depth_csv);
# validates shapes (validate_shapes);
# preallocates sum_offset and count_offset;
# computes ROI bounds (compute_roi_bounds);
# loops per-image: find center (find_center_value), compute ROI stats (roi_stats), build usable mask (usability_mask), compute per-pixel offset, accumulate sums/counts, collect per-image rows and periodic progress prints.
# Finalize & output — inside aggregate_depth_offsets:
# compute averaged offsets (off) with nan handling and optional zero fill (cfg.offset_fill);
# compute usable fraction (usable_frac);
# build DataFrames df_off_set, df_usable, and masked df_off_set_usable (keep offsets where df_usable > 0.5, else 0.0);
# optionally save CSVs and per-image stats;
# return (df_off_set, df_usable, df_stats, df_off_set_usable).