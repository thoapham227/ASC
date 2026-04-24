import re
import warnings
from pathlib import Path
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image
import os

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

    # Ensure these two common defaults exist (won't override .env or real env vars)
    os.environ.setdefault("DISPLAY_INPUT_DIR", r"C:\\temporary_things\\offset_ASC\\Python test\\display_input")
    os.environ.setdefault("OFFSET_CSV", r"C:\\temporary_things\\offset_ASC\\Python test\\csv_output\\20260423_16_07_df_off_set_usable.csv")
_try_load_dotenv()

from typing import Tuple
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


def find_center_value_old(arr: np.ndarray, radius: int) -> Tuple[float, int, int]:
    """
    Center pixel is (rows//2, cols//2).
    If zero, search within +/- radius and choose closest (Euclidean) pixel with value > 0.
    If none found, return 0.
    """
    h, w = arr.shape
    cr, cc = h // 2, w // 2
    center_val = float(arr[cr, cc])
    # if center_val > 0 and center_val < 2.5:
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
            # print(f"val:",{val})
            if val <= 0 or val > 2.5:
                continue
            dc = c - cc
            dist2 = dr * dr + dc * dc
            if best is None or val < best[3]:
                best = (dist2, r, c, val)
                # print(f"best:",{best[3]})

    if best is not None:
        return best[3], best[2], best[1]
    else:
        return 0.0, 0, 0


# ----------------------------
# 1) Find pallet IDs
# ----------------------------
def find_pallet_ids(folder: str, prefix: str = "img_245_") -> list:
    """
    Scan folder for files matching:
      img_245_*_*_depth_raw.csv
    Return list of ids: "*_*" (e.g., "0_1774990876").
    """
    folder_path = Path(folder)
    pattern = re.compile(rf"^{re.escape(prefix)}(.+?)_depth_raw\.csv$", re.IGNORECASE)

    ids: list[str] = []
    for p in folder_path.glob(f"{prefix}*_depth_raw.csv"):
        m = pattern.match(p.name)
        if m:
            ids.append(m.group(1))

    return sorted(set(ids))


# ----------------------------
# Helpers: load CSV arrays robustly
# ----------------------------
def load_csv_as_array(csv_path: Path) -> np.ndarray:
    """Load numeric CSV into numpy array (2D or flattened)."""
    arr = np.genfromtxt(csv_path, delimiter=",", dtype=np.float32)
    return np.array(arr, dtype=np.float32)


def ensure_2d(arr: np.ndarray, target_hw: tuple[int, int] | None, name: str) -> np.ndarray:
    """Ensure arr is 2D; reshape 1D to (H,W) based on target_hw."""
    if arr.ndim == 2:
        return arr
    if arr.ndim == 1:
        if target_hw is None:
            raise ValueError(f"{name} is 1D and target_hw not provided; cannot reshape.")
        h, w = target_hw
        if arr.size != h * w:
            raise ValueError(f"{name} size {arr.size} != H*W ({h*w}). Cannot reshape.")
        return arr.reshape((h, w))
    raise ValueError(f"{name} has unsupported ndim={arr.ndim} shape={arr.shape}")


def clip_box(x1, x2, y1, y2, w, h):
    """Clip box coords to image bounds and ensure at least 1px size."""
    x1 = int(max(0, min(x1, w - 1)))
    x2 = int(max(0, min(x2, w)))
    y1 = int(max(0, min(y1, h - 1)))
    y2 = int(max(0, min(y2, h)))

    if x2 <= x1:
        x2 = min(w, x1 + 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)
    return x1, x2, y1, y2


def center_box_region(x1, x2, y1, y2, center_frac: float, w: int, h: int):
    """Compute centered sub-region inside bbox."""
    bw = x2 - x1
    bh = y2 - y1
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0

    sub_w = bw * center_frac
    sub_h = bh * center_frac

    nx1 = int(round(cx - sub_w / 2.0))
    nx2 = int(round(cx + sub_w / 2.0))
    ny1 = int(round(cy - sub_h / 2.0))
    ny2 = int(round(cy + sub_h / 2.0))

    return clip_box(nx1, nx2, ny1, ny2, w, h)


def masked_mean(region: np.ndarray, ignore_zeros: bool = True) -> float:
    """Mean of region; optionally ignore zeros."""
    if ignore_zeros:
        valid = region[region > 0]
        return float(np.mean(valid)) if valid.size else float("nan")
    return float(np.mean(region))


# ----------------------------
# Stats formatting + layout helpers
# ----------------------------
def fmt_num(x: float) -> str:
    return "nan" if np.isnan(x) else f"{x:.3f}"


def format_detection_one_liner(det: dict) -> str:
    """
    One-line per detection to save space:
      id, conf, full raw/off, ctr raw/off
    (No box coords, no class, no center_frac)
    """
    conf = det.get("confidence", np.nan)
    conf_str = "NA" if conf is None or np.isnan(conf) else f"{conf:.3f}"
    return (
        f"id={det['det_id']:>3} conf={conf_str} | "
        f"full r={fmt_num(det['raw_full'])} o={fmt_num(det['off_full'])} | "
        f"ctr r={fmt_num(det['raw_ctr'])} o={fmt_num(det['off_ctr'])}"
    )


def choose_stats_columns(n_items: int, max_cols: int = 5) -> int:
    """
    Choose number of columns for stats based on detection count.
    You can tune thresholds if needed.
    """
    if n_items <= 10:
        return 2
    if n_items <= 22:
        return 3
    if n_items <= 36:
        return 4
    return min(max_cols, 5)


def choose_font_size(n_items: int) -> int:
    """Adaptive font sizing for stats text."""
    if n_items <= 10:
        return 11
    if n_items <= 22:
        return 10
    if n_items <= 36:
        return 9
    if n_items <= 55:
        return 8
    return 7


def split_sequential(items: list[str], n_cols: int) -> list[str]:
    """
    Split items sequentially into n_cols columns (readable order).
    Each column is a single multi-line string.
    """
    if not items:
        return [""] * n_cols
    per_col = math.ceil(len(items) / n_cols)
    cols = []
    for c in range(n_cols):
        start = c * per_col
        end = min((c + 1) * per_col, len(items))
        cols.append("\n".join(items[start:end]))
    return cols + [""] * (n_cols - len(cols))


def draw_multi_column_text(ax, col_texts: list[str], font_size: int):
    """
    Draw N columns of text inside an axis using normalized coordinates.
    """
    ax.axis("off")
    n_cols = len(col_texts)
    # column x positions evenly spaced
    xs = np.linspace(0.01, 0.99, n_cols + 1)[:-1]
    col_width = 0.98 / n_cols

    for i, txt in enumerate(col_texts):
        ax.text(
            xs[i], 0.98,
            txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            family="monospace",
            fontsize=font_size,
            bbox=dict(facecolor="white", alpha=0.90, edgecolor="gray", pad=6),
        )


# ----------------------------
# 2) Render one page for an ID (images + subset of stats)
# ----------------------------
def render_page(
    pallet_id: str,
    img_rgb: Image.Image,
    depth_offset: np.ndarray,
    det_stats: list[dict],
    det_lines: list[str],
    page_idx: int,
    total_pages: int,
    stats_font_size: int,
    stats_cols: int,
    center_value: float = float("nan"),   # NEW (default for backwards compatibility)
    center_row: int = 0,                  # NEW
    center_col: int = 0,
    show: bool = True,
    save_path: Path | None = None,
):
    """
    Render a figure for a given page of detections.
    Uses top+bottom stats axes plus middle (RGB, depth).
    """
    W, H = img_rgb.size

    # More image space: keep stats rows shorter
    fig = plt.figure(figsize=(18, 8), constrained_layout=False)
    gs = GridSpec(
        3, 2, figure=fig,
        height_ratios=[0.75, 2.5, 0.75],   # allocate more to images
        width_ratios=[1.35, 1.0]
    )

    ax_stats_top = fig.add_subplot(gs[0, :])
    ax_rgb = fig.add_subplot(gs[1, 0])
    ax_depth = fig.add_subplot(gs[1, 1])
    ax_stats_bot = fig.add_subplot(gs[2, :])

    # Split the lines into top and bottom halves
    half = math.ceil(len(det_lines) / 2)
    top_items = det_lines[:half]
    bot_items = det_lines[half:]

    top_cols = split_sequential(top_items, stats_cols)
    bot_cols = split_sequential(bot_items, stats_cols)

    ax_stats_top.set_title("Detection Stats (Top)")
    draw_multi_column_text(ax_stats_top, top_cols, font_size=stats_font_size)

    # RGB panel
    ax_rgb.imshow(img_rgb)
    ax_rgb.set_title(f"{pallet_id} - RGB + Boxes (IDs only)")
    ax_rgb.axis("off")

    # Draw boxes (full and center) + minimal id tag
    for d in det_stats:
        x1, x2, y1, y2 = d["x1"], d["x2"], d["y1"], d["y2"]
        cx1, cx2, cy1, cy2 = d["cx1"], d["cx2"], d["cy1"], d["cy2"]

        ax_rgb.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                       fill=False, linewidth=2, edgecolor="lime"))
        ax_rgb.add_patch(plt.Rectangle((cx1, cy1), cx2 - cx1, cy2 - cy1,
                                       fill=False, linewidth=2, edgecolor="yellow", linestyle="--"))

        ax_rgb.text(
            x1, max(0, y1 - 3),
            f"id={d['det_id']}",
            fontsize=9,
            color="black",
            bbox=dict(facecolor="white", alpha=0.55, edgecolor="none", pad=1)
        )

    # Depth panel: 0 depth = white
    masked = np.ma.masked_where(depth_offset == 0, depth_offset)
    cmap = plt.cm.viridis.copy()
    cmap.set_bad(color="white")

    im = ax_depth.imshow(masked, cmap=cmap)
    ax_depth.set_title("Depth Offset Map (0=white)")
    ax_depth.axis("off")

    center_txt = f"center={fmt_num(center_value)}  (r={center_row}, c={center_col})"
    ax_depth.text(
        0.02, 0.98,
        center_txt,
        transform=ax_depth.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        color="black",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=3),
    )

    # Smaller colorbar to preserve depth-map area
    cbar = fig.colorbar(im, ax=ax_depth, fraction=0.035, pad=0.02)
    cbar.ax.tick_params(labelsize=8)

    ax_stats_bot.set_title("Detection Stats (Bottom)")
    draw_multi_column_text(ax_stats_bot, bot_cols, font_size=stats_font_size)

    fig.suptitle(
        f"Pallet ID: {pallet_id} | Page {page_idx+1}/{total_pages} | center={fmt_num(center_value)}",
        y=0.98
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path:
        fig.savefig(save_path, dpi=200)
        print(f"[{pallet_id}] Saved page -> {save_path}")

    if show:
        plt.show()

    else:
        plt.close(fig)


# ----------------------------
# 3) Process one ID (with optional pagination)
# ----------------------------
def process_one_id(
    folder: str,
    pallet_id: str,
    offset_csv: str,
    prefix: str = "img_245_",
    center_frac: float = 0.50,
    ignore_zeros: bool = True,
    show: bool = True,
    save_dir: str | None = None,
    paginate: bool = True,
    max_items_per_page: int = 60,
    max_cols: int = 5,
    center_search_radius: int = 10,  # NEW parameter (default 10)

):
    folder_path = Path(folder)
    depth_path = folder_path / f"{prefix}{pallet_id}_depth_raw.csv"
    color_path = folder_path / f"{prefix}{pallet_id}_color.jpg"
    box_path = folder_path / f"{prefix}{pallet_id}_color_box_coord.csv"
    offset_path = Path(offset_csv)

    if not depth_path.exists():
        warnings.warn(f"[{pallet_id}] Missing depth file: {depth_path}")
        return None
    if not color_path.exists():
        warnings.warn(f"[{pallet_id}] Missing color image: {color_path}")
        return None
    if not box_path.exists():
        warnings.warn(f"[{pallet_id}] Missing box coord file: {box_path}")
        return None
    if not offset_path.exists():
        warnings.warn(f"[{pallet_id}] Missing offset file: {offset_path}")
        return None

    # Load RGB image
    img = Image.open(color_path).convert("RGB")
    W, H = img.size

    # Load arrays
    raw_depth = ensure_2d(load_csv_as_array(depth_path), target_hw=(H, W), name="raw_depth")
    offset = ensure_2d(load_csv_as_array(offset_path), target_hw=(H, W), name="offset")
    depth_offset = raw_depth - offset

    center_value, center_col, center_row = find_center_value(raw_depth, center_search_radius)

    # Load detections
    df = pd.read_csv(box_path)

    det_stats = []
    for i, row in df.iterrows():
        x1, x2 = int(row["x1"]), int(row["x2"])
        y1, y2 = int(row["y1"]), int(row["y2"])
        x1, x2, y1, y2 = clip_box(x1, x2, y1, y2, W, H)

        cx1, cx2, cy1, cy2 = center_box_region(x1, x2, y1, y2, center_frac, W, H)

        raw_full_region = raw_depth[y1:y2, x1:x2]
        off_full_region = depth_offset[y1:y2, x1:x2]
        raw_ctr_region = raw_depth[cy1:cy2, cx1:cx2]
        off_ctr_region = depth_offset[cy1:cy2, cx1:cx2]

        det_id = int(row.get("id", i))
        conf = row.get("confidence", np.nan)

        det_stats.append({
            "det_id": det_id,
            "confidence": float(conf) if conf is not None and not pd.isna(conf) else np.nan,
            "x1": x1, "x2": x2, "y1": y1, "y2": y2,
            "cx1": cx1, "cx2": cx2, "cy1": cy1, "cy2": cy2,
            "raw_full": masked_mean(raw_full_region, ignore_zeros=ignore_zeros),
            "off_full": masked_mean(off_full_region, ignore_zeros=ignore_zeros),
            "raw_ctr": masked_mean(raw_ctr_region, ignore_zeros=ignore_zeros),
            "off_ctr": masked_mean(off_ctr_region, ignore_zeros=ignore_zeros),
        })

    # Sort by det_id for stable reading
    det_stats = sorted(det_stats, key=lambda d: d["det_id"])

    # Build compact lines
    lines = [format_detection_one_liner(d) for d in det_stats]

    # Choose columns + font based on how many items are being rendered
    # (if paginating, base on per-page count; else base on all)
    def cols_and_font(n):
        return choose_stats_columns(n, max_cols=max_cols), choose_font_size(n)

    out_dir = Path(save_dir) if save_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    if paginate and len(lines) > max_items_per_page:
        total_pages = math.ceil(len(lines) / max_items_per_page)
        for p in range(total_pages):
            start = p * max_items_per_page
            end = min((p + 1) * max_items_per_page, len(lines))

            page_lines = lines[start:end]
            page_stats = det_stats[start:end]

            stats_cols, font_size = cols_and_font(len(page_lines))
            save_path = (out_dir / f"{prefix}{pallet_id}_viz_p{p+1}.png") if out_dir else None

            render_page(
                pallet_id=pallet_id,
                img_rgb=img,
                depth_offset=depth_offset,
                det_stats=page_stats,
                det_lines=page_lines,
                page_idx=p,
                total_pages=total_pages,
                stats_font_size=font_size,
                stats_cols=stats_cols,
                center_value=center_value,
                center_row=center_row,  # NEW
                center_col=center_col,  # NEW
                show=show,
                save_path=save_path,
            )
    else:
        stats_cols, font_size = cols_and_font(len(lines))
        save_path = (out_dir / f"{prefix}{pallet_id}_viz.png") if out_dir else None
        render_page(
            pallet_id=pallet_id,
            img_rgb=img,
            depth_offset=depth_offset,
            det_stats=det_stats,
            det_lines=lines,
            page_idx=0,
            total_pages=1,
            stats_font_size=font_size,
            stats_cols=stats_cols,
            center_value=center_value,
            center_row=center_row,  # NEW
            center_col=center_col,  # NEW
            show=show,
            save_path=save_path,
        )

    # Optional: save a CSV of stats
    if out_dir:
        out_csv = out_dir / f"{prefix}{pallet_id}_stats.csv"
        pd.DataFrame(det_stats).to_csv(out_csv, index=False)
        print(f"[{pallet_id}] Saved stats -> {out_csv}")

    return pd.DataFrame(det_stats)


# ----------------------------
# 4) Run all IDs
# ----------------------------
def run_all(
    folder: str,
    offset_csv: str,
    prefix: str = "img_245_",
    center_frac: float = 0.50,
    ignore_zeros: bool = True,
    show: bool = True,
    save_dir: str | None = None,
    paginate: bool = True,
    max_items_per_page: int = 60,
    center_search_radius: int = 10,  # NEW parameter

):
    ids = find_pallet_ids(folder, prefix=prefix)
    print(f"Found {len(ids)} ids")

    for pid in ids:
        print(f"Processing: {pid}")
        process_one_id(
            folder=folder,
            pallet_id=pid,
            offset_csv=offset_csv,
            prefix=prefix,
            center_frac=center_frac,
            ignore_zeros=ignore_zeros,
            show=show,
            save_dir=save_dir,
            paginate=paginate,
            max_items_per_page=max_items_per_page,
            center_search_radius= center_search_radius,  # NEW parameter

        )


if __name__ == "__main__":
    # Use environment overrides if present
    FOLDER = os.getenv("DISPLAY_INPUT_DIR", r"C:\\temporary_things\\offset_ASC\\Python test\\display_input")
    OFFSET_CSV = os.getenv("OFFSET_CSV", r"C:\\temporary_things\\offset_ASC\\Python test\\csv_output\\20260423_16_07_df_off_set_usable.csv")

    run_all(
        folder=FOLDER,
        offset_csv=OFFSET_CSV,
        center_frac=0.50,
        ignore_zeros=True,
        show=False,
        save_dir="display_output/",          # set to a folder to save PNG(s) + CSV per id
        paginate=True,          # turn off if you always want single figure
        max_items_per_page=60,  # if many detections, it will create multiple pages
        center_search_radius=70,  # optional, defaults to 10 if omitted
    )