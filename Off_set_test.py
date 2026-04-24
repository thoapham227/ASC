from off_set_function_v1 import Config, aggregate_depth_offsets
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

_try_load_dotenv()

cfg = Config(
    input_dir=os.getenv("INPUT_DIR", r"C:\\temporary_things\\offset_ASC\\Python test\\csv_input"),
    output_dir=os.getenv("OUTPUT_DIR", r"C:\\temporary_things\\offset_ASC\\Python test\\csv_output"),

    # optional:
    # output_dir=r"C:\\Users\\sesa655336\\Downloads\\offset_asc_picture\\out",

    roi_mode="percentage_from_center",
    roi_left_frac=0.15,
    roi_right_frac=0.05,
    roi_up_frac=0.1,
    roi_down_frac=0.10,
    # roi_mode= "roi_absolute_pixel",
    # roi_x1= 150,
    # roi_x2 = 569,
    # roi_y1 = 200,
    # roi_y2= 980,

    center_search_radius=70,
    std_threshold_outlier=1.2,
    std_zero_policy="accept_all_nonzero",

    offset_fill="nan",
    save_per_image_stats=True,
    save_outputs=True,
)
df_off_set, df_usable, df_stats, df_off_set_usable, df_offset_max_usable = aggregate_depth_offsets(cfg)

print(df_off_set.shape, df_usable.shape, df_off_set_usable.shape, df_offset_max_usable.shape)

# print(df_off_set.shape, df_usable.shape)
if df_stats is not None:
    print(df_stats.head())


import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from off_set_function_v1 import Config, compute_roi_bounds

arr = df_off_set_usable.to_numpy(dtype=np.float64)
h, w = arr.shape
# Compute ROI bounds (r0, r1, c0, c1) using the same helper as the aggregator
r0, r1, c0, c1 = compute_roi_bounds(cfg, h, w)
# Plot heatmap and ROI bounding box
fig, ax = plt.subplots(figsize=(12, 6))
im = ax.imshow(arr, cmap="magma", interpolation="nearest", aspect="auto")
# -- Highlight 0.0 values in white ---
zero_mask = (arr == 0.0)
# Create an overlay that shows white where arr == 0.0, transparent elsewhere
overlay = np.zeros((*arr.shape, 4))  # RGBA
overlay[zero_mask] = [1, 1, 1, 1]    # white fully opaque
ax.imshow(overlay, interpolation="nearest", aspect="auto")
# -------------------------------------

ax.add_patch(
    Rectangle(
        (c0 - 0.5, r0 - 0.5),           # Rectangle lower-left in image coords (col, row)
        width=(c1 - c0),
        height=(r1 - r0),
        edgecolor="red",
        facecolor="none",
        linewidth=2,
    )
)
ax.set_title("df_off_set_usable heatmap with ROI bounding box")
ax.set_xlabel("column")
ax.set_ylabel("row")
fig.colorbar(im, ax=ax, label="offset value")
plt.tight_layout()

 
from datetime import datetime
from zoneinfo import ZoneInfo

# Use env var for plot output dir as well
output_dir = os.getenv("PLOT_OUTPUT_DIR", r"C:\\temporary_things\\offset_ASC\\Python test")

timestamp = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y%m%d_%H_%M")
# ✅ SAVE FIGURE (Central Time)
filename = f"{timestamp}_CT_plot_of_usable_off_set.png"
out_path = os.path.join(output_dir, filename)

plt.savefig(out_path, dpi=300, bbox_inches="tight")

print(f"Saved plot to: {out_path}")
plt.show()
