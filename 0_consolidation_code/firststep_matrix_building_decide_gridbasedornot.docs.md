# Step 1 — Per-side matrix building and grid-based decision

Module: `Firststep_matrix_building_decide_gridbasedornot.py`

Step 1 takes a pallet's detection CSVs (+ paired side images) and
produces, per side, a matrix of width-type tokens (`w` / `l` / `s`) with
one row per detected stack layer. It also decides whether the pallet as
a whole is **grid-based** (uniform rectangular stacking), **non-grid**,
or **UKN** (unknown / insufficient information), and — for grid pallets
— derives a `box_count_per_layer` straight from the pallet's own bottom
layer.

Step 2 picks up from these matrices when the pallet is non-grid; steps
3 and 4 consume the grid decision plus `box_count_per_layer`. UKN
pallets (`gridbased=-1`) are short-circuited by `run_pipeline` with
`total_box_count=-111` and never reach steps 2/3/4.

This document walks the file top to bottom and explains what each
section does and why.

---

## Inputs and conventions

- **Per-side detection files** (`.csv`, `.xlsx`, `.xls`) with columns
  `x1, x2, y1, y2` (plus optional `id`, `confidence`, `class_*`). Each
  row is one box.
- **Paired side images** (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`,
  `.tiff`) — only used to recover image height (PIL optional; falls back
  to `y2.max()`).
- **Side codes** baked into the filename:

  | Code     | Side  | Meaning |
  |----------|-------|---------|
  | `152_0`  | Side1 | front   |
  | `152_90` | Side2 | left    |
  | `122_0`  | Side3 | back    |
  | `122_90` | Side4 | right   |
  | `245_0`  | Side5 | top1    |
  | `245_90` | Side6 | top2    |

- **Box geometry**: `w = x2-x1`, `h = y2-y1`, `cx, cy` = box center.
  Image coordinates are y-down, so **larger cy = lower on the pallet**.
- **Matrix orientation**: every matrix the file emits is **top → bottom**
  (row 0 = top layer of pallet, row -1 = bottom). The bottom-aligned
  reading direction is shared with `Standard_matrix_260217_v2.txt` and
  with step 2.
- **Width tokens**: `s` (single mode — `decide_two_type` couldn't split
  cleanly), `w` (narrower cluster), `l` (wider cluster).
- **Stack-view sides only**: Side5/Side6 are top-view photos; their
  "rows" are footprint rows, not stack layers. The grid rules operate
  on `_STACK_VIEW_SIDES = {Side1..Side4}` only, but Side5/Side6 are
  still analyzed and kept in the result.

## Tunable thresholds (`Params` dataclass)

| Name | Default | What it controls |
|---|---|---|
| `spread_mode` | `"mad"` | Robust spread estimator (`mad` or `std`). |
| `slant_corr_thresh` | 0.25 | `|corr(cx, cy)|` above which slant correction is considered. |
| `slant_xspan_factor` | 0.60 | Min cx span (as fraction of median box width) before slant correction is allowed. |
| `eps_factor` | 0.35 | Layer-cluster `eps` as a fraction of median box height. |
| `gap_ratio_thresh` | 0.55 | Distinguishes "bimodal-ish" cy gaps (distinct layers) from "unimodal-ish" (noise). |
| `max_boxes_per_layer` | 5 | Penalty kicks in when a layer cluster has more than this many boxes. |
| `width_ratio_min` | 1.20 | `mean_large / mean_small` minimum for a true two-width split. |
| `width_sep_mult` | 2.0 | Cluster separation must exceed `sep_mult * max(spread)` to accept two widths. |
| `middle_front_back_min_per_col` | 1 | Each of the 3 cx columns must have at least this many boxes. Lowered from 3 to allow 3-bottom + 1-partial-top MFB layouts (4-box minimum). |
| `middle_front_back_area_ratio` | 1.18 | Middle column's area_median vs the worse side must beat this. |
| `middle_front_back_w_ratio` | 1.10 | Width-ratio fallback if area-ratio is borderline. |
| `middle_front_back_h_ratio` | 1.05 | Height-ratio fallback. |
| `middle_front_back_cluster_gap_min_frac` | 0.5 | Min adjacent-center gap (as fraction of median box width). Rejects k=3 splitting a noisy single column. |
| `enable_height_correction` | True | Whether to use height-aware y2 signal (one of the multi-candidate layer-clustering options). |
| `height_corr_beta` | 0.40 | Blending factor for height-correction (when `enable_height_correction=True`). `y2 = beta * (H - cy) + (1-beta) * cy`. Higher beta favors the height-corrected signal; lower beta favors raw cy. |

Defaults are treated as load-bearing — don't change without
revalidating output on the sample pallets and the Batch 2 set.

---

## 1. Robust statistics

### `mad(x)`, `robust_sigma(x, mode)`
Median absolute deviation and the MAD-based robust sigma
(`1.4826 * mad`). Used everywhere instead of std so that a single
outlier (a misdetected huge or tiny box) doesn't blow up the spread
estimate.

### `fit_line(x, y)`, `corr_abs(x, y)`
Least-squares slope/intercept and `|corr|`. Used by slant correction:
when boxes on a side are arranged on a tilted line (camera tilt /
pallet lean), `cy ≈ m*cx + b`, and `cy - m*cx` clusters more cleanly
into layers.

---

## 2. IO

### `load_detections(path)`
Reads the YOLO detection file (csv / xlsx). Uses `utf-8-sig` to strip a
BOM (Batch-2 CSVs ship with one, which would otherwise corrupt the
first column header into `﻿class_id`). Coerces numeric columns,
drops rows with missing bounding-box coords (NaN), **and drops zero-
bbox placeholder rows** where `x2 <= x1` or `y2 <= y1`. YOLO emits a
row of zeros when a side has no detections; without this filter the
side would read as 1 box and the UKN gate wouldn't trip. Finally,
synthesizes an `id` column if missing.

### `get_image_height(image_path, df)`
Returns the image height in pixels. Tries PIL on the image; falls back
to `df["y2"].max()` if PIL is unavailable or the image is missing.
Used only downstream for slant-correction diagnostics; matrix-building
itself doesn't need the true image height.

---

## 3. 1-D k-means

### `kmeans_1d_k(x, k, n_init, max_iter, seed)`
Hand-rolled k-means on a 1-D array, with `n_init` percentile-seeded
restarts and SSE selection. Returns `{labels, centers, sse}` with
centers and labels **remapped left → right** (small → large), so
downstream code can rely on label order being position order. Returns
`None` if `x.size < k` — **every caller must guard this**.

Used for:
- `decide_two_type` (width split: k=2).
- Column splits in `build_matrix_from_columns` and
  `detect_middle_front_back` (k=3).

No sklearn dependency — keeps the runtime footprint minimal for the
Crosser Edge Node.

---

## 4. Width typing: `w` / `l` / `s`

### `decide_two_type(values, ratio_min, sep_mult, spread_mode)`
Tries to split the box-width array into two clusters. Accepts the
split iff both **ratio** (`mean_large / mean_small >= ratio_min`) and
**separation** (`|mean_large - mean_small| > sep_mult * max(spread)`)
guards pass. Without those guards, noisy single-width pallets would
get spuriously typed as two-width.

Returns `(ok, dbg, labels01)` where `labels01[i]` is 0 for small / 1
for large boxes when `ok`; `None` for `labels01` when the split is
rejected.

### `label_width_types(df, ...)`
Wrapper that turns the labels into a `[w / l / s]` array. `s` ("single
mode") is the verdict when `decide_two_type` rejects the split — the
pallet has only one width class.

---

## 5. Layer detection (greedy 1-D cluster on cy)

### `greedy_cluster_1d(v, eps)`
Sorted-pass greedy 1-D clustering: walk values in ascending order,
extend the current cluster while the next value is within `eps` of the
running median, else open a new cluster. Robust because the running
median (not running mean) anchors the cluster.

### `detect_layers_cluster(v, median_h, eps_factor, gap_ratio_thresh)`
Wraps `greedy_cluster_1d` with adaptive `eps`. Examines the gap
quantiles in sorted `v`:

- **bimodal-ish** (`d25/d75 < gap_ratio_thresh`): two distinct gap
  scales exist (small within-layer, large between-layer). Set
  `eps = max(eps_h, 1.5 * d25)` — generous within-layer tolerance.
- **unimodal-ish** (`d25/d75 >= gap_ratio_thresh`): gaps look uniform
  (noise, not layers). Set `eps = max(1.0, min(eps_h, 0.45 * d50))` —
  tighter, so we don't over-merge.

Why two regimes: when layers are clearly separated the d25 gap is
genuinely small, and we want to be lenient within a layer; when boxes
are scattered we want to err toward fewer false merges.

### `layers_from_labels(labels, v_used)` and `score_layers(...)`
Turn cluster labels into a `list[list[int]]` of row indices, sorted
top → bottom by ascending median `cy`. `score_layers` ranks a layering
by `between_median / (within_median + 1e-6)`, with a multiplicative
penalty `0.85^over` when any layer has more than `max_boxes_per_layer`
boxes (almost certainly a wrongly-merged layer).

**Multi-candidate clustering**: when analyzing a normal side (not middle-
front-back), the code now computes three candidate layer-detection signals
and scores each:

1. **raw_cy** — always available (baseline).
2. **slant-corrected cy_adj = cy - m*cx** — when `|corr(cx,cy)| ≥
   slant_corr_thresh` AND `xspan > slant_xspan_factor * median_w`.
   Corrects for tilted/slanted box arrangements due to camera angle
   or pallet lean.
3. **height-aware y2** — when `enable_height_correction=True`. Uses
   `y2 = beta * (H - cy) + (1-beta) * cy` where `H` is image height.
   Corrects for perspective bias: thin boxes (smaller h) have cy
   shifted upward relative to thicker boxes at the same physical
   height. The beta parameter (default 0.40) blends the corrected
   signal with raw cy.

Each signal is clustered with `greedy_cluster_1d` and scored. The
signal with the highest score wins and is used for the final matrix.
This ensures correction only applies when it measurably improves
layer quality, avoiding over-correction on pallets where raw cy
clustering is already correct.

---

## 6. Middle-front-back detection

### `detect_middle_front_back(df, ...)`
Detects sides with a 3-column structure where the **middle column** is
physically offset in depth — either closer to the camera ("front") or
farther ("back"). Both directions break row-based layer clustering
identically (the middle column's cy is perspective-shifted from the
side columns'), so both fire the same flag and downstream code routes
the side to a column-based matrix build.

**Minimum 4 boxes per side** (early-return otherwise): a 3-bottom + 1-
partial-top layout is the smallest physically valid MFB signal. Below
4 boxes there's no 3-column structure to detect.

Guards (in order):
1. `min_per_col` boxes per column (default 1; rejects only the truly
   empty-column case).
2. **Balanced columns** (`max - min ≤ 1`): two physically-stacked
   columns can't have wildly different heights.
3. **Cluster gap ≥ `cluster_gap_min_frac * median_box_width`**:
   adjacent column centers must be far enough apart to plausibly
   represent distinct columns. Two touching boxes have centers ~1.0
   box-width apart, so a gap below 0.5 box-widths would mean >50%
   overlap — not physical. This rejects the false positive where YOLO
   emits one wide detection per layer and k=3 splits its cx noise into
   three artificial sub-clusters.
4. **Middle is an outlier vs BOTH sides** — front: `mid > max(left,
   right)` on area and one of (w, h); back: `mid < min(left, right)`.
   Comparing against `max`/`min` (not the average) ensures the middle
   isn't merely bigger than one side by coincidence.

Returns `(flag, dbg)`. The debug dict carries the direction, the
cluster centers, the gap ratio, and every ratio computed — useful
when a side surprisingly does or doesn't fire.

---

## 7. Matrix builders

### `build_matrix_from_layers(df, layers)`
Standard build for normal sides. Layers come in top → bottom order
from `layers_from_labels`; within each layer, sort left → right by
`cx`. Result: row 0 = top, row -1 = bottom; each row is left → right.

### `build_matrix_from_columns(df, k=3, n_init=12)`
Used only for middle-front-back sides. Splits boxes into `k` columns
by cx kmeans, sorts each column top → bottom by `cy` (small cy = top),
then composes rows.

**Columns are bottom-aligned**: when a column is shorter than the
tallest, the missing rows are filled with `None` at the **top** of
that column, so every column's bottom box lands on the bottom matrix
row. This matches the physical fact that boxes settle to the bottom
of a stack.

Returns `(matrix_ids, matrix_types, debug)` or `(None, None, debug)`
when kmeans fails.

---

## 8. Per-side analysis

### `analyze_pallet(detections_path, image_path, params)`
End-to-end per-side analysis:

1. Load detections, compute `w, h, cx, cy`.
2. Width-type every box (`label_width_types`).
3. Try `detect_middle_front_back`.
4. **If middle-front-back**: route to `build_matrix_from_columns`.
   Fall back to layer build if column kmeans somehow fails.
5. **Otherwise (normal side)**: Compute layers using multi-candidate
   clustering:
   - Candidate 1: **raw_cy** (always)
   - Candidate 2: **slant-corrected cy_adj** (if `|corr(cx, cy)| ≥
     slant_corr_thresh` AND `xspan > 0.6 * median_w`)
   - Candidate 3: **height-aware y2** (if `enable_height_correction=True`;
     uses `y2 = beta * (H - cy) + (1-beta) * cy` to correct for
     perspective bias in thin boxes)
   - Score each candidate with `score_layers()` 
   - Pick the signal with highest score
   - `build_matrix_from_layers` using the winning signal.

Returns `{num_layers, matrix_ids, matrix_types, method_used,
middle_front_back, width_mode, debug}` — `method_used` is one of
`layers::raw_cy`, `layers::slant_adj (m=<slope>)`, `layers::height_corrected_y2 (beta=<beta>)`,
or `middle_front_back_columns`, and `debug` carries the middle-front-back
debug dict, layer-detection diagnostics (including all candidate scores),
width-typing debug, and the full `Params` snapshot.

---

## 9. Side-code mapping and file pairing

### `_SIDE_CODE_TO_NAME`, `_ORDERED_CODES`, `_ORDERED_SIDES`
The canonical side-code ↔ side-name map. `_STACK_VIEW_SIDES`
(`Side1..Side4`) is the subset used by the grid rules and the grid
box-count; `_STACK_VIEW_ORDER` is the same set in clockwise order for
opposite-pair iteration.

### `_extract_side_code_from_name(filename)`
Pulls the side code out of a filename. First tries each known code as
a token (`152_0`, `122_90`, …); falls back to a generic
`\d{2,3}_\d{1,2}` pattern.

### `_find_files_containing_id(root_dir, pallet_id)`
Recursive scan: returns `(detection_paths, image_paths)`. **Skips
`*_depth*.csv`** — Batch-2 folders include `_depth_raw.csv` and
`_depth_corrected.csv` alongside YOLO detections, and step 1 must not
try to parse those.

### `_normalize_stem(stem)` and `_pair_detection_with_image(...)`
Strips suffixes like `_box_coord`, `_detection`, `_img` so a detection
file pairs with its image even when their stems differ. Pairing prefers
same-directory exact matches → same-directory prefix matches →
any-directory exact → any-directory prefix.

---

## 10. Grid per-layer box count

### `compute_grid_box_count_per_layer(matrices_by_side)`
Used **only** when the pallet is grid-based. The pallet's own bottom
layer is the standard (grid pallets are uniform top to bottom):

- `front_width = max(|Side1[-1]|, |Side3[-1]|)`
- `depth      = max(|Side2[-1]|, |Side4[-1]|)`
- `capacity   = front_width * depth`

`max` (not `min`) is intentional: single-side under-detection
shouldn't shrink the capacity. The fact that Side1 lost a box
shouldn't make Side3's correct count wrong.

Then for each layer `i` (0 = bottom, `i = N-1` = top), the layer is
**full** iff every available side has, at that height, a row whose
length equals that side's own bottom-row length. Result:

- `box_count_per_layer[i] = capacity` if full, else `-1`.
- **No `-99` sentinel** — grid uses the pallet's own bottom as the
  standard, so there is nothing to be "beyond max" against. (The `-99`
  sentinel only exists in the non-grid step-2 result.)

Returned dict: `{box_count_per_layer, per_layer_capacity, front_width,
depth, bottom_lens_by_side}`. When no stack-view sides are available,
returns empty bcpl with `reason = "no_stack_view_sides"`.

---

## 11. Grid-based decision

The grid decision lives in two places: a short-priority pipeline in
`build_pallet_side_matrices` (UKN gate → negative width check → MFB
short-circuit → call `decide_grid_based`), and the two-rule core in
`decide_grid_based` itself. Each later step only runs when the earlier
ones don't fire.

### `_adaptive_top_skip(n_layers)`
Returns how many top rows to ignore when judging per-side internal
consistency. The top of a stack is where boxes get added/removed
first, so it's the partial-fill zone.

- `n_layers >= 3` → skip **2** (canonical Lexington partial zone).
- `n_layers == 2` → skip **1** (still respect the partial-top
  assumption).
- `n_layers <= 1` → skip **0** (the whole side IS the bottom).

Matrices are top → bottom, so the helper drops `mat[:skip]` (the top
rows) and keeps `mat[skip:]` (the stable, bottom-aligned portion).

### `_per_side_consistent(mat)` (Rule A per side)
Returns `(has_evidence, consistent, stable_lens)`. The stable portion
is `mat[skip:]` per `_adaptive_top_skip`. A side passes iff every
stable row has the **same** box count (`max == min`, strict — YOLO
doesn't miss boxes; count differences are real, per the user-stated
domain rule). A side with no stable rows (`has_evidence=False`)
abstains.

### `_pair_agrees(matA, matB)` (Rule B per pair)
Returns `(agrees, info)`. A pair agrees when:
- both sides are non-empty,
- `|len(matA) - len(matB)| <= _PAIR_NROWS_TOL` (= 1),
- in the bottom-aligned stable block (the bottom `common - skip` rows
  of each, where `common = min(len(matA), len(matB))` and `skip =
  _adaptive_top_skip(common)`), `|len(rowA) - len(rowB)| <=
  _PAIR_LEN_TOL` (= 1) for every row.

Tolerance of ±1 forgives the rare YOLO bbox merge/split on one of the
two paired sides; it isn't meant to forgive missed boxes (those don't
happen per the domain rule).

### `decide_grid_based(matrices_by_side)`
**Caller must filter to stack-view sides only.** The full priority
pipeline (UKN → negative → MFB → here) is implemented in
`build_pallet_side_matrices` (§12) — `decide_grid_based` is just steps
4–5.

The two rules over `Side1..Side4`:

1. **Rule A — per-side internal consistency.** Every side with
   evidence must pass `_per_side_consistent`. Sides with no stable
   rows abstain. Rule A passes iff `sides_inconsistent == []`.
2. **Rule B — opposite-side pair agreement.** Side1↔Side3 and
   Side2↔Side4 are each evaluated with `_pair_agrees`. Rule B passes
   iff `agreeing / len(pair_results) >= 0.5` (at least half the
   evaluable pairs agree).

**Decision**: `gridbased = ruleA AND ruleB`; `status = "grid"` when 1,
`"nongrid"` otherwise.

**Defensive UKN return**: if `pair_results` is empty (neither
opposite pair has both sides detected), the function returns
`gridbased=-1, status="ukn"`. In practice the caller's UKN gate
(§12) catches this earlier, but the path is kept so direct callers
with degenerate input still get a meaningful result.

The reason string concatenates which rules failed when `gridbased = 0`
or `-1`. Returned dict carries every rule outcome, the per-pair info,
the per-side stats, and the `status` field.

---

## 12. Top-level orchestration

### `build_pallet_side_matrices(pallet_id, root_dir, params)`
The single entry that produces every step-1 output. The grid decision
walks four checks in strict priority order; the first to fire wins.

1. `_find_files_containing_id` to gather detection/image paths.
2. For each detection: extract side code → side name, pair with image,
   run `analyze_pallet`. Collect matrices, matrix_ids, debug.
3. Build `sides_middle_front_back` (any side, including top-view, that
   `analyze_pallet` flagged) and the per-side `side_width_modes` dict.
4. **UKN gate.** Compute `missing_or_empty_stack_sides` (any of
   Side1..Side4 not in `sides_found`, or present with an empty
   matrix). If non-empty, return immediately with `gridbased=-1,
   status="ukn", reason="ukn_missing_stack_sides: [...]"`. Skip the
   grid box-count computation. This is the **single source of truth**
   for missing-side detection; `run_pipeline` reads `gridbased == -1`
   and short-circuits with `total_box_count = -111`.
5. **Negative width check.** With all 4 stack-view sides detected, if
   every one's `width_mode == "two_type"` (no `s` anywhere), return
   `gridbased=0, status="nongrid",
   reason="negative_check_all_4_stack_sides_two_type_width"`. One
   spurious w/l split on a single side from camera angle is common;
   four independent cameras agreeing on a two-cluster split is strong
   evidence the boxes really are heterogeneous.
6. **MFB short-circuit.** If `sides_middle_front_back` is non-empty,
   return `gridbased=1, status="grid",
   reason="middle_front_back_implies_grid"`. The detector itself runs
   on every side including top-view; this short-circuit honors
   whichever side flagged it. (See "Known issues" for the case where
   a top-view side fires it — outcome is correct but the reason
   string mentions Side5/Side6.)
7. **Rule A + Rule B.** Filter to stack-view sides, call
   `decide_grid_based`. Annotate with `sides_evaluated_for_grid`.
8. If `gridbased = 1` (steps 6 or 7), call
   `compute_grid_box_count_per_layer` and merge its fields into
   `grid_info`.

Returns:
```python
{
  "pallet_id": str,
  "root_dir": str,
  "params": dict,
  "sides_found": ["Side1", "Side2", ...],
  "matrices_by_side": {side: matrix_of_tokens},
  "matrix_ids_by_side": {side: matrix_of_box_ids},
  "side_codes_found": {side: "152_0", ...},
  "middle_front_back_pallet": bool,
  "sides_middle_front_back": [side, ...],
  "grid_info": {
      "gridbased": -1 | 0 | 1,
      "status": "grid" | "nongrid" | "ukn",
      "reason": str,
      "side_width_modes": {side: "single" | "two_type"},
      # UKN path also includes:
      #   "missing_or_empty_stack_sides": [side, ...]
      # rule-A+B path also includes:
      #   "rule_a_per_side_consistency", "rule_b_pair_agreement",
      #   "rule_b_pair_agreement_ratio", "sides_inconsistent",
      #   "pair_results", "side_stats", "sides_evaluated_for_grid"
      # when gridbased=1: box_count_per_layer, per_layer_capacity,
      #                   front_width, depth, bottom_lens_by_side
  },
  "debug_by_side": {side: {detections_path, image_path, side_code,
                           num_layers, method_used, middle_front_back,
                           width_mode, debug}},
  "num_detection_files_found": int,
  "num_image_files_found": int,
}
```

---

## 13. CLI

### `main(pallet_id, root_dir, argv)`
Parses CLI args (`pallet_id`, `root_dir`); when called from an IDE
without args, the `__main__` block hard-codes sample IDs and pulls
`root_dir` from `.env`'s `PALLET_DATA_ROOT`. Prints the result as JSON
(minus `debug_by_side`, which is large), then a per-side matrix dump
and the gridbased verdict.

```powershell
# Step 1 only
python Firststep_matrix_building_decide_gridbasedornot.py <pallet_id> <root_dir>

# Step 1 + Step 2 + Step 3 + Step 4 (the usual entry point)
python Secondstep_classify_nongrid_type.py <pallet_id> <root_dir>
```

The `__main__` block has sample pallet IDs commented for each regime:

- `1768240129` — middle-front-back,
- `1768351915` — non-grid,
- `1768355562` — grid.

---

## Known issues / gotchas

- **Multi-candidate layer clustering is adaptive and score-based.** When
  multiple layer-detection signals are available (raw_cy, slant-adj,
  height-corrected y2), the code scores each and picks the highest-scoring
  signal. This means correction is only applied when it measurably improves
  layer quality. However, the scoring metric (between_median / within_median)
  may not always agree with human intuition on "best" clustering. If you
  suspect a signal was chosen incorrectly, inspect the `layer_debug` dict in
  firststep's debug output to see the all candidate scores and the winner.
  Set `enable_height_correction=False` in Params to disable height-aware
  correction and fall back to raw_cy and slant-adj only.
- **Sentinel cheat sheet** — `-1` (layer differs from bottom / partial),
  `-99` (non-grid: layer above the matched type's `max_number_of_layer`),
  `-111` (UKN: insufficient information, emitted by `run_pipeline` for
  `gridbased == -1`), `-999` (Lexington-rule violation or step 4
  matrix-vs-depth conflict). All four can appear in pipeline output
  and mean very different things — don't conflate.
- **Rule A is strict equality, not tolerance.** A single side with one
  noisy row (e.g. one layer reading 3 boxes where the rest read 2)
  fails rule A and the whole pallet becomes non-grid. This is
  intentional per the domain rule "YOLO doesn't miss boxes; count
  differences are real." Batch 2 pallet `1778162469` is an example:
  Side1/Side3 are uniform `[2]*8`, but Side2/Side4 show one row of
  count 2 amid otherwise count-3 rows — pallet correctly classifies
  as non-grid.
- **MFB on a top-view side** is honored by the short-circuit. Batch 2
  pallet `1778168815` is a clean 3×3×5 grid where MFB happens to fire
  on Side5 (top camera, lens-distortion artifact). The outcome is
  still correct (grid), and rule A+B would also classify it correctly
  on Side1..Side4 alone — but the audit-trail reason string mentions
  Side5. If you care about the reason string for top-view-only MFB
  cases, filter `sides_middle_front_back` to `_STACK_VIEW_SIDES` in
  step 6 of §12.
- **Negative width check can reject genuine grid pallets** when angle
  noise causes `decide_two_type` to split widths on **all 4** stack-
  view sides simultaneously. This is rare (one camera commonly misfires;
  four simultaneously is strong evidence). Batch 2 pallet
  `1778168815` is also the example here — it correctly stays non-grid
  per user policy because all 4 sides show `two_type`.
- **UKN is single-sourced in firststep.** `run_pipeline`'s UKN gate
  just reads `gridbased == -1` from `grid_info` and bails with
  `total_box_count = -111`. Don't add a parallel missing-side check
  downstream.
- **Side5 / Side6** are excluded from rule A and rule B (their rows
  are footprint rows, not stack layers). They are **not** excluded
  from the MFB short-circuit — see above.
- **`kmeans_1d_k` returns `None` for `< k` points** — every caller
  guards this (`build_matrix_from_columns` returns
  `(None, None, dbg)`; `detect_middle_front_back` returns `(False,
  {"reason": "kmeans_failed"})`).
- **Width split conservatism**: `decide_two_type` is deliberately
  strict (ratio AND separation). On pallets with mild w-distribution
  spread, the verdict is `s` (single mode) rather than a spurious
  `w/l` split. Downstream step 2 treats an all-`s` row as
  `auto_pass_uniform` for the wls test.
- **No external standard is consulted in step 1.** Grid pallets use
  the pallet's own bottom layer; non-grid pallets are deferred to
  step 2.
- **Slant correction only fires** when both the `xspan` and the
  `|corr(cx, cy)|` thresholds are met. On a side with too few boxes
  or a near-vertical stack, raw cy is used.