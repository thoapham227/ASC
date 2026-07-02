# Step 1 — Per-side matrix building and grid decision

> Note: `cy` is measured downward, so **smaller `cy` = higher on the pallet**.

Module: `Firststep_matrix_building_decide_gridbasedornot.py`

Step 1 turns a pallet's detection CSVs into, per side, a matrix of
width-type tokens (`w`/`l`/`s`), one row per stack layer. It then
decides whether the pallet is **grid** (uniform rectangular stacking),
**non-grid**, or **UKN** (insufficient info), and for grid pallets
derives `box_count_per_layer` from the pallet's own bottom layer.

Downstream: step 2 classifies non-grid pallets; steps 3–4 consume the
grid decision and `box_count_per_layer`. UKN pallets (`gridbased=-1`)
are short-circuited by `run_pipeline` to `total_box_count=-111`.

---

## Conventions

- **Detection files** (`.csv`/`.xlsx`) have columns `x1,x2,y1,y2`
  (+ optional `id`, `confidence`, `class_*`); one row per box.
- **Side codes** are in the filename:

  | Code | Side | View |
  |---|---|---|
  | `152_0` | Side1 | front |
  | `152_90` | Side2 | left |
  | `122_0` | Side3 | back |
  | `122_90` | Side4 | right |
  | `245_0` | Side5 | top1 |
  | `245_90` | Side6 | top2 |

- **Geometry**: `w=x2-x1`, `h=y2-y1`, `cx,cy`=center. Coords are
  y-down, so **larger cy = lower on the pallet**.
- **Matrix orientation**: every matrix is **top→bottom** (row 0 = top
  layer, row -1 = bottom), each row left→right by `cx`.
- **Tokens**: `w` (narrower cluster), `l` (wider cluster), `s` (single
  width — `decide_two_type` couldn't split cleanly).
- **Stack-view sides only**: Side5/Side6 are top-view; their rows are
  footprint, not layers. Grid rules use `_STACK_VIEW_SIDES =
  {Side1..Side4}` only (Side5/6 are still analyzed and returned).

## Key trust rule (bounding boxes are unreliable)

Detected bounding boxes are **oversized** — the box `h` is roughly 2×
the true layer spacing. So **layer clustering trusts the box center
(`cy`), never the box height.** The `eps_factor`/`median_h` machinery
survives only as a fallback for degenerate sides (see §5).

---

## 1. Robust statistics
- `mad`, `robust_sigma` — MAD-based spread (`1.4826*mad`), used instead
  of std so one misdetected box doesn't blow up the estimate.

## 2. IO
- `load_detections(path)` — reads YOLO CSV (`utf-8-sig` strips the
  Batch-2 BOM), coerces numerics, drops NaN rows **and zero-bbox
  placeholder rows** (`x2<=x1` or `y2<=y1`; YOLO emits all-zeros when a
  side has no detections — without this the UKN gate wouldn't trip),
  synthesizes `id` if missing.

## 3. 1-D k-means — `kmeans_1d_k(x, k, ...)`
Hand-rolled (no sklearn) k-means on a 1-D array with percentile-seeded
restarts. Labels/centers remapped small→large so label order = position
order. Returns `None` when `x.size < k` — **every caller must guard.**
Used by `decide_two_type` (k=2) and the k=3 column splits.

## 4. Width typing — `w`/`l`/`s`
- `decide_two_type(values, ratio_min, sep_mult, ...)` — splits an array
  into two clusters, accepting only if **ratio** (`mean_large/mean_small
  >= ratio_min`) **and separation** (`|Δmean| > sep_mult*max(spread)`)
  both hold. Returns `(ok, dbg, labels01)`. Deliberately strict, so
  noisy single-width sides stay `s` rather than a spurious `w/l` split.
- `label_width_types(df, ...)` — maps the labels to a `[w/l/s]` array
  (`s` when the split is rejected).

## 5. Layer detection (cluster on `cy`)

### `greedy_cluster_1d(v, eps)`
Sorted greedy 1-D clustering: walk ascending, extend the current
cluster while the next value is within `eps` of the running **median**,
else start a new cluster. The running median (not mean) anchors it.

### `detect_layers_cluster(v, median_h, ...)` — gap-valley `eps`
Chooses `eps` from the distribution of consecutive `cy` gaps, **not**
from box height:

1. Sort `v`, take consecutive diffs. In a real stack these are
   bimodal: small *within-layer* gaps and large *between-layer* gaps.
2. `decide_two_type` on the diffs. **If confidently bimodal**, set
   `eps = ½·(max within-gap + min between-gap)` — squarely in the
   valley (`gap_mode="gap_valley"`).
3. **Fallback** (few boxes / not confidently bimodal): legacy formula
   `eps = max(eps_h, 1.5·d25)` when gaps look bimodal-ish, else
   `max(1, min(eps_h, 0.45·d50))`, where `eps_h = eps_factor·median_h`.

**Why:** boxes are oversized, so `median_h` (~2× the true spacing) made
the old height-based `eps` overshoot the real inter-layer gap. Greedy
clustering then chained a slightly-high box (e.g. a perspective-tilted
right-column box) up into the layer above. The valley sits between the
largest within-layer gap and the smallest between-layer gap, so normal
within-layer tilt no longer causes a false merge.

### `layers_from_labels`
Turns cluster labels into `list[list[int]]` (one list of box indices per
layer), sorted top→bottom by median `cy`.

## 6. Middle-front-back — `detect_middle_front_back(df, ...)`
Detects a 3-column side whose **middle column** is depth-offset — closer
("front", middle boxes larger) or farther ("back", smaller). Both break
row-based `cy` clustering the same way (the middle column's `cy` is
perspective-shifted from the sides at the same physical layer), so both
fire one flag and route the side to a column-based build. Needs ≥4 boxes.
Guards, in order:
1. `min_per_col` boxes per column.
2. **Balanced columns** (`max-min ≤ 1`).
3. **Cluster gap ≥ `cluster_gap_min_frac·median_box_width`** — rejects
   k=3 splitting one wide detection's cx-noise into fake columns.
4. **Consensus outlier test.** A real depth offset scales the middle
   column's area, width, AND height together, so instead of one hard area
   gate we require:
   - the middle is the **unanimous extreme** — larger than both sides on
     area *and* w *and* h (front), or smaller on all three (back); and
   - it clears **≥`min_votes` (2) of 3** per-dimension ratio bars
     (`area_ratio`, `w_ratio`, `h_ratio`), which are gentle (1.10 / 1.05 /
     1.05) since the cross-dimension agreement carries the robustness.

   Debug reports `front_votes` / `back_votes` alongside the direction.
   (Guards 2–3 keep the gentle bars from firing on a uniform side split
   by noise.)

**Cross-side inference.** The vote is still per-side, and the same offset
can look much milder from the opposite camera (front on one side ⇒ back
on the other) and miss the vote. So the orchestrator (§12) pairs
Side1↔Side3 and Side2↔Side4: if one side fires MFB and its partner is
**structurally eligible** (passed guards 1–3 — `mf_dbg` has a
`direction`) but didn't fire, the partner is re-run with
`force_middle_front_back=True` and routed to the column build too. It
only takes effect if the partner really has three balanced columns.

## 7. Matrix builders
- `build_matrix_from_layers(df, layers)` — normal sides. Row 0 = top;
  within a row, sort left→right by `cx`.
- `build_matrix_from_columns(df, k=3, ...)` — MFB sides only. Split into
  `k` cx columns, stack each top→bottom by `cy`, compose rows.
  **Bottom-aligned**: shorter columns get `None` padding at the *top*,
  so every column's bottom box lands on the bottom row.

## 8. Per-side analysis — `analyze_pallet(..., drop_background=False)`
1. Load, compute `w,h,cx,cy`.
2. **Other-pallet removal** (`drop_background=True`, stack sides only),
   two stages: `_drop_background_boxes` (pallet *behind*) then
   `_drop_edge_background_by_cx` (pallet *to the side*). Both dropped-id
   lists are merged into `debug.background_dropped`.
3. Width-type boxes.
4. `detect_middle_front_back`.
5. If MFB → `build_matrix_from_columns` (fall back to layers if kmeans
   fails). Else → cluster `cy` (§5) → `build_matrix_from_layers`.

Returns `{num_layers, matrix_ids, matrix_types, method_used,
middle_front_back, width_mode, debug}` (debug includes
`background_dropped`).

### `_drop_background_boxes(df, ratio_thresh)` — pallet *behind*
Removes detections from a pallet standing **behind** this one — those
boxes appear dramatically shorter, so the sorted box heights show one
large multiplicative jump between the near (real) boxes and the far ones.
Split at the biggest consecutive-height ratio and keep the taller group,
but only if that ratio ≥ **`background_height_ratio`** (1.5). Height is
orientation-invariant on stack sides (a box stands the same height
regardless of w/l facing), so within-pallet variation is only
perspective/top-thinning (≤~1.3×), well below a background jump (≥1.6×).

### `_drop_edge_background_by_cx(df, empty_frac, minority_max_frac)` — pallet *to the side*
Catches a pallet off to one side, whose boxes the height filter misses
(they aren't shorter). A separate pallet sits beyond an empty **aisle** —
an x-strip covered by **no box**. Find the widest such strip; if it's ≥
**`background_cx_empty_frac`** × median box width and the smaller side is
≤ **`background_cx_minority_max_frac`** of all boxes, drop that side. It
measures empty space between box *edges*, not centre spacing, so mixing
`w`/`l` facings can't fake an aisle: within a pallet, adjacent columns'
boxes touch/overlap in x whatever their orientation. Deliberately
conservative (bias: keep background over cutting a real box).

**Both are stack-sides-only** — on a top-view (ceiling) image box height
flips with orientation and cx layout differs, so both would
false-trigger. Caller (`build_pallet_side_matrices`) passes
`drop_background=True` for `_STACK_VIEW_SIDES` only.

**Tuning (in `Params`):** `background_height_ratio` (1.5),
`background_cx_empty_frac` (1.0 — "a whole box could fit in the gap";
raise = stricter/removes fewer), `background_cx_minority_max_frac` (0.34).
All three bias toward under-removal; raise the two ratios to be even more
conservative.

## 9. Side-code mapping & file pairing
- `_SIDE_CODE_TO_NAME`, `_STACK_VIEW_SIDES/_ORDER` — the canonical maps.
- `_find_files_containing_id(root_dir, pid)` — recursive scan returning
  `(detection_paths, image_paths)`; **skips `*_depth*.csv`** (those are
  step-3 depth grids, not detections).
- `_normalize_stem`, `_pair_detection_with_image` — strip suffixes
  (`_box_coord`, `_img`, …) so a detection pairs with its image; prefers
  same-dir exact → same-dir prefix → any-dir exact → any-dir prefix.

## 10. Grid per-layer box count — `compute_grid_box_count_per_layer`
Grid only; the pallet's own bottom layer is the standard:
- `front_width = max(|Side1[-1]|, |Side3[-1]|)`
- `depth = max(|Side2[-1]|, |Side4[-1]|)`, `capacity = front_width·depth`
- `max` (not `min`) so single-side under-detection can't shrink capacity.

Per layer `i` (0=bottom): **full** iff every available side's row at
that height has its own bottom-row length → entry `capacity`, else `-1`.
No `-99` here (grid measures against itself, nothing is "beyond max").

## 11. Grid decision
- `_adaptive_top_skip(n)` — rows to ignore at the top (partial-fill
  zone): `n≥3→2`, `n==2→1`, `n≤1→0`.
- `_per_side_consistent(mat)` (**Rule A**) — every stable row
  (`mat[skip:]`) has the **same** length (strict equality: per the
  domain rule "YOLO doesn't miss boxes; count differences are real").
  A side with no stable rows abstains.
- `_pair_agrees(matA, matB)` (**Rule B**) — opposite pair agrees when
  both exist, `|Δrows| ≤ 1`, and per-row `|Δlen| ≤ 1` in the
  bottom-aligned stable block.
- `decide_grid_based(...)` (**stack-view sides only**) — `gridbased =
  RuleA AND RuleB`, where Rule B needs ≥ half of evaluable pairs
  (Side1↔Side3, Side2↔Side4) to agree. Returns `-1/ukn` defensively if
  no pair is evaluable.

## 12. Orchestration — `build_pallet_side_matrices(pid, root_dir, params)`
The step-1 entry point. Analyzes each side (`drop_background=True` for
stack sides), then applies **cross-side MFB inference** (§6) over the
Side1↔Side3 / Side2↔Side4 pairs, then walks four checks in **strict
priority** (first to fire wins):
1. **UKN gate** — any of Side1..4 missing or empty → `gridbased=-1,
   -111 downstream`. Single source of truth for missing sides.
2. **Negative width check** — all 4 stack sides `two_type` (no `s`
   anywhere) → `gridbased=0` (four cameras agreeing on w/l is real
   heterogeneity, not angle noise).
3. **MFB short-circuit** — any MFB side → `gridbased=1`.
4. **Rule A + Rule B** — `decide_grid_based` on stack sides.

If `gridbased=1`, merges `compute_grid_box_count_per_layer`. Returns
`pallet_id, sides_found, matrices_by_side, matrix_ids_by_side,
side_codes_found, middle_front_back_pallet, sides_middle_front_back,
grid_info, debug_by_side, num_*_files_found`.

## 13. CLI — `main(pallet_id, root_dir, argv)`
Prints the result JSON (minus large `debug_by_side`), the per-side
matrices, and the verdict.
```powershell
python Firststep_matrix_building_decide_gridbasedornot.py <pallet_id> <root_dir>
```

---

## Gotchas
- **Sentinels**: `-1` (layer differs from bottom / partial), `-99`
  (non-grid: layer above the matched type's max), `-111` (UKN), `-999`
  (rule violation or step-4 matrix-vs-depth conflict). Don't conflate.
- **Never re-derive `eps` from box height** — bboxes are oversized; use
  the gap-valley on `cy` (§5). This is the fix for the "top box pulled
  into the wrong layer" class of errors.
- **Rule A is strict equality**, so one genuinely different row makes
  the pallet non-grid — intentional per the domain rule.
- **MFB can fire on a top-view side** (lens distortion); the outcome is
  still correct but the reason string names Side5/6. Filter
  `sides_middle_front_back` to `_STACK_VIEW_SIDES` in check 3 if the
  reason string matters.
- **UKN is single-sourced** in step 1; don't add a parallel missing-side
  check downstream.
- **Other-pallet removal is stack-sides-only** (§8) — both the height
  stage (pallet behind) and the cx-aisle stage (pallet to the side). On
  ceiling top-views box height flips with orientation and the cx layout
  differs, so both would wrongly drop real boxes. All three thresholds
  bias toward under-removal (keep background over cutting a real box);
  tune them in `Params`.
- **`kmeans_1d_k` returns `None` for `< k` points** — callers guard it.