# Step 2 — Non-grid pallet type classifier

Module: `Secondstep_classify_nongrid_type.py`

Step 2 takes step 1's per-side matrices and finds which entry in
`Standard_matrix_260217_v2.txt` the pallet matches, plus the rotation
that aligns Side1..Side4 to the standard's Front/Left/Back/Right. The
same module is the **end-to-end entry point** (`run_pipeline`): it runs
step 1, classifies non-grid pallets, then runs step 3 (ceiling top
count) and step 4 (consolidation).

---

## Conventions
- **Matrices are top→bottom** (row 0 = top), for both the pallet and the
  standard.
- **Tokens**: `w` (narrower), `l` (wider), `s` (single-mode width).
- **Compared block**: comparisons drop the top `TOP_LAYERS_EXCLUDED` (2)
  rows of the pallet (partial top layers) and bottom-align with the
  standard's tail. Pallets with ≤2 rows compare all rows.

| Threshold | Default | Controls |
|---|---|---|
| `TOP_LAYERS_EXCLUDED` | 2 | Top rows dropped from current before comparing. |
| `MAX_UNMATCHED_WLS_ROW_PER_SIDE_NONTOP2` | 1 | Test 3: per-side non-top-2 rows allowed to disagree. |
| `MIN_WLS_SIDES_PASSING` | 2 | Test 3: of 4 sides, how many must pass. |

---

## 1. Standard loading
- `load_standard(path)` — strips the `STANDARD =` prefix and
  `ast.literal_eval`s the rest; resolves relative to the module dir.
- `_validate_standard(...)` — checks each type has a positive
  `max_number_of_layer`, a `capacity_boxes_by_layer_from_bottom` of that
  length, and Front/Left/Back/Right sides (`None` or a list of
  `max_number_of_layer` rows of `{w,l,s}` tokens). Errors name
  path/type/side/row.

## 2. Compared-block helpers
- `_compared_block_size(m, n)` — tail rows to compare: drop
  `TOP_LAYERS_EXCLUDED` from current (unless nothing left), clamp to `n`.
- `_compared_block_indices(...)` — bottom-aligned slice indices.
- `_block_is_uniform(...)` — `(uniform, common_token)`; used by test 3.

## 3. The three tests (accept iff all pass)
All results are saved regardless, so the printer shows what failed.

- **Test 1 — `_test1_maxlayer`**: pallet fits, `N_current ≤
  max_number_of_layer`. A shorter pallet of the same pattern still
  matches; taller fails.
- **Test 2 — `_test2_shape`**: per side under the rotation, every
  compared-block row has equal length on pallet and standard. `None` std
  auto-passes. Overall passes iff all 4 sides pass.
- **Test 3 — `_test3_wls`**: per-side mode is `none_skipped` (std
  `None`), `auto_pass_uniform` (either block all one token — no info to
  check), or `checked` (both mixed → exact positional match, no
  wildcards; passes if `unmatched_rows ≤
  MAX_UNMATCHED_WLS_ROW_PER_SIDE_NONTOP2`). A side is `perfect` only if
  `checked` with 0 unmatched. Aggregate passes iff `sides_passing ≥
  MIN_WLS_SIDES_PASSING`.

## 4. Top-layer fullness
- `_classify_top_layer(...)` — one row at `top_index` (0=topmost);
  `full = len(cur_row)==len(std_row)`, bottom-aligned. Flags `present`/
  `comparable` for empty/short current or `None` std.
- `_aggregate_top_layer(...)` — 4-side verdict: `full`, `not_full`, or
  `unknown_due_to_null_side`.

## 5. Per-layer box count — `_compute_box_count_per_layer`
Bottom→top list of length `N_current` (= max rows across the 4 sides):
- Layer full iff every side's row length equals the std's at that layer
  (`None` std counts as not-full) → entry `cap[i]`, else `-1`.
- `-99` for any layer `i ≥ max_number_of_layer` (taller than the
  template).

## 6. Type classification
- `_classify_type_at_rotation(...)` — runs the 3 tests + per-side record;
  `accepted = t1 ∧ t2 ∧ t3`. Rotation `k` maps `Side(i+1)` to
  `STANDARD_ORDER[(i+k)%4]`.
- `_score(entry)` — lexicographic `(t1.passed, t2.sides_passing,
  t3.sides_passing, t3.sides_perfect)`, for ranking and closest-miss.
- `classify_pallet(...)` — iterate types × 4 rotations; **early-stop** on
  the first accepted `(type, rotation)`. If none, return the
  highest-scoring rejected candidate. Returns `{N, num_accepted,
  accepted, best_unaccepted}`.

## 7. Pretty print
- `print_classification` / `_print_entry` — accepted (most-confident
  first) or the closest miss; dumps mapping, each test, `box_count_per_
  layer`, top-layer verdicts, and cur/std rows for any failed side.

## 8. Unified summary — `_build_summary(pid, firststep_out, classification)`
Flattens step 1+2 into one dict for steps 3/4:
- **grid** → bcpl/capacity/front_width/depth from `grid_info`; `source=
  "grid_bottom"`.
- **non-grid + accepted** → bcpl/matched_type/rotation/mapping from the
  top candidate; `source="nongrid_type_match"`.
- **non-grid + none accepted** → empty bcpl; `source="unresolved"` (step
  3 falls back to ceiling-only).

## 9. Pipeline — `run_pipeline(pid, root_dir, standard_path, firststep_params)`
1. Step 1 (`build_pallet_side_matrices`).
2. Grid → skip step 2; else load standard + `classify_pallet`.
3. Build summary → step 3 (`run_step3`) → step 4 (`run_step4`).
4. **Retry-as-nongrid**: if grid and step 4 hit a ceiling-vs-grid
   conflict, `_retry_as_nongrid` re-runs the non-grid classifier on the
   same matrices; if a candidate matches without violation (preferring
   one whose capacity matches step 3's `G1`), swaps it in.

Returns `{firststep, classification|None, summary, step3, step4}`.

## 10. CLI — `main(pid, root_dir, standard_path, argv)`
```powershell
python Secondstep_classify_nongrid_type.py <pallet_id> <root_dir>
# optional: --standard Standard_matrix_260217_v2.txt
```