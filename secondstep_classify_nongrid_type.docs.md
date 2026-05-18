# Step 2 — Non-grid pallet type classifier

Module: `Secondstep_classify_nongrid_type.py`

Step 2 takes the per-side matrices that step 1 built for a pallet, and
decides which entry in `Standard_matrix_260217_v2.txt` it matches —
plus the rotation that aligns Side1..Side4 to the standard's
Front/Left/Back/Right. The same module also serves as the **end-to-end
pipeline entry point** (`run_pipeline`): it calls step 1, then runs the
classifier when the pallet is non-grid, then step 3 (ceiling-camera
top count) and step 4 (consolidation).

This document walks the file top to bottom and explains what each
section does and why.

---

## Inputs and conventions

- **Matrices are top → bottom.** Both the pallet's matrices (from step
  1) and the standard's matrices in `Standard_matrix_260217_v2.txt` are
  stored with row 0 = top of pallet, row -1 = bottom.
- **Tokens** are `w` (narrower box width cluster), `l` (wider cluster),
  `s` (single-mode width — firststep's `decide_two_type` couldn't split
  cleanly into two clusters).
- **Compared block.** Comparisons drop the top two rows of the current
  pallet (top-loaded pallets often have partial top layers) and bottom-
  align with the standard's matching tail. If the pallet has ≤ 2 rows
  total, all rows are compared.

## Tunable thresholds

| Name | Default | What it controls |
|---|---|---|
| `TOP_LAYERS_EXCLUDED` | 2 | Rows dropped from the top of current before comparing. |
| `MAX_UNMATCHED_WLS_ROW_PER_SIDE_NONTOP2` | 1 | In test 3, per side: non-top-2 rows allowed to disagree positionally. |
| `MIN_WLS_SIDES_PASSING` | 2 | In test 3, type-level: of 4 sides, how many must pass. |

---

## 1. Standard loading and validation

### `load_standard(path)`
Reads the standard txt file (which starts with `STANDARD = { ... }`),
strips the `STANDARD =` prefix, and parses the rest as a Python literal
via `ast.literal_eval`. Returns the standard dict. Resolves the path
relative to the module's own directory if a relative path is given and
doesn't exist in the CWD.

### `_validate_standard(standard, path)`
Sanity-checks every entry of the loaded standard:

- Top level must be a dict.
- Each type must define `max_number_of_layer` (positive int),
  `capacity_boxes_by_layer_from_bottom` (list of that length), and
  Front/Left/Back/Right sides (each either `None` or a list of
  `max_number_of_layer` rows).
- Every row must be a non-empty list whose tokens are in `{w, l, s}`.

Errors mention the path, type key, side, and row/column so failures are
easy to locate.

---

## 2. Compared-block helpers

### `_compared_block_size(m, n)`
Given current's row count `m` and standard's row count `n`, returns how
many tail rows to compare. Drops `TOP_LAYERS_EXCLUDED` from current
unless that would leave nothing, then clamps to `min(trusted, n)`.

### `_compared_block_indices(cur_rows, std_rows)`
Returns `(cur_start, std_start, take)` — the bottom-aligned slice
indices to compare on each side.

### `_block_is_uniform(rows, start, take)`
Returns `(uniform, common_token)`. Uniform iff every token in the
sliced block is the same value. Used by test 3 to decide whether
positional w/l checking is meaningful on a side.

---

## 3. The three independent tests

A `(type, rotation)` candidate is **accepted iff all three tests
pass**. All three test results are saved regardless of accept/reject,
so the printer can show exactly which test failed where.

### Test 1 — `_test1_maxlayer(N_current, type_def)`
**Pallet fits within the type's max layers.**
`N_current <= type.max_number_of_layer`. A shorter pallet of the same
stacking pattern (e.g. 5-layer Type 3 against Type 3 max=6) still
matches. Pallets taller than the type's max can't fit and fail here.

Result:
```python
{"passed": bool, "N_current": int, "max_layers": int}
```

### Test 2 — `_test2_shape(current, type_def, rotation)`
**Side shape match — all 4 sides must pass.** Per side under the
rotation, every row in the compared block must have the same length on
both pallet and standard.

- `_shape_match_side` does the per-side check. `None` std → auto-pass.
  Otherwise counts rows where lengths differ; passes iff zero.
- `_test2_shape` aggregates across the 4 sides. Overall passes iff
  `sides_passing == 4`.

Result:
```python
{"passed": bool, "sides_passing": int,
 "by_side": {sideN: {passed, mode, mismatched_rows, total_rows, std_side}, ...}}
```

### Test 3 — `_test3_wls(current, type_def, rotation)`
**Side wls match — at least `MIN_WLS_SIDES_PASSING` of 4.**

`_wls_match_side` returns one of three modes per side:

1. `none_skipped` — std side is `None`. Auto-pass.
2. `auto_pass_uniform` — the cur compared-block OR the std compared-
   block contains only one token type (all-w, all-l, or all-s). When
   either side carries no width-typing information, there is nothing to
   verify — we skip the wls check honestly rather than force a
   comparison.
3. `checked` — both blocks mixed. Row-by-row positional check, **no
   wildcards**: a row matches iff every position is equal exactly.
   Side passes iff `unmatched_rows <= MAX_UNMATCHED_WLS_ROW_PER_SIDE_NONTOP2`.

Per-side `perfect = (mode == "checked" and unmatched_rows == 0)`. A
side that auto-passed via uniformity is **not** perfect — it passed
without positive evidence.

Aggregate: passes iff `sides_passing >= MIN_WLS_SIDES_PASSING`. Also
reports `sides_perfect` for query-after-the-fact (e.g. "did this
classification have any side with fully-confirmed w/l?").

---

## 4. Top-layer fullness

Downstream step 3 / step 4 need to know whether the top one or two
layers are "full" by shape across the four sides.

### `_classify_top_layer(cur_rows, std_rows, top_index)`
Evaluates one row at position `top_index` (0 = topmost, 1 = 2nd-from-
top). Bottom-aligns the index against the std. Returns `full` =
`len(cur_row) == len(std_row)`. Reports `present=False` (with a
reason) when current is empty / too short or there is no standard
counterpart, and `comparable=False` when the std side is `None`.

### `_aggregate_top_layer(per_side, key)`
Combines the 4 sides into one verdict:

- `full` — every comparable side is `full`.
- `not_full` — any side is missing or has a length mismatch.
- `unknown_due_to_null_side` — every comparable side is `full` but at
  least one side has `None` std (so we can't make a 4-side call).

Also counts `full_sides`, `not_full_sides`, `missing_sides`,
`non_comparable_sides`, and the per-side verdict.

---

## 5. Per-layer box count

### `_compute_box_count_per_layer(per_side, type_def)`
Builds the `box_count_per_layer` list **bottom → top**, of length
`N_current`:

- For each layer `i` (0 = bottom), check every side's row at that
  height. Layer is **full** iff every side's row length equals the
  std's at that layer. None std sides count as non-full.
- Result entry: `cap[i]` (from
  `capacity_boxes_by_layer_from_bottom`) if full, else `-1`.
- `-99` is emitted for any layer `i >= max_number_of_layer` (pallet
  has more layers than the type template supports).
- The pallet's actual layer count `N_current` is the max row count
  across the 4 sides. No padding for "type expects more layers than
  pallet" — absent layers above the pallet's height simply don't
  appear in the result.

---

## 6. Type classification

### `_classify_type_at_rotation(current, type_def, rotation)`
Runs the three tests, builds the per-side record (cur_rows, std_rows,
top0, top1 per side), and computes top-layer aggregates and
`box_count_per_layer`. Returns a dict containing every test result
and all the per-side debug fields, plus `accepted = test1 ∧ test2 ∧
test3`.

Rotation `k` maps `Side(i+1)` to `STANDARD_ORDER[(i + k) % 4]`.

### `_score(entry)`
Used to rank candidates and to pick the closest-miss when nothing
accepts. Lexicographic tuple:
```
(test1.passed, test2.sides_passing, test3.sides_passing, test3.sides_perfect)
```

### `classify_pallet(current, standard)`
Iterate types in standard order; for each type try all 4 rotations.
**Early-stop**: return the first `(type, rotation)` that passes all
three tests. If nothing accepts, return the highest-scoring rejected
candidate so the caller can see which test failed where.

```python
{
  "N": int,                       # current pallet layer count
  "num_accepted": 0 or 1,
  "accepted": [entry] | [],
  "best_unaccepted": entry|None,  # the closest miss (set iff num_accepted == 0)
}
```

---

## 7. Pretty print

### `print_classification(res)`
If anything accepted, prints each accepted entry (most-confident first)
with a `+ ACCEPTED` header. If nothing accepted, prints `- No accepted
types.` and (if available) the closest-miss with a `* CLOSEST_MISS`
header.

### `_print_entry(entry, header)`
Prints, in order:

- Type key, type name, rotation, accepted flag.
- Mapping `Side1..Side4 -> Front/Left/Back/Right`.
- Test 1 result (with N_current and max_layers).
- Test 2 result, then per-side OK/FAIL with mismatched-rows count.
- Test 3 result, then per-side OK/FAIL with mode-specific details:
  `checked` shows `unmatched/total perfect=…`; `auto_pass_uniform`
  shows which side was uniform.
- `box_count_per_layer` (bottom→top) and the confirmed-full total.
- Top-layer fullness verdicts (`topmost` and `2nd-from-top`).
- For every side that failed test 2 or test 3, dumps the cur and std
  rows side-by-side so the divergence is inspectable.

---

## 8. Unified summary

### `_build_summary(pallet_id, firststep_out, classification)`
Flattens the relevant fields from step 1 + step 2 into a single dict
shape that step 3 / step 4 consume. Two branches:

- **`gridbased == 1`**: pulls `box_count_per_layer`,
  `per_layer_capacity`, `front_width`, `depth` from step 1's
  `grid_info`. `source = "grid_bottom"`.
- **`gridbased == 0` with accepted classification**: pulls
  `box_count_per_layer`, `matched_type`, `rotation`, `mapping` from
  the top-scoring accepted candidate. `per_layer_capacity = max
  (positive entries in bcpl)`. `source = "nongrid_type_match"`.
- **`gridbased == 0` with no accepted classification**: empty bcpl,
  `source = "unresolved"`. Step 3 should fall back to ceiling-only.

### `_print_summary(s)`
Human-readable dump of the unified summary, including the matched type
and rotation for non-grid, or `front_width`/`depth` for grid.

---

## 9. End-to-end pipeline

### `run_pipeline(pallet_id, root_dir, standard_path, firststep_params)`
The single entry point that drives the whole pipeline:

1. Calls `build_pallet_side_matrices` (step 1).
2. Prints sides found, gridbased decision, middle-front flags, the
   per-side matrices.
3. If grid → prints capacity and bcpl; **skips step 2**.
4. Else → loads the standard, calls `classify_pallet`, prints the
   classification.
5. Builds the unified summary.
6. Calls step 3 (`run_step3`) and prints its result.
7. Calls step 4 (`run_step4`) and prints its result.
8. **Retry-as-nongrid**: if `gridbased == 1` and step 4 surfaced a
   ceiling-vs-grid conflict, calls `_retry_as_nongrid` to re-run the
   non-grid classifier on the same matrices. If a candidate matches
   without violation, the retry swaps in the non-grid result.

Returns:
```python
{
  "firststep": ...,
  "classification": ... | None,   # None when gridbased=1
  "summary": ...,
  "step3": ...,
  "step4": ...,
}
```

### `_retry_as_nongrid(pallet_id, firststep_out, standard_path, step3)`
When grid mis-fires on an interlocking type (e.g. Type 3 rotation can
look grid-like to the rule set), this rerun forces the non-grid
classifier on the same matrices. If a candidate has a per-layer
capacity matching `G1` from step 3, that one is preferred; otherwise
the top-ranked accepted candidate is used. Builds a new summary with
`gridbased = 0`, re-runs step 4, and returns the new
`(classification, summary, step4)` only if step 4 no longer violates.

---

## 10. CLI

### `main(pallet_id, root_dir, standard_path, argv)`
Parses CLI args (`pallet_id`, `root_dir`, optional `--standard`). When
called without args (e.g. from an IDE), falls back to the defaults
hard-coded in the `__main__` block.

Example invocations:
```powershell
# Step1 + Step2 (the file's main use)
python Secondstep_classify_nongrid_type.py <pallet_id> <root_dir>

# Custom standard txt
python Secondstep_classify_nongrid_type.py <pallet_id> <root_dir> \
    --standard Standard_matrix_260217_v2.txt
```
