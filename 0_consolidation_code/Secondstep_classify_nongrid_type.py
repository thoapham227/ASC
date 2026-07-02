# Secondstep_classify_nongrid_type.py

"""
Step 2 of the pallet pipeline.

Input
-----
The Side1..Side4 matrices produced by
``Firststep_matrix_building_decide_gridbasedornot.py`` for a pallet that
firststep classified as non-grid.

Goal
----
Identify which type in ``Standard_matrix_260217_v2.txt`` the pallet
matches, plus the rotation that aligns Side1..Side4 (clockwise, Side1
not anchored to any standard side) to Front/Left/Back/Right.

Matching semantics
==================

Tokens are ``w`` (narrower), ``l`` (wider), ``s`` (single-mode width:
firststep's ``decide_two_type`` could not split into two clusters).

Matrices are **top -> bottom** (row 0 = top of pallet). The
**compared block** drops the top two rows of the current pallet (often
partial in top-loaded pallets) and bottom-aligns with the standard's
matching block. If current has <= 2 rows, all rows are compared.

A candidate ``(type, rotation)`` is accepted iff three independent
tests all pass:

1. **Pallet max-layer match.** ``N_current == max_number_of_layer``.
   Filters out wrong-height types up front.

2. **Side shape match -- all 4 sides.** Per (cur_side -> std_side)
   under the rotation, every row in the compared block has the same
   length on both sides. If the std side is ``None`` (e.g. Type6's
   Back/Right), that side auto-passes.

3. **Side wls match -- at least 2 of 4 sides.** Per side:

   - std ``None`` -> auto-pass.
   - cur compared-block uniform OR std compared-block uniform
     (all-w, all-l, or all-s) -> ``auto_pass_uniform``. The principle:
     when either side carries no width-typing information in the block,
     there is nothing to verify, so we skip the wls check honestly
     instead of forcing a comparison.
   - Both blocks mixed: row-by-row positional check, no wildcards.
     A row matches iff every position is equal. The side passes iff
     ``unmatched_rows <= MAX_UNMATCHED_PER_SIDE``. We also track
     ``perfect`` = ``unmatched_rows == 0`` so callers can query "did
     w/l fully agree on this side?" -- a side that auto-passed via
     uniformity is *not* perfect (no positive evidence).

   Test 3 passes iff at least ``MIN_WLS_SIDES_PASSING`` of the 4 sides
   pass.

All three test results are saved on every (type, rotation), accepted or
not, so the printer can show exactly which test failed where when
classification fails.

Top-2 layer fullness
====================

For each accepted candidate the classifier also evaluates the top two
rows of the current pallet (``current[0]`` topmost, ``current[1]``
2nd-from-top) against the bottom-aligned reference. A row is **full**
iff its length equals the std row's length. Per layer, the verdict
across the 4 sides is ``full`` / ``not_full`` /
``unknown_due_to_null_side`` (when some std side is ``None``).

Downstream top-layer counting (consuming the corrected ceiling-camera
depth) uses these verdicts.

Per-layer box count
===================

Each accepted candidate reports ``box_count_per_layer``: a list
**bottom -> top** of length ``N_current`` where:

- ``cap[i]`` (from ``capacity_boxes_by_layer_from_bottom``) if every
  side's row at this layer length-matches the std (None sides count as
  non-full);
- ``-1`` if the layer exists in the standard but isn't full;
- ``-99`` if the pallet has layers above the standard's
  ``max_number_of_layer``.

Example: ``[12,12,12,12,12,12,12,-1]`` -- bottom 7 layers full, top
layer partial.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from Firststep_matrix_building_decide_gridbasedornot import (
    Params as FirststepParams,
    build_pallet_side_matrices,
)

Token = str
Row = List[Token]
SideMatrix = List[Row]
StandardType = Dict[str, Any]
Standard = Dict[str, StandardType]

CURRENT_ORDER: Tuple[str, ...] = ("Side1", "Side2", "Side3", "Side4")
STANDARD_ORDER: Tuple[str, ...] = ("Front", "Left", "Back", "Right")
ALLOWED_TOKENS = frozenset({"w", "l", "s"})

DEFAULT_STANDARD_PATH = "../Standard_matrix_260217_v2.txt"
TOP_LAYERS_EXCLUDED = 2

# Tunables for test 3 (wls per-side check). The unmatched-rows budget
# applies only to the non-top-2 portion of the comparison zone -- the
# top 2 rows of the testing pallet are excluded from the comparison
# entirely (they're often partial and don't have to match the
# standard's top rows). Bumping the per-side tolerance lets noisier
# w/l data through; bumping the type-level threshold demands more
# positive wls evidence to accept.
MAX_UNMATCHED_WLS_ROW_PER_SIDE_NONTOP2 = 1   # non-top-2 rows allowed to disagree per side
MIN_WLS_SIDES_PASSING = 2                     # of 4 sides, how many must pass test 3


# ---------- standard loading ----------

def load_standard(path: str = DEFAULT_STANDARD_PATH) -> Standard:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = Path(__file__).resolve().parent / path
    text = p.read_text(encoding="utf-8")
    m = re.match(r"\s*STANDARD\s*=\s*", text)
    if not m:
        raise ValueError(f"{p}: expected file to start with 'STANDARD ='")
    try:
        standard = ast.literal_eval(text[m.end():].rstrip())
    except (SyntaxError, ValueError) as e:
        raise ValueError(f"{p}: failed to parse as Python literal: {e}") from e
    if not isinstance(standard, dict):
        raise ValueError(f"{p}: top-level must be a dict, got {type(standard).__name__}")
    _validate_standard(standard, p)
    return standard


def _validate_standard(standard: Standard, path: Path) -> None:
    for type_key, tdef in standard.items():
        if not isinstance(tdef, dict):
            raise ValueError(f"{path}:{type_key}: type def must be a dict")
        for req in ("max_number_of_layer", "capacity_boxes_by_layer_from_bottom"):
            if req not in tdef:
                raise ValueError(f"{path}:{type_key}: missing '{req}'")
        max_layers = tdef["max_number_of_layer"]
        cap = tdef["capacity_boxes_by_layer_from_bottom"]
        if not isinstance(max_layers, int) or max_layers <= 0:
            raise ValueError(f"{path}:{type_key}: max_number_of_layer must be a positive int")
        if not isinstance(cap, list) or len(cap) != max_layers:
            raise ValueError(f"{path}:{type_key}: capacity must be a list of length {max_layers}")
        for side in STANDARD_ORDER:
            if side not in tdef:
                raise ValueError(f"{path}:{type_key}: missing side '{side}'")
            mat = tdef[side]
            if mat is None:
                continue
            if not isinstance(mat, list) or len(mat) != max_layers:
                raise ValueError(
                    f"{path}:{type_key}:{side}: must be a list of {max_layers} rows or None"
                )
            for r, row in enumerate(mat):
                if not isinstance(row, list) or not row:
                    raise ValueError(f"{path}:{type_key}:{side}: row {r} must be a non-empty list")
                for c, tok in enumerate(row):
                    if tok not in ALLOWED_TOKENS:
                        raise ValueError(
                            f"{path}:{type_key}:{side}: invalid token {tok!r} at row {r}, col {c}"
                        )


# ---------- compared-block helpers ----------

def _compared_block_size(m: int, n: int) -> int:
    """Number of rows to compare (bottom-aligned tail of both matrices).
    Drops top TOP_LAYERS_EXCLUDED of current unless that leaves nothing.
    """
    if m == 0 or n == 0:
        return 0
    trusted = m - TOP_LAYERS_EXCLUDED if m > TOP_LAYERS_EXCLUDED else m
    return min(trusted, n)


def _compared_block_indices(
    cur_rows: SideMatrix, std_rows: SideMatrix
) -> Tuple[int, int, int]:
    """Return ``(cur_start, std_start, take)`` for the bottom-aligned
    compared block of ``cur_rows`` against ``std_rows``."""
    m, n = len(cur_rows), len(std_rows)
    take = _compared_block_size(m, n)
    return m - take, n - take, take


def _block_is_uniform(
    rows: SideMatrix, start: int, take: int
) -> Tuple[bool, Optional[Token]]:
    """True iff every token in rows[start:start+take] is the same value.
    Returns (uniform, common_token_or_None). Empty block -> (True, None)."""
    common: Optional[Token] = None
    for i in range(take):
        for tok in rows[start + i]:
            if common is None:
                common = tok
            elif tok != common:
                return False, None
    return True, common


# ---------- the three independent tests ----------

def _test1_maxlayer(N_current: int, type_def: StandardType) -> Dict[str, Any]:
    """Test 1: pallet fits within the type's max layers.
    ``N_current <= max_number_of_layer``. A shorter pallet of the same
    stacking pattern is still a valid match (e.g. a 5-layer Type 3
    stack against Type 3 max=6). Pallets taller than the type's max
    can't fit and are filtered out here.
    """
    max_layers = int(type_def["max_number_of_layer"])
    return {
        "passed": (N_current <= max_layers),
        "N_current": N_current,
        "max_layers": max_layers,
    }


def _shape_match_side(
    cur_rows: SideMatrix, std_rows: Optional[SideMatrix]
) -> Dict[str, Any]:
    """Length-only check over the bottom-aligned compared block. Std
    ``None`` -> auto-pass (nothing to compare against)."""
    if std_rows is None:
        return {"passed": True, "mode": "none_skipped",
                "mismatched_rows": 0, "total_rows": 0}
    cur_start, std_start, take = _compared_block_indices(cur_rows, std_rows)
    if take == 0:
        return {"passed": False, "mode": "empty_block",
                "mismatched_rows": 0, "total_rows": 0,
                "reason": "no rows to compare"}
    mismatched = sum(
        1 for i in range(take)
        if len(cur_rows[cur_start + i]) != len(std_rows[std_start + i])
    )
    return {"passed": mismatched == 0, "mode": "checked",
            "mismatched_rows": mismatched, "total_rows": take}


def _test2_shape(
    current: Dict[str, SideMatrix],
    type_def: StandardType,
    rotation: int,
) -> Dict[str, Any]:
    """Test 2: side shape match -- all 4 sides must pass."""
    by_side: Dict[str, Dict[str, Any]] = {}
    sides_passing = 0
    for i, cur_name in enumerate(CURRENT_ORDER):
        std_name = STANDARD_ORDER[(i + rotation) % 4]
        info = _shape_match_side(current.get(cur_name, []),
                                 type_def.get(std_name))
        info["std_side"] = std_name
        by_side[cur_name] = info
        if info["passed"]:
            sides_passing += 1
    return {
        "passed": sides_passing == 4,
        "sides_passing": sides_passing,
        "by_side": by_side,
    }


def _wls_match_side(
    cur_rows: SideMatrix, std_rows: Optional[SideMatrix]
) -> Dict[str, Any]:
    """Per-side wls check. Three outcomes:
      - ``none_skipped``     -- std side is None.
      - ``auto_pass_uniform``-- cur OR std block contains only one
                                 token type (no w/l info to verify
                                 against). Counts as passed but
                                 ``perfect=False`` (no positive evidence).
      - ``checked``          -- both blocks mixed; count rows where
                                 every position equals exactly. Side
                                 passes iff unmatched_rows <=
                                 MAX_UNMATCHED_WLS_ROW_PER_SIDE.
                                 ``perfect`` iff unmatched_rows == 0.
    """
    if std_rows is None:
        return {"passed": True, "mode": "none_skipped", "perfect": False,
                "unmatched_rows": 0, "total_rows": 0}
    cur_start, std_start, take = _compared_block_indices(cur_rows, std_rows)
    if take == 0:
        return {"passed": False, "mode": "empty_block", "perfect": False,
                "unmatched_rows": 0, "total_rows": 0,
                "reason": "no rows to compare"}
    cur_uniform, cur_tok = _block_is_uniform(cur_rows, cur_start, take)
    std_uniform, std_tok = _block_is_uniform(std_rows, std_start, take)
    if cur_uniform or std_uniform:
        return {"passed": True, "mode": "auto_pass_uniform",
                "perfect": False, "unmatched_rows": 0, "total_rows": take,
                "cur_uniform": cur_uniform, "cur_token": cur_tok,
                "std_uniform": std_uniform, "std_token": std_tok}
    unmatched_layers_from_bottom: List[int] = []
    for i in range(take):
        cur_row = cur_rows[cur_start + i]
        std_row = std_rows[std_start + i]
        # Lengths are guaranteed equal here because test 2 must have
        # already passed for this side; defensive check kept anyway.
        if len(cur_row) != len(std_row) or any(
            a != b for a, b in zip(cur_row, std_row)
        ):
            # Block is top->bottom (i=0 topmost). Convert to 1-based
            # layer-from-bottom index so the caller can report
            # "layers 1, 2, 3 didn't match" in pallet-bottom terms.
            unmatched_layers_from_bottom.append(take - i)
    unmatched = len(unmatched_layers_from_bottom)
    return {
        "passed": unmatched <= MAX_UNMATCHED_WLS_ROW_PER_SIDE_NONTOP2,
        "mode": "checked",
        "perfect": unmatched == 0,
        "unmatched_rows": unmatched,
        "unmatched_layers_from_bottom": sorted(unmatched_layers_from_bottom),
        "total_rows": take,
    }


def _test3_wls(
    current: Dict[str, SideMatrix],
    type_def: StandardType,
    rotation: int,
) -> Dict[str, Any]:
    """Test 3: side wls match -- at least MIN_WLS_SIDES_PASSING of 4."""
    by_side: Dict[str, Dict[str, Any]] = {}
    sides_passing = 0
    sides_perfect = 0
    for i, cur_name in enumerate(CURRENT_ORDER):
        std_name = STANDARD_ORDER[(i + rotation) % 4]
        info = _wls_match_side(current.get(cur_name, []),
                               type_def.get(std_name))
        info["std_side"] = std_name
        by_side[cur_name] = info
        if info["passed"]:
            sides_passing += 1
        if info.get("perfect"):
            sides_perfect += 1
    return {
        "passed": sides_passing >= MIN_WLS_SIDES_PASSING,
        "sides_passing": sides_passing,
        "sides_perfect": sides_perfect,
        "by_side": by_side,
    }


# ---------- top-layer fullness (used downstream by step 3/4) ----------

def _classify_top_layer(
    cur_rows: SideMatrix,
    std_rows: Optional[SideMatrix],
    top_index: int,
) -> Dict[str, Any]:
    """Evaluate one top-layer row per side (bottom-aligned).
    ``top_index`` 0 = topmost current row, 1 = 2nd-from-top. A row is
    **full** iff its length equals the bottom-aligned std row length."""
    if std_rows is None:
        return {"comparable": False, "present": False, "full": False,
                "reason": "standard_side_null"}
    m, n = len(cur_rows), len(std_rows)
    if m == 0:
        return {"comparable": True, "present": False, "full": False,
                "reason": "current_empty"}
    if top_index >= m:
        return {"comparable": True, "present": False, "full": False,
                "reason": "current_too_short"}
    cur_idx = top_index
    std_idx = (n - m) + top_index
    if std_idx < 0 or std_idx >= n:
        return {"comparable": True, "present": False, "full": False,
                "reason": "no_standard_counterpart"}
    cur_row = cur_rows[cur_idx]
    std_row = std_rows[std_idx]
    return {
        "comparable": True, "present": True,
        "full": len(cur_row) == len(std_row),
        "current_row": cur_row,
        "standard_row": std_row,
        "reason": None,
    }


def _aggregate_top_layer(per_side: Dict[str, Any], key: str) -> Dict[str, Any]:
    """Across the 4 sides, decide whether this top layer is 'full'."""
    full_sides = not_full_sides = null_sides = missing_sides = 0
    by_side: Dict[str, str] = {}
    for s in CURRENT_ORDER:
        info = per_side[s][key]
        if not info["comparable"]:
            by_side[s] = "non_comparable"
            null_sides += 1
        elif not info["present"]:
            by_side[s] = "missing"
            missing_sides += 1
        elif info["full"]:
            by_side[s] = "full"
            full_sides += 1
        else:
            by_side[s] = "not_full"
            not_full_sides += 1
    if not_full_sides > 0 or missing_sides > 0:
        verdict = "not_full"
    elif null_sides > 0:
        verdict = "unknown_due_to_null_side"
    else:
        verdict = "full"
    return {
        "verdict": verdict,
        "full_sides": full_sides,
        "not_full_sides": not_full_sides,
        "missing_sides": missing_sides,
        "non_comparable_sides": null_sides,
        "by_side": by_side,
    }


def _compute_box_count_per_layer(
    per_side: Dict[str, Any],
    type_def: StandardType,
) -> List[int]:
    """Bottom -> top list of length N_current. Layer ``i`` (from the
    bottom) is full iff every side's row at that height has the same
    length as the standard's. None std sides count as non-full.
    Sentinels: ``-1`` not full, ``-99`` beyond the type's max."""
    n = int(type_def["max_number_of_layer"])
    cap = type_def["capacity_boxes_by_layer_from_bottom"]
    N_current = max((len(per_side[s]["cur_rows"]) for s in CURRENT_ORDER), default=0)
    result: List[int] = []
    for i in range(N_current):
        if i >= n:
            result.append(-99)
            continue
        std_idx = n - 1 - i
        full = True
        for s in CURRENT_ORDER:
            d = per_side[s]
            std_rows = d["std_rows"]
            if std_rows is None:
                full = False
                break
            cur_rows = d["cur_rows"]
            cur_idx = len(cur_rows) - 1 - i
            if cur_idx < 0 or len(cur_rows[cur_idx]) != len(std_rows[std_idx]):
                full = False
                break
        result.append(cap[i] if full else -1)
    return result


# ---------- type classification ----------

def _classify_type_at_rotation(
    current: Dict[str, SideMatrix],
    type_def: StandardType,
    rotation: int,
) -> Dict[str, Any]:
    """Run the three tests for one ``(type, rotation)`` pair. All three
    results are saved regardless of whether the type is accepted, so a
    failing candidate can be inspected later.

    rotation k maps Side(i+1) -> STANDARD_ORDER[(i + k) % 4].
    """
    N_current = max((len(current.get(s, [])) for s in CURRENT_ORDER), default=0)
    test1 = _test1_maxlayer(N_current, type_def)
    test2 = _test2_shape(current, type_def, rotation)
    test3 = _test3_wls(current, type_def, rotation)
    mapping = {
        CURRENT_ORDER[i]: STANDARD_ORDER[(i + rotation) % 4]
        for i in range(4)
    }
    # Build the per-side record once for top-layer + bcpl helpers.
    per_side: Dict[str, Any] = {}
    for i, cur_name in enumerate(CURRENT_ORDER):
        std_name = STANDARD_ORDER[(i + rotation) % 4]
        cur_rows = current.get(cur_name, [])
        std_rows = type_def.get(std_name)
        per_side[cur_name] = {
            "std_side": std_name,
            "cur_rows": cur_rows,
            "std_rows": std_rows,
            "top0": _classify_top_layer(cur_rows, std_rows, 0),
            "top1": _classify_top_layer(cur_rows, std_rows, 1),
        }
    accepted = bool(test1["passed"] and test2["passed"] and test3["passed"])
    return {
        "rotation": rotation,
        "mapping": mapping,
        "test1_maxlayer": test1,
        "test2_shape": test2,
        "test3_wls": test3,
        "accepted": accepted,
        "per_side": per_side,
        "top0_layer": _aggregate_top_layer(per_side, "top0"),
        "top1_layer": _aggregate_top_layer(per_side, "top1"),
        "box_count_per_layer": _compute_box_count_per_layer(per_side, type_def),
    }


def _score(e: Dict[str, Any]) -> Tuple[int, int, int, int]:
    """Lexicographic rank: tests passed first, then wls quality. Used
    both to rank accepted candidates and to pick the closest-miss when
    nothing accepts."""
    return (
        int(e["test1_maxlayer"]["passed"]),
        e["test2_shape"]["sides_passing"],
        e["test3_wls"]["sides_passing"],
        e["test3_wls"]["sides_perfect"],
    )


def classify_pallet(
    current: Dict[str, SideMatrix],
    standard: Standard,
) -> Dict[str, Any]:
    """Iterate types in order; for each try all 4 rotations. Stop at
    the first ``(type, rotation)`` that passes all 3 tests. If nothing
    accepts, return the highest-scoring rejected candidate so the
    caller can inspect which test failed where.
    """
    N = max((len(current.get(s, [])) for s in CURRENT_ORDER), default=0)
    accepted: List[Dict[str, Any]] = []
    best_unaccepted: Optional[Dict[str, Any]] = None

    for type_key, tdef in standard.items():
        for rot in range(4):
            r = _classify_type_at_rotation(current, tdef, rot)
            entry = {"type": type_key,
                     "type_name": tdef.get("type_name", type_key),
                     "N": N, **r}
            if entry["accepted"]:
                accepted.append(entry)
                # Early-stop: first passing (type, rotation) wins.
                return {
                    "N": N,
                    "num_accepted": 1,
                    "accepted": accepted,
                    "best_unaccepted": best_unaccepted,
                }
            if best_unaccepted is None or _score(entry) > _score(best_unaccepted):
                best_unaccepted = entry

    return {
        "N": N,
        "num_accepted": 0,
        "accepted": accepted,
        "best_unaccepted": best_unaccepted,
    }


# ---------- pretty print ----------

def print_classification(res: Dict[str, Any]) -> None:
    print(f"N={res['N']}, num_accepted={res['num_accepted']}")
    if res["accepted"]:
        for e in res["accepted"]:
            _print_entry(e, "+ ACCEPTED")
    else:
        print("- No accepted types.")
        if res["best_unaccepted"]:
            print("- Closest miss:")
            _print_entry(res["best_unaccepted"], "* CLOSEST_MISS")


def _print_entry(e: Dict[str, Any], header: str) -> None:
    t1 = e["test1_maxlayer"]
    t2 = e["test2_shape"]
    t3 = e["test3_wls"]
    print(f"{header} {e['type']} ({e['type_name']}) rot={e['rotation']} "
          f"accepted={e['accepted']}")
    print(f"  mapping={e['mapping']}")
    print(f"  test1_maxlayer: passed={t1['passed']} "
          f"(N_current={t1['N_current']} vs max={t1['max_layers']})")
    print(f"  test2_shape:    passed={t2['passed']} "
          f"sides_passing={t2['sides_passing']}/4")
    for side in CURRENT_ORDER:
        d = t2["by_side"][side]
        flag = "OK" if d["passed"] else "FAIL"
        extra = ""
        if d["mode"] == "checked":
            extra = f" mismatched={d['mismatched_rows']}/{d['total_rows']}"
        print(f"    {side:>5} -> {d['std_side']:<5}: {flag:4} ({d['mode']}){extra}")
    print(f"  test3_wls:      passed={t3['passed']} "
          f"sides_passing={t3['sides_passing']}/4 "
          f"sides_perfect={t3['sides_perfect']}/4")
    for side in CURRENT_ORDER:
        d = t3["by_side"][side]
        flag = "OK" if d["passed"] else "FAIL"
        extra = ""
        if d["mode"] == "checked":
            extra = (f" unmatched={d['unmatched_rows']}/{d['total_rows']} "
                     f"perfect={d['perfect']}")
        elif d["mode"] == "auto_pass_uniform":
            cu = d.get("cur_uniform"); su = d.get("std_uniform")
            extra = f" cur_uniform={cu} std_uniform={su}"
        print(f"    {side:>5} -> {d['std_side']:<5}: {flag:4} ({d['mode']}){extra}")
    bcpl = e["box_count_per_layer"]
    confirmed = sum(v for v in bcpl if v > 0)
    print(f"  box_count_per_layer (bottom->top): {bcpl}  "
          f"confirmed_full_total={confirmed} boxes "
          f"(-1=not_full, -99=beyond_max)")
    print(f"  top-layer fullness: topmost={e['top0_layer']['verdict']} "
          f"({e['top0_layer']['full_sides']}/4 sides full), "
          f"2nd-from-top={e['top1_layer']['verdict']} "
          f"({e['top1_layer']['full_sides']}/4 sides full)")
    # When test 2 or 3 failed on a side, dump the cur/std rows so the
    # divergence is visible.
    failing_sides = {
        side for side in CURRENT_ORDER
        if not t2["by_side"][side]["passed"] or not t3["by_side"][side]["passed"]
    }
    for side in failing_sides:
        d = e["per_side"][side]
        print(f"    -- {side} current rows (top->bottom):")
        for row in d["cur_rows"]:
            print(f"         {row}")
        print(f"    -- {d['std_side']} standard rows (top->bottom):")
        for row in (d["std_rows"] or []):
            print(f"         {row}")


# ---------- unified summary ----------

def _build_summary(
    pallet_id: str,
    firststep_out: Dict[str, Any],
    classification: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Flatten the relevant outputs of step1 + step2 into one dict for
    the downstream ceiling-camera consolidator.

    Fields:
      pallet_id, gridbased, box_count_per_layer, per_layer_capacity,
      n_layers, source ("grid_bottom" | "nongrid_type_match" |
      "unresolved"), matched_type, rotation, mapping, front_width, depth.
    """
    grid_info = firststep_out.get("grid_info", {}) or {}
    gridbased = int(grid_info.get("gridbased", 0))

    summary: Dict[str, Any] = {
        "pallet_id": pallet_id,
        "gridbased": gridbased,
        "box_count_per_layer": [],
        "per_layer_capacity": 0,
        "n_layers": 0,
        "source": "unresolved",
        "matched_type": None,
        "rotation": None,
        "mapping": None,
        "front_width": None,
        "depth": None,
    }

    if gridbased == 1:
        bcpl = list(grid_info.get("box_count_per_layer") or [])
        summary.update({
            "box_count_per_layer": bcpl,
            "per_layer_capacity": int(grid_info.get("per_layer_capacity", 0)),
            "n_layers": len(bcpl),
            "source": "grid_bottom",
            "front_width": grid_info.get("front_width"),
            "depth": grid_info.get("depth"),
        })
        return summary

    if not classification:
        return summary
    accepted = classification.get("accepted") or []
    if not accepted:
        return summary
    best = accepted[0]  # already sorted by _score desc in classify_pallet
    bcpl = list(best.get("box_count_per_layer") or [])
    cap_list = []
    # per_layer_capacity for nongrid: take the typical (max) capacity in
    # the matched type's bottom layers -- useful for the downstream
    # consolidator's sanity checks. Pull from the standard via firststep
    # is not available here; instead derive from positive entries in bcpl
    # (every positive value is a known-good capacity from the matched
    # type's capacity_boxes_by_layer_from_bottom).
    positive = [v for v in bcpl if v > 0]
    summary.update({
        "box_count_per_layer": bcpl,
        "per_layer_capacity": max(positive) if positive else 0,
        "n_layers": len(bcpl),
        "source": "nongrid_type_match",
        "matched_type": best.get("type"),
        "rotation": best.get("rotation"),
        "mapping": best.get("mapping"),
    })
    return summary


def _print_summary(s: Dict[str, Any]) -> None:
    bcpl = s["box_count_per_layer"]
    confirmed = sum(v for v in bcpl if v > 0)
    print("\n=== pipeline summary ===")
    print(f"pallet_id={s['pallet_id']}  gridbased={s['gridbased']}  "
          f"source={s['source']}")
    print(f"box_count_per_layer (bottom->top): {bcpl}")
    print(f"per_layer_capacity={s['per_layer_capacity']}  "
          f"n_layers={s['n_layers']}  "
          f"confirmed_full_total={confirmed} boxes")
    if s["matched_type"] is not None:
        print(f"matched_type={s['matched_type']}  rotation={s['rotation']}  "
              f"mapping={s['mapping']}")
    if s["front_width"] is not None:
        print(f"front_width={s['front_width']}  depth={s['depth']}")


# ---------- end-to-end pipeline (step1 -> step2) ----------

def run_pipeline(
    pallet_id: str,
    root_dir: str,
    standard_path: str = DEFAULT_STANDARD_PATH,
    firststep_params: Optional[FirststepParams] = None,
) -> Dict[str, Any]:
    """Full pipeline: run firststep to build Side1..Side4 matrices, then
    (only if the pallet is non-grid) run step 2 to classify the type.

    Returns a dict combining firststep's output and the classification
    result. Side-effect: prints a human-readable summary of both stages.
    """
    firststep_out = build_pallet_side_matrices(
        pallet_id=pallet_id,
        root_dir=root_dir,
        params=firststep_params or FirststepParams(),
    )

    sides_found = firststep_out.get("sides_found", [])
    grid_info = firststep_out.get("grid_info", {})
    gridbased = int(grid_info.get("gridbased", 0))

    print(f"pallet_id={pallet_id}")
    print(f"sides_found={sides_found}")
    print(f"gridbased={gridbased}  reason={grid_info.get('reason')}")
    print(f"middle_front_back_pallet={firststep_out.get('middle_front_back_pallet')}  "
          f"sides_middle_front_back={firststep_out.get('sides_middle_front_back')}")
    print("Matrices by side (top->bottom rows):")
    for side, mat in (firststep_out.get("matrices_by_side") or {}).items():
        print(f"  {side}: {mat}")

    # UKN gate. Firststep is the single source of truth for "insufficient
    # information" -- it sets gridbased == -1 when any of Side1..Side4 is
    # missing or empty (see build_pallet_side_matrices' UKN block). Steps
    # 2/3/4 can't run without all four stack-view sides, so we bail here
    # with the -111 UKN sentinel (distinct from -999 which signals a
    # Lexington/consolidation conflict).
    if gridbased == -1:
        reason = grid_info.get("reason") or "ukn: insufficient stack-view data"
        print(f"\n[gate] {reason} -- skipping steps 2/3/4.")
        summary = {
            "pallet_id": str(pallet_id),
            "gridbased": -1,
            "box_count_per_layer": [],
            "per_layer_capacity": 0,
            "n_layers": 0,
            "source": "ukn",
            "matched_type": None,
            "rotation": None,
            "mapping": None,
            "front_width": None,
            "depth": None,
        }
        step3 = {
            "pallet_id": str(pallet_id),
            "violate": True,
            "reason": reason,
            "total_box_count": -111,
        }
        step4 = {
            "pallet_id": str(pallet_id),
            "total_box_count": -111,
            "violate": True,
            "reason": reason,
            "source": "ukn",
        }
        return {
            "firststep": firststep_out,
            "classification": None,
            "summary": summary,
            "step3": step3,
            "step4": step4,
        }

    classification: Optional[Dict[str, Any]] = None
    if gridbased == 1:
        print("\n[step2 skipped] pallet is grid-based; type classifier only "
              "runs on non-grid pallets.")
        bcpl = grid_info.get("box_count_per_layer")
        if bcpl is not None:
            cap = grid_info.get("per_layer_capacity", 0)
            fw = grid_info.get("front_width", 0)
            dp = grid_info.get("depth", 0)
            confirmed = sum(v for v in bcpl if v > 0)
            print(
                f"per_layer_capacity={cap}  "
                f"(front_width={fw} x depth={dp}; bottom-row lens by side: "
                f"{grid_info.get('bottom_lens_by_side')})"
            )
            print(
                f"box_count_per_layer (bottom->top): {bcpl}  "
                f"confirmed_full_total={confirmed} boxes "
                f"(-1=differs_from_bottom)"
            )
    else:
        print("\n[step2] classifying non-grid pallet against standard library:")
        standard = load_standard(standard_path)
        current = {
            s: firststep_out["matrices_by_side"].get(s, [])
            for s in CURRENT_ORDER
        }
        classification = classify_pallet(current, standard)
        print_classification(classification)

    summary = _build_summary(str(pallet_id), firststep_out, classification)
    _print_summary(summary)

    # Step 3: ceiling-camera top-layer count (Lexington rules + offset
    # + clustering). Import here to avoid a circular import surprise.
    from Thirdstep_ceiling_top_layer_count import run_step3, print_step3
    step3 = run_step3(summary, pallet_id=str(pallet_id), root_dir=root_dir)
    print_step3(step3)

    # Step 4: consolidate the side-view per-layer count with the
    # ceiling-camera cluster counts into a single total per pallet.
    from Fourthstep_consolidate_box_count import run_step4, print_step4
    step4 = run_step4(summary, step3)
    print_step4(step4)

    # Retry-as-non-grid: if firststep said gridbased=1 but downstream
    # (step 3 Lexington rule OR step 4 conflict) rejected the grid
    # decision, the grid rules may have mis-fired on an interlocking
    # type. Re-run the non-grid classifier on the same matrices, then
    # re-run step 3 + step 4 with the new bcpl. Keep the swap only if
    # the violation is resolved. Why: the ceiling-camera depth is more
    # reliable than the side-view's grid-shape inference.
    if gridbased == 1 and (step3.get("violate") or step4.get("violate")):
        retry = _retry_as_nongrid(
            pallet_id=str(pallet_id),
            firststep_out=firststep_out,
            standard_path=standard_path,
            root_dir=root_dir,
            original_step3=step3,
        )
        if retry is not None:
            classification, summary, step3, step4 = retry
            print("\n[retry-as-nongrid] resolved the violation; using non-grid match.")
            _print_summary(summary)
            print_step3(step3)
            print_step4(step4)

    return {
        "firststep": firststep_out,
        "classification": classification,
        "summary": summary,
        "step3": step3,
        "step4": step4,
    }


def _retry_as_nongrid(
    pallet_id: str,
    firststep_out: Dict[str, Any],
    standard_path: str,
    root_dir: str,
    original_step3: Dict[str, Any],
) -> Optional[Tuple[Dict[str, Any], Dict[str, Any],
                    Dict[str, Any], Dict[str, Any]]]:
    """Force the non-grid classifier on the same side matrices, then
    re-run step 3 with the new bcpl (k_expected depends on bcpl's
    trailing -1s, so the depth-cluster expectation can change) and
    re-run step 4 with the fresh step 3 result. Returns
    ``(classification, summary, step3, step4)`` only when the
    violation is fully resolved; ``None`` otherwise.
    """
    standard = load_standard(standard_path)
    current = {
        s: firststep_out["matrices_by_side"].get(s, [])
        for s in CURRENT_ORDER
    }
    classification = classify_pallet(current, standard)
    accepted = classification.get("accepted") or []
    if not accepted:
        return None

    # Pick the candidate whose top-layer capacity matches the original
    # step 3's top cluster count if any does, else the top-ranked
    # candidate. bcpl is bottom -> top, so bcpl[-1] is the top layer.
    G1 = int((original_step3.get("counts_by_group") or {}).get(1, 0) or 0)
    best = None
    for cand in accepted:
        bcpl = cand["box_count_per_layer"]
        top_cap = bcpl[-1] if bcpl and bcpl[-1] > 0 else 0
        if G1 and top_cap == G1:
            best = cand
            break
    if best is None:
        best = accepted[0]

    classification_for_summary = {**classification, "accepted": [best]}
    firststep_clone = {
        **firststep_out,
        "grid_info": {**(firststep_out.get("grid_info") or {}), "gridbased": 0},
    }
    summary = _build_summary(pallet_id, firststep_clone, classification_for_summary)
    summary["source"] = "nongrid_type_match_after_retry"

    # Re-run step 3 with the new bcpl. The Lexington rule check + the
    # k_expected from trailing -1s both depend on bcpl, so the original
    # step 3 result (which may have violated on the grid bcpl) is no
    # longer the right input to step 4.
    from Thirdstep_ceiling_top_layer_count import run_step3
    from Fourthstep_consolidate_box_count import run_step4
    step3 = run_step3(summary, pallet_id=pallet_id, root_dir=root_dir)
    step4 = run_step4(summary, step3)
    if step3.get("violate") or step4.get("violate"):
        return None
    return classification_for_summary, summary, step3, step4


# ---------- CLI ----------

def main(
    pallet_id: Optional[str] = None,
    root_dir: Optional[str] = None,
    standard_path: str = DEFAULT_STANDARD_PATH,
    argv: Optional[List[str]] = None,
) -> Dict[str, Any]:
    if argv is None:
        argv = sys.argv[1:]
    if argv or pallet_id is None or root_dir is None:
        ap = argparse.ArgumentParser(
            description="Step1 (build per-side matrices) + Step2 (classify "
                        "non-grid pallets) in one command."
        )
        ap.add_argument("pallet_id")
        ap.add_argument("root_dir")
        ap.add_argument("--standard", default=DEFAULT_STANDARD_PATH,
                        help="Path to standard matrix txt file.")
        args = ap.parse_args(argv)
        pallet_id = args.pallet_id
        root_dir = args.root_dir
        standard_path = args.standard
    return run_pipeline(pallet_id=pallet_id, root_dir=root_dir,
                        standard_path=standard_path)


if __name__ == "__main__":
    # Quick IDE-run default: read from .env's PALLET_DATA_ROOT. Override
    # by passing CLI args (pallet_id, root_dir).
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    import os as _os
    main(
        # pallet_id="1768240129",  # middle-front-back (grid-based -> step2 skipped)
        pallet_id="1768351915",    # non-grid #type 1?
        # pallet_id="1768355562",  # grid (step2 skipped)
        root_dir=_os.environ.get("PALLET_DATA_ROOT", "").strip(),
    )
