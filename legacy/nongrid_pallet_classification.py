# Python/Lexington_box_consolidation/nongrid_pallet_classification.py

import json
from typing import Dict, List, Any, Optional, Tuple
from typing import Iterable

Token = str
Row = List[Token]
SideMatrix = List[Row]

STANDARD_ORDER = ["Front", "Left", "Back", "Right"]   # clockwise
CURRENT_ORDER = ["Side1", "Side2", "Side3", "Side4"]  # clockwise
ALLOWED_TOKENS = {"w", "l", "s"}


def load_standard_json(path: str = "deprecated_nongrid_pallet_standard_matrix.json") -> Dict[str, Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        standard = json.load(f)
    validate_standard(standard)
    return standard


def validate_standard(standard: Dict[str, Dict[str, Any]]) -> None:
    required_sides = set(STANDARD_ORDER)
    for tkey, tdef in standard.items():
        if "max_number_of_layer" not in tdef:
            raise ValueError(f"{tkey}: missing 'max_number_of_layer'")
        if "capacity_boxes_by_layer_from_bottom" not in tdef:
            raise ValueError(f"{tkey}: missing 'capacity_boxes_by_layer_from_bottom'")

        max_layers = tdef["max_number_of_layer"]
        cap = tdef["capacity_boxes_by_layer_from_bottom"]

        if not isinstance(max_layers, int) or max_layers <= 0:
            raise ValueError(f"{tkey}: max_number_of_layer must be a positive int")
        if not isinstance(cap, list) or len(cap) != max_layers:
            raise ValueError(f"{tkey}: capacity_boxes_by_layer_from_bottom must be a list of length {max_layers}")
        if any((not isinstance(x, int) or x <= 0) for x in cap):
            raise ValueError(f"{tkey}: capacity list must contain positive integers")

        missing = required_sides - set(tdef.keys())
        if missing:
            raise ValueError(f"{tkey}: missing side keys {sorted(missing)}")

        for side in STANDARD_ORDER:
            mat = tdef[side]
            if mat is None:
                continue
            if not isinstance(mat, list) or len(mat) != max_layers:
                raise ValueError(f"{tkey}: {side} must have {max_layers} rows (or be null)")
            for r, row in enumerate(mat):
                if not isinstance(row, list):
                    raise ValueError(f"{tkey}: {side} row {r} must be a list")
                for tok in row:
                    if tok not in ALLOWED_TOKENS:
                        raise ValueError(f"{tkey}: invalid token {tok!r} in {side} row {r}")


def _row_all_same_w_or_l(row: Row) -> bool:
    if not row:
        return False
    s = set(row)
    return len(s) == 1 and (("w" in s) or ("l" in s))


def _to_soft_s(row: Row) -> Row:
    # Convert a uniform w-only or l-only row to s tokens for matching only.
    if _row_all_same_w_or_l(row):
        return ["s"] * len(row)
    return row


def _rows_equal_with_soft_s(cur_row: Row, std_row_original: Row) -> bool:
    std_row = _to_soft_s(std_row_original)
    if len(cur_row) != len(std_row):
        return False
    for a, b in zip(cur_row, std_row):
        if a == b:
            continue
        # s matches w or l
        if (a == "s" and b in ("w", "l")) or (b == "s" and a in ("w", "l")):
            continue
        return False
    return True


def _compare_bottom_layers_exact(
    cur_rows: SideMatrix,
    std_rows: SideMatrix,
    compared_layers: int
) -> bool:
    """
    Exact match on the bottom `compared_layers` layers, bottom-aligned.
    Requires cur_rows length <= std_rows length (enforced by caller).
    """
    m, n = len(cur_rows), len(std_rows)
    if m > n:
        return False

    # Decide which current rows participate:
    # - if current taller than compared_layers, compare only its bottom compared_layers
    # - if current shorter, compare all its rows (bottom aligned into the standard)
    take = min(m, compared_layers)

    cur_start = m - take
    std_start = n - take

    for i in range(take):
        cr = cur_rows[cur_start + i]
        sr = std_rows[std_start + i]
        if not _rows_equal_with_soft_s(cr, sr):
            return False
    return True


def _top_layer_info(
    cur_rows: SideMatrix,
    std_rows: SideMatrix,
    which_from_top: int
) -> Dict[str, Any]:
    """
    which_from_top: 0 => top layer, 1 => top-1 layer.
    "full" means exact match (with soft-s rule) against bottom-aligned standard layer.
    If current doesn't have that layer, mark missing.
    """
    m, n = len(cur_rows), len(std_rows)
    cur_idx = m - 1 - which_from_top
    std_idx = n - 1 - which_from_top
    if cur_idx < 0:
        return {"present": False, "full": False, "reason": "missing_current_layer"}
    if std_idx < 0:
        return {"present": True, "full": False, "reason": "standard_missing_layer"}
    full = _rows_equal_with_soft_s(cur_rows[cur_idx], std_rows[std_idx])
    return {"present": True, "full": full, "reason": None if full else "diff_vs_standard"}


def _row_less_or_equal(cur_row: Row, std_row: Row) -> bool:
    """
    For N<=2 rule: current must not have MORE tokens than standard in the row.
    """
    return len(cur_row) <= len(std_row)


def _side_less_or_equal_all_layers_bottom_aligned(cur_rows: SideMatrix, std_rows: SideMatrix) -> bool:
    """
    Bottom align and require for each aligned layer: len(cur_row) <= len(std_row).
    If current has more layers than standard -> fail.
    """
    m, n = len(cur_rows), len(std_rows)
    if m > n:
        return False
    offset = n - m
    for ci in range(m):
        si = ci + offset
        if not _row_less_or_equal(cur_rows[ci], std_rows[si]):
            return False
    return True


def _rotation_from_anchor(i_current_side: int, j_standard_side: int) -> int:
    # We need STANDARD_ORDER[(i + rotation) % 4] == STANDARD_ORDER[j]
    # => (i + rotation) % 4 == j => rotation == (j - i) mod 4
    return (j_standard_side - i_current_side) % 4


def classify_pallet_rule_based(
    current: Dict[str, SideMatrix],
    STANDARD: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Implements:
    - Height prune: if any current side has more layers than type max => reject type
    - Bottom-aligned matching.
    - N = max current side height (Side1..Side4).
    - If N >= 3: compare bottom (N-2) layers; accept type only if >= 3 sides match.
    - If N <= 2: compare all layers; accept type if >= 1 side matches AND all other sides satisfy <= constraint.
    - Anchor mapping via Side1 then Side2: if neither can match any standard side for the type => reject.
    Returns all matching types with per-side results and mapping.
    """
    cur_sides = {s: current.get(s, []) for s in CURRENT_ORDER}
    N = max((len(cur_sides[s]) for s in CURRENT_ORDER), default=0)

    results: List[Dict[str, Any]] = []

    for type_key, type_def in STANDARD.items():
        max_layers = type_def["max_number_of_layer"]

        # Step 1: prune by height
        if any(len(cur_sides[s]) > max_layers for s in CURRENT_ORDER):
            continue

        compared_layers = (N - 2) if N >= 3 else N

        # Try to find an anchor using Side1 then Side2 (as requested)
        anchor_found: Optional[Tuple[int, int, int]] = None  # (i_current, j_standard, rotation)

        for i_current in (0, 1):  # Side1 then Side2
            cur_side_name = CURRENT_ORDER[i_current]
            cur_rows = cur_sides[cur_side_name]

            for j_std, std_side_name in enumerate(STANDARD_ORDER):
                std_rows = type_def.get(std_side_name)
                if std_rows is None:
                    continue

                if _compare_bottom_layers_exact(cur_rows, std_rows, compared_layers=compared_layers):
                    rotation = _rotation_from_anchor(i_current, j_std)
                    anchor_found = (i_current, j_std, rotation)
                    break

            if anchor_found is not None:
                break

        if anchor_found is None:
            continue

        _, _, rotation = anchor_found

        # With rotation, mapping is fixed
        mapping = {CURRENT_ORDER[i]: STANDARD_ORDER[(i + rotation) % 4] for i in range(4)}

        per_side: Dict[str, Any] = {}
        match_count = 0
        any_match = False
        reject_due_to_leq = False

        for i, cur_side_name in enumerate(CURRENT_ORDER):
            std_side_name = mapping[cur_side_name]
            std_rows = type_def.get(std_side_name)

            if std_rows is None:
                # If standard side is null, count it as "not comparable".
                per_side[cur_side_name] = {
                    "std_side": std_side_name,
                    "comparable": False,
                    "match_bottom": False,
                    "top0": {"present": False, "full": False, "reason": "standard_side_null"},
                    "top1": {"present": False, "full": False, "reason": "standard_side_null"},
                }
                continue

            cur_rows = cur_sides[cur_side_name]

            match_bottom = _compare_bottom_layers_exact(cur_rows, std_rows, compared_layers=compared_layers)
            any_match = any_match or match_bottom
            if match_bottom:
                match_count += 1

            top0 = _top_layer_info(cur_rows, std_rows, which_from_top=0)
            top1 = _top_layer_info(cur_rows, std_rows, which_from_top=1)

            per_side[cur_side_name] = {
                "std_side": std_side_name,
                "comparable": True,
                "match_bottom": match_bottom,
                "top0": top0,
                "top1": top1,
            }

            if N <= 2:
                # For other sides, current must be <= standard per layer
                if not _side_less_or_equal_all_layers_bottom_aligned(cur_rows, std_rows):
                    reject_due_to_leq = True

        # Acceptance rules
        if N >= 3:
            # Require at least 3 sides match on bottom (N-2) layers
            if match_count < 3:
                continue
        else:
            # N <= 2: require at least one side match AND all sides pass <= rule
            if not any_match:
                continue
            if reject_due_to_leq:
                continue

        results.append({
            "type": type_key,
            "type_name": type_def.get("type_name", type_key),
            "N": N,
            "rotation": rotation,
            "mapping": mapping,
            "match_count": match_count,
            "per_side": per_side,
        })

    return {
        "N": N,
        "num_matching_types": len(results),
        "matching_types": results,
    }
#
#
# def print_rule_based_result(res: Dict[str, Any]) -> None:
#     print(f"N={res['N']}, num_matching_types={res['num_matching_types']}")
#     for t in res["matching_types"]:
#         print(f"- {t['type']} ({t['type_name']}), rotation={t['rotation']}, match_count={t['match_count']}")
#         print(f"  mapping={t['mapping']}")
#         for side in CURRENT_ORDER:
#             d = t["per_side"][side]
#             if not d["comparable"]:
#                 print(f"  {side}: std={d['std_side']} (null), match_bottom=False")
#                 continue
#             top0 = "full" if d["top0"]["full"] else "not_full"
#             top1 = "full" if d["top1"]["full"] else "not_full"
#             print(f"  {side}: std={d['std_side']}, match_bottom={d['match_bottom']}, top0={top0}, top1={top1}")

def _candidate_quality(t: Dict[str, Any]) -> Tuple[int, int]:
    """
    Higher is better.
    (match_count, comparable_sides_count)
    """
    comparable = sum(1 for s in CURRENT_ORDER if t["per_side"][s].get("comparable"))
    return (int(t.get("match_count", 0)), comparable)


def _best_candidate(res: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Picks the best candidate among matching_types if present.
    If none, tries to use res["best_candidate"] (if you later add it), else None.
    """
    mts = res.get("matching_types") or []
    if mts:
        return max(mts, key=_candidate_quality)
    return res.get("best_candidate")


def print_rule_based_result(res: Dict[str, Any]) -> None:
    """
    Always prints:
    - N
    - num_matching_types
    Then prints:
    - all matching types (if any)
    - otherwise prints a single "best candidate" section (if available)
    """
    N = res.get("N")
    num = res.get("num_matching_types", 0)
    print(f"N={N}, num_matching_types={num}")

    def _print_type_block(t: Dict[str, Any], header_prefix: str = "-") -> None:
        print(
            f"{header_prefix} {t.get('type')} ({t.get('type_name')}), "
            f"rotation={t.get('rotation')}, match_count={t.get('match_count', 0)}"
        )
        print(f"  mapping={t.get('mapping')}")
        for side in CURRENT_ORDER:
            d = t["per_side"][side]
            if not d.get("comparable", False):
                print(f"  {side}: std={d.get('std_side')} (null), match_bottom=False")
                continue
            top0 = "full" if d["top0"]["full"] else "not_full"
            top1 = "full" if d["top1"]["full"] else "not_full"
            print(
                f"  {side}: std={d.get('std_side')}, "
                f"match_bottom={d.get('match_bottom')}, top0={top0}, top1={top1}"
            )

    # If we have matching types, print them all (existing behavior)
    mts = res.get("matching_types") or []
    if mts:
        for t in mts:
            _print_type_block(t, header_prefix="-")
        return

    # Otherwise: print match=0, and print best candidate situation if we have one
    best = _best_candidate(res)
    if best is None:
        print("- No matching types and no best candidate available.")
        return

    # Force showing match_count=0 if truly no matching types were accepted
    best = dict(best)
    best["match_count"] = best.get("match_count", 0)

    print("- No matching types accepted. Best candidate (closest):")
    _print_type_block(best, header_prefix="*")

if __name__ == "__main__":
    STANDARD = load_standard_json("deprecated_nongrid_pallet_standard_matrix.json")

    # current = {
    #     "Side1": [["s"], ["s"], ["s"], ["s"]],
    #     "Side2": [["s", "s"], ["s", "s"], ["s", "s"], ["s", "s"]],
    #     "Side3": [["s"], ["s"], ["s"], ["s"]],
    #     "Side4": [["s", "s"], ["s", "s"], ["s", "s"], ["s", "s"]],
    #     "Side5": [["s"], ["s"]],
    #     "Side6": [["s"], ["s"]],
    # }

    #1770137076
    # current ={'Side1': [['w', 'l', 'w', 'w', 'l'], ['w', 'w', 'w', 'w', 'w'], ['w', 'w', 'w', 'w'], ['l', 'l'],
    #            ['w', 'w', 'w', 'w'], ['w', 'w', 'w', 'w']],
    #  'Side2': [['l', 'l', 'w', 'l', 'w'], ['w', 'l', 'l', 'l'], ['l', 'w', 'l'], ['l', 'l', 'w'], ['l', 'w', 'l'],
    #            ['w', 'l', 'l']],
    #  'Side3': [['w', 'w', 'w', 'w'], ['w', 'w', 'w', 'w'], ['l', 'l'], ['w', 'w', 'w', 'w'], ['w', 'w', 'w', 'w'],
    #            ['w', 'w', 'w', 'w'], ['l', 'l']],
    #  'Side4': [['w', 'l', 'l'], ['l', 'w', 'l'], ['l', 'l', 'w'], ['l', 'w', 'l'], ['w', 'l', 'l'], ['l', 'w', 'l'],
    #            ['l', 'l', 'w']], 'Side5': [['l', 'l'], ['w', 'l', 'l'], ['l', 'l'], ['w'], ['l', 'l']],
    #  'Side6': [['w', 'w', 'w', 'w'], ['w', 'w', 'w', 'w'], ['l', 'l']]}

    # 1768241056
    current = {'Side1': [['l', 'w'], ['w', 'l'], ['l', 'w'], ['w', 'l'], ['l', 'w'], ['w', 'l'], ['l', 'w'], ['w', 'l'],
               ['l', 'w']],
     'Side2': [['w', 'w', 'w'], ['l', 'l'], ['w', 'w', 'w'], ['l', 'l'], ['w', 'w', 'w'], ['l', 'l'], ['w', 'w', 'w'],
               ['l', 'l'], ['w', 'w', 'w']],
     'Side3': [['w', 'l'], ['l', 'w'], ['w', 'l'], ['l', 'w'], ['w', 'l'], ['l', 'w'], ['w', 'l'], ['l', 'w'],
               ['w', 'l']],
     'Side4': [['l', 'l'], ['w', 'w', 'w'], ['l', 'l'], ['w', 'w', 'w'], ['l', 'l'], ['w', 'w', 'w'], ['l', 'l'],
               ['w', 'w', 'w'], ['l', 'l']], 'Side5': [['w', 'w', 'w'], ['l', 'l']],
     'Side6': [['l', 'l', 'w'], ['l', 'w']]}

    #1771623486 type 4 -- correct
    current = {'Side1': [['w', 'w', 'w', 'w'], ['w', 'w', 'w', 'w'], ['w', 'w', 'w', 'w'], ['l', 'l'], ['w', 'w', 'w', 'w'], ['w', 'w', 'w', 'w'], ['l', 'l']], 'Side2': [['l', 'w', 'l'], ['w', 'l', 'l'], ['l', 'w', 'l'], ['l', 'l', 'w'], ['w', 'l', 'l'], ['l', 'w', 'l'], ['l', 'l', 'w']], 'Side3': [['w', 'w', 'w', 'w'], ['l', 'l'], ['w', 'w', 'w', 'w'], ['w', 'w', 'w', 'w'], ['l', 'l'], ['w', 'w', 'w', 'w'], ['w', 'w', 'w', 'w']], 'Side4': [['l', 'w', 'l'], ['l', 'l', 'w'], ['l', 'w', 'l'], ['w', 'l', 'l'], ['l', 'l', 'w'], ['l', 'w', 'l'], ['w', 'l', 'l']], 'Side5': [['w', 'l', 'l'], ['l'], ['l']], 'Side6': [['w', 'w', 'w', 'w'], ['l', 'l'], ['w', 'w', 'w', 'w']]}

    # current = {'Side1': [['w', 'w', 'w', 'w'], ['w', 'w', 'w', 'w'], ['w', 'w', 'w', 'w'], ['l', 'l'], ['w', 'w', 'w', 'w'], ['w', 'w', 'w', 'w'], ['l', 'l']],
    #            'Side2': [['l', 'w', 'l'], ['w', 'l', 'l'], ['l', 'w', 'l'], ['l', 'l', 'w'], ['w', 'l', 'l'], ['l', 'w', 'l'], ['l', 'l', 'w']],
    #            'Side3': [['w', 'w', 'w', 'w'], ['l', 'l'], ['w', 'w', 'w', 'w'], ['w', 'w', 'w', 'w'], ['l', 'l'], ['w', 'w', 'w', 'w'], ['w', 'w', 'w', 'w']],
    #            'Side4': [['l', 'w', 'l'], ['l', 'l', 'w'], ['l', 'w', 'l'], ['w', 'l', 'l'], ['l', 'l', 'w'], ['l', 'w', 'l'], ['w', 'l', 'l']],
    #            'Side5': [['w', 'l', 'l'], ['l'], ['l']], 'Side6': [['w', 'w', 'w', 'w'], ['l', 'l'], ['w', 'w', 'w', 'w']]}
#17771007817 type 6
    # current = {'Side1': [['w', 'w', 'w', 'w', 'w'], ['w', 'w', 'w', 'w', 'w'], ['l', 'l', 'w'], ['l', 'l', 'w'], ['w', 'l', 'l'],
    #            ['w', 'l', 'l'], ['w', 'w', 'w', 'w', 'w'], ['w', 'w', 'w', 'w', 'w']],
    #  'Side3': [['w', 'w', 'w', 'w', 'w'], ['w', 'w', 'w', 'w', 'w'], ['w', 'l', 'l'], ['w', 'l', 'l'], ['l', 'l', 'w'],
    #            ['l', 'l', 'w'], ['w', 'w', 'w', 'w', 'w'], ['w', 'w', 'w', 'w', 'w']],
    #  'Side4': [['l', 'l', 'l'], ['l', 'l', 'l'], ['l', 'l', 'l'], ['l', 'l', 'l'], ['w', 'l', 'l', 'w'],
    #            ['w', 'l', 'l', 'w'], ['l', 'l', 'l'], ['l', 'l', 'l']]}

    res = classify_pallet_rule_based(current, STANDARD)
    print_rule_based_result(res)