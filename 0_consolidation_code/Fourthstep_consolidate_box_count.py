# Fourthstep_consolidate_box_count.py
"""
Step 4 of the pallet pipeline.

Goal
----
Combine the side-view per-layer counts from steps 1 + 2
(``summary["box_count_per_layer"]``) with the ceiling-camera depth
clusters from step 3 (``step3["counts_by_group"]``) into a single
``total_box_count`` per pallet, and surface mismatches between the two
data sources as explicit violations.

Cases
-----
1. **Both full**: ``bcpl`` has no ``-1`` and step 3 returns one
   cluster -> ``total = sum(bcpl)``.
2. **Conflict** (matrix says full but depth says not, or vice versa,
   or partial-layer count != clusters - 1): violation, prints the
   debug fields and returns ``total_box_count = -999``.
3. **Both partial**:
   - 1 partial layer: ``total = sum_full_layers + G1`` (G1 = top cluster
     count = the top layer's box count).
   - 2 partial layers (strict Lexington -- top and top-1 missing in
     identical positions, so G2 = 0): ``total = sum_full_layers + 2*G1``.
     If step 3's middle cluster (G2) is non-zero, the formula
     under-counts -- the function also reports
     ``total_general = sum_full + 2*G1 + G2`` as a diagnostic and adds
     a warning that strict Lexington appears violated.

Step 3 violations are propagated as-is.

Auto-invoked from ``run_pipeline`` after step 3.
"""

from __future__ import annotations

from typing import Any, Dict, List
# 6 layers :
# [10,10,10,10,10,10]
# [10,10,10,10,10,-1]
# [10,10,10,10,-1,-1] =40 + 6*2

def _conflict(
    pallet_id: str,
    summary: Dict[str, Any],
    step3: Dict[str, Any],
    message: str,
) -> Dict[str, Any]:
    """Pack a conflict result and print the debug fields for the user."""
    print(f"\n[step 4] CONFLICT: {message}")
    print(f"  pallet_id={pallet_id}")
    print(f"  bcpl={summary.get('box_count_per_layer')}")
    print(f"  per_layer_capacity={summary.get('per_layer_capacity')}")
    print(f"  source={summary.get('source')}")
    print(f"  step3.k_actual={step3.get('k_actual')}")
    print(f"  step3.counts_by_group={step3.get('counts_by_group')}")
    print(f"  step3.cluster_centers_depth={step3.get('cluster_centers_depth')}")
    print(f"  step3.h_box_estimate={step3.get('h_box_estimate')}")
    return {
        "pallet_id": pallet_id,
        "total_box_count": -999,
        "violate": True,
        "reason": message,
        "source": "conflict",
    }


def run_step4(
    summary: Dict[str, Any],
    step3: Dict[str, Any],
) -> Dict[str, Any]:
    """Consolidate step 1+2 and step 3 into one box count per pallet."""
    pallet_id = str(summary.get("pallet_id") or step3.get("pallet_id") or "")

    # Propagate any step 3 violation as-is.
    if step3.get("violate"):
        return {
            "pallet_id": pallet_id,
            "total_box_count": step3.get("total_box_count", -999),
            "violate": True,
            "reason": step3.get("reason"),
            "source": "step3_violation",
        }

    bcpl: List[int] = list(summary.get("box_count_per_layer") or [])
    groups: Dict[int, int] = dict(step3.get("counts_by_group") or {})
    # `counts_by_group` keys may be ints or strings depending on serialization.
    # Normalize to ints.
    groups = {int(k): int(v) for k, v in groups.items()}
    k_actual = int(step3.get("k_actual", 0) or 0)

    if not bcpl:
        return _conflict(pallet_id, summary, step3,
                         "empty box_count_per_layer from step 1/2")

    n_partial = sum(1 for v in bcpl if v == -1)
    matrix_full = (n_partial == 0)
    depth_full = (k_actual == 1)
    cap = int(summary.get("per_layer_capacity") or 0)
    # Top-layer capacity. For grid pallets bcpl is uniform so this
    # equals `cap`. For non-grid types with non-uniform layer capacities
    # (e.g. Type 2: bottom 5 layers = 6 boxes/layer, top 3 = 5/layer),
    # only bcpl[-1] reflects what the ceiling camera should see.
    top_cap = int(bcpl[-1]) if bcpl and bcpl[-1] > 0 else 0
    G1 = groups.get(1, 0)
    G2 = groups.get(2, 0)
    G3 = groups.get(3, 0)
    sum_full = sum(v for v in bcpl if v > 0)

    # ---- Case 1: both full -------------------------------------------------
    if matrix_full and depth_full:
        # Ceiling top count should match the top-layer capacity; if not,
        # surface as conflict so the user can debug detection coverage.
        if top_cap and G1 != top_cap:
            return _conflict(pallet_id, summary, step3,
                             f"both sources say full but ceiling top count "
                             f"{G1} != top_layer_capacity {top_cap}")
        return {
            "pallet_id": pallet_id,
            "total_box_count": sum(bcpl),
            "violate": False,
            "reason": None,
            "source": "agreed_full",
            "sum_full": sum_full,
            "top_layer_count_from_ceiling": G1,
        }

    # ---- Case 2: matrix-vs-depth disagreement ------------------------------
    if matrix_full and not depth_full:
        return _conflict(pallet_id, summary, step3,
                         f"matrix says pallet is full (no -1 in bcpl) but "
                         f"depth found {k_actual} clusters")
    if not matrix_full and depth_full:
        return _conflict(pallet_id, summary, step3,
                         f"matrix says {n_partial} partial layer(s) but "
                         f"depth found only 1 cluster (top looks full)")

    # ---- Case 3: both partial -- validate cluster-count match --------------
    expected_k = n_partial + 1
    if k_actual != expected_k:
        return _conflict(pallet_id, summary, step3,
                         f"matrix has {n_partial} partial layer(s) -> expect "
                         f"{expected_k} clusters, but depth found {k_actual}")

    if n_partial == 1:
        total = sum_full + G1
        return {
            "pallet_id": pallet_id,
            "total_box_count": total,
            "violate": False,
            "reason": None,
            "source": "1_layer_partial",
            "sum_full": sum_full,
            "top_layer_count_from_ceiling": G1,
        }

    if n_partial == 2:
        # User's stated Lexington formula (strict same-position assumption).
        total = sum_full + 2 * G1
        warnings: List[str] = []

        # Diagnostic: under strict Lexington, G2 should be 0 (no columns
        # where only top is missing). If G2 > 0 the data implies a looser
        # arrangement and our formula under-counts by G2.
        if G2 > 0:
            warnings.append(
                f"groups[2]={G2} > 0 -- strict Lexington (same-position "
                f"missing in top and top-1) appears violated"
            )
        # Diagnostic: visible cluster sum should equal capacity (every
        # column shows the topmost present box).
        if cap and (G1 + G2 + G3) != cap:
            warnings.append(
                f"G1+G2+G3 = {G1 + G2 + G3} != per_layer_capacity {cap} "
                f"(some columns may be missing all 3 visible layers, or "
                f"detection is incomplete)"
            )
        total_general = sum_full + 2 * G1 + G2
        return {
            "pallet_id": pallet_id,
            "total_box_count": total,
            "violate": False,
            "reason": None,
            "source": "2_layer_partial_lexington",
            "sum_full": sum_full,
            "top_layer_count_from_ceiling": G1,
            "mid_layer_count_from_ceiling": G2,
            "bottom_visible_count_from_ceiling": G3,
            "total_general_no_lexington": total_general,
            "warnings": warnings,
        }

    # n_partial > 2 should have been caught by step 3's rule check.
    return _conflict(pallet_id, summary, step3,
                     f"unexpected n_partial={n_partial}")


def print_step4(result: Dict[str, Any]) -> None:
    print("\n=== step 4 (consolidate box count) ===")
    print(f"pallet_id={result['pallet_id']}")
    if result.get("violate"):
        print(f"VIOLATE/CONFLICT: {result['reason']}")
        print(f"total_box_count={result['total_box_count']}")
        return
    print(f"source={result['source']}")
    print(f"total_box_count={result['total_box_count']} boxes")
    if "sum_full" in result:
        print(f"sum_full_layers_from_matrix={result['sum_full']}")
    if "top_layer_count_from_ceiling" in result:
        print(f"top_layer_count_from_ceiling={result['top_layer_count_from_ceiling']}")
    if "mid_layer_count_from_ceiling" in result:
        print(f"mid_layer_count_from_ceiling={result['mid_layer_count_from_ceiling']}")
        print(f"bottom_visible_count_from_ceiling={result['bottom_visible_count_from_ceiling']}")
        print(f"total_general_no_lexington={result['total_general_no_lexington']}")
    for w in result.get("warnings") or []:
        print(f"  [WARN] {w}")
