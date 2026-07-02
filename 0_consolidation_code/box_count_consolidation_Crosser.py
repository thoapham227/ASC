#from __future__ import annotations
import argparse
import contextlib
import io
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import csv

from Secondstep_classify_nongrid_type import run_pipeline

"""Single-pallet runner intended for hosting in Crosser.

``main(pallet_id)`` runs the full pipeline (steps 1 -> 2 -> 3 -> 4 +
retry) and returns a tuple ``(final_count, info)``:

- ``final_count``: consolidated ``total_box_count`` from step 4
  (``-999`` if anything along the way violated a rule).
- ``info``: dict of structured fields ready to print -- bcpl,
  grid/middle-front-back flags, matched type, per-side wls verdicts,
  per-box depth rows, etc.

The pipeline's own verbose stdout is captured silently inside
``main()``. The ``__main__`` block below has each diagnostic print on
its own line so you can comment out any line you don't need without
touching the rest. The default usually-needed line is the final count.

Usage:
    # As a function:
    from box_count_consolidation_call import main
    final, info = main("1778163527")
    final, info = main("1778163527", root_dir=r"C:\\path\\to\\Batch 2")

    # As a CLI:
    python box_count_consolidation_call.py <pallet_id> [<root_dir>]

If ``root_dir`` is omitted, falls back to ``PALLET_DATA_ROOT`` in the
environment / .env file.
"""

def append_to_csv(file_name, pallet_id, count):
    # Open the CSV file in append mode
    with open(file_name, mode='a', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        
        # Write the string as a new row (single column)
        writer.writerow([pallet_id, count])

def _load_dotenv_simple() -> None:
    """Load .env into ``os.environ`` so ``PALLET_DATA_ROOT`` is visible
    when called as a function. No-op if python-dotenv isn't installed
    and there's no .env file in CWD.
    """
    try:
        from dotenv import load_dotenv
        load_dotenv()
        return
    except Exception:
        pass
    p = Path.cwd() / ".env"
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# ---------- info builder (turns pipeline result into print-ready pieces) ----------

def _wls_side_line(side: str, d: Dict[str, Any]) -> str:
    """One human-readable line describing the test3_wls outcome on a side."""
    std_side = d.get("std_side")
    mode = d.get("mode")
    if mode == "none_skipped":
        verdict = "PASS (standard side is None - nothing to verify)"
    elif mode == "auto_pass_uniform":
        cu = d.get("cur_uniform"); su = d.get("std_uniform")
        verdict = f"PASS (auto-pass: cur_uniform={cu} std_uniform={su})"
    elif mode == "checked":
        unmatched_layers = d.get("unmatched_layers_from_bottom") or []
        if not unmatched_layers:
            verdict = f"PASS all {d['total_rows']} compared layers"
        else:
            verdict = (f"{'PASS' if d['passed'] else 'FAIL'} - "
                       f"didn't match for layer(s) from bottom: "
                       f"{unmatched_layers} "
                       f"({d['unmatched_rows']}/{d['total_rows']} unmatched)")
    else:
        verdict = f"({mode}) {d.get('reason', '')}"
    return f"standard {std_side} = testing {side}: {verdict}"


def _round_floats(obj: Any, ndigits: int = 3) -> Any:
    """Recursively round all float values in nested containers."""
    if isinstance(obj, bool) or obj is None:
        return obj
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, dict):
        return {k: _round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_floats(v, ndigits) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_round_floats(v, ndigits) for v in obj)
    return obj


def _build_info(result: Dict[str, Any]) -> Dict[str, Any]:
    """Extract structured fields from the pipeline result."""
    summary = result.get("summary") or {}
    step3 = result.get("step3") or {}
    step4 = result.get("step4") or {}
    classification = result.get("classification")
    fs = result.get("firststep") or {}

    standard_max_layers = None
    wls_lines: List[str] = []
    accepted = (classification or {}).get("accepted") or []
    if accepted:
        entry = accepted[0]
        standard_max_layers = (entry.get("test1_maxlayer") or {}).get("max_layers")
        t3 = entry.get("test3_wls") or {}
        by_side = t3.get("by_side") or {}
        for side in ("Side1", "Side2", "Side3", "Side4"):
            if side in by_side:
                wls_lines.append(_wls_side_line(side, by_side[side]))

    depth_rows = []
    for row in step3.get("per_box") or []:
        row = dict(row)
        for key in ("avg_depth_raw", "avg_depth", "height_above_ground"):
            if row.get(key) is not None:
                row[key] = round(float(row[key]), 3)
        depth_rows.append(row)

    # Extract layer clustering method info from each side's debug data
    layer_cluster_info = {}
    debug_by_side = fs.get("debug_by_side") or {}
    for side, debug_data in debug_by_side.items():
        method = debug_data.get("method_used", "unknown")
        layer_debug = (debug_data.get("debug") or {}).get("layer_debug") or {}
        
        # Extract correction value for slant or other relevant info
        info_str = method
        if "slant_adj" in method:
            # For slant, show the slope (m value) and score
            slant_m = layer_debug.get("slant_m")
            candidate_scores = layer_debug.get("candidate_scores", {})
            if "slant_adj" in candidate_scores:
                slant_score = candidate_scores["slant_adj"]
                score_val = slant_score.get('score', '?')
                if slant_m is not None:
                    info_str = f"{method} (m={slant_m:.6f}, score={score_val:.4f})"
                else:
                    info_str = f"{method} (score={score_val:.4f})"
        elif "height_corrected" in method:
            candidate_scores = layer_debug.get("candidate_scores", {})
            if "height_corrected_y2" in candidate_scores:
                score = candidate_scores["height_corrected_y2"]
                info_str = f"{method} (score={score.get('score', '?'):.4f}, beta={layer_debug.get('height_corr_beta', '?')})"
        
        layer_cluster_info[side] = info_str
    
    info = {
        "pallet_id": summary.get("pallet_id"),
        "final": step4.get("total_box_count"),
        "violate": step4.get("violate"),
        "reason": step4.get("reason"),
        "source": step4.get("source"),
        "bcpl": summary.get("box_count_per_layer"),
        "gridbased": summary.get("gridbased"),
        "middle_front_back_pallet": fs.get("middle_front_back_pallet"),
        "sides_middle_front_back": fs.get("sides_middle_front_back") or [],
        "matched_type": summary.get("matched_type"),
        "rotation": summary.get("rotation"),
        "mapping": summary.get("mapping"),
        "standard_max_layers": standard_max_layers,
        "wls_lines": wls_lines,
        "layer_cluster_info": layer_cluster_info,
        "depth_rows": depth_rows,
        "depth_violate": step3.get("violate"),
        "depth_reason": step3.get("reason"),
        "k_expected": step3.get("k_expected"),
        "k_actual": step3.get("k_actual"),
        "h_box_estimate": round(float(step3["h_box_estimate"]), 3) if step3.get("h_box_estimate") is not None else None,
        "counts_by_group": step3.get("counts_by_group"),
        "inset_frac": step3.get("inset_frac"),
        # Full pipeline result for anything not covered above.
        "raw_result": result,
    }
    return _round_floats(info, ndigits=3)



# ---------- entry point (callable as function OR CLI) ----------

def main(
    pallet_id: Optional[str] = None,
    root_dir: Optional[str] = None,
    argv: Optional[list] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Run the pipeline on one pallet and return ``(final_count, info)``.

    Call as a normal function:
        final, info = main("1778163527")
        final, info = main("1778163527", root_dir=r"C:\\path\\to\\Batch 2")

    Or as a CLI (argv parsed when pallet_id is not given):
        python box_count_consolidation_call.py <pallet_id> [<root_dir>]

    The pipeline's own verbose stdout is suppressed -- the caller is in
    charge of which fields from ``info`` (if any) to print.
    """
    if pallet_id is None:
        if argv is None:
            argv = sys.argv[1:]
        ap = argparse.ArgumentParser(
            description="Run the full pallet pipeline on a single "
                        "pallet_id and return (final_count, info)."
        )
        ap.add_argument("pallet_id", help="Pallet id to process.")
        ap.add_argument(
            "root_dir", nargs="?", default=None,
            help="Detection + depth folder. Falls back to "
                 "PALLET_DATA_ROOT from env.",
        )
        args = ap.parse_args(argv)
        pallet_id = args.pallet_id
        root_dir = root_dir or args.root_dir

    if not root_dir:
        _load_dotenv_simple()
        root_dir = os.environ.get("PALLET_DATA_ROOT", "").strip()
    if not root_dir:
        raise ValueError(
            "root_dir not provided and PALLET_DATA_ROOT not set in env"
        )

    # Silence the pipeline's verbose stdout; caller prints from `info`.
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = run_pipeline(pallet_id=str(pallet_id), root_dir=root_dir)

    info = _build_info(result)
    return info["final"], info


def msg_handler(msg, module):
    """Crosser message handler: run one pallet and forward results."""
    pallet_id = msg.get("PalletId") or msg.get("pallet_id")
    root_dir = msg.get("RootDir") or msg.get("root_dir") or os.environ.get("CROSSER_PALLET_ROOT", "")
    if not pallet_id:
        msg["Error"] = "PalletId missing from message"
        msg["Final"] = -999
        module.next(msg)
        return
    if not root_dir:
        _load_dotenv_simple()
        root_dir = os.environ.get("PALLET_DATA_ROOT", "").strip()
    if not root_dir:
        msg["Error"] = "RootDir not in message and PALLET_DATA_ROOT not set"
        msg["Final"] = -999
        module.next(msg)
        return

    final, info = main(str(pallet_id), root_dir=str(root_dir))
    msg["Final"] = final
    msg["Violate"] = bool(info.get("violate"))
    if info.get("violate"):
        msg["Reason"] = info.get("reason")
    msg["BoxCountPerLayer"] = info.get("bcpl")
    msg["GridBased"] = info.get("gridbased")
    msg["MatchedType"] = info.get("matched_type")
    msg["Info"] = info
    append_to_csv(os.path.join(root_dir, "count_log.csv"), pallet_id, final)
    module.next(msg)