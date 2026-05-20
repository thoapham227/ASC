#from __future__ import annotations
import json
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

    return {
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
        "depth_rows": step3.get("per_box") or [],
        "depth_violate": step3.get("violate"),
        "depth_reason": step3.get("reason"),
        "k_expected": step3.get("k_expected"),
        "k_actual": step3.get("k_actual"),
        "h_box_estimate": step3.get("h_box_estimate"),
        "counts_by_group": step3.get("counts_by_group"),
        "inset_frac": step3.get("inset_frac"),
        # Full pipeline result for anything not covered above.
        "raw_result": result,
    }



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


# ---------- CLI: each print below is individually commentable ----------


def msg_handler(msg, module):
# ---------- entry point (callable as function OR CLI) ----------


    """Run the pipeline on one pallet and return ``(final_count, info)``.

    Call as a normal function:
        final, info = main("1778163527")
        final, info = main("1778163527", root_dir=r"C:\\path\\to\\Batch 2")

    Or as a CLI (argv parsed when pallet_id is not given):
        python box_count_consolidation_call.py <pallet_id> [<root_dir>]

    The pipeline's own verbose stdout is suppressed -- the caller is in
    charge of which fields from ``info`` (if any) to print.
    """
    pallet_id = msg["pallet_id"]
    root_dir = msg["root_dir"]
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
    msg["final"] =  info["final"]
    msg["info"] = info
    csv_path = root_dir + "count_log.csv"
    append_to_csv(csv_path, pallet_id, info["final"])

# ---------- CLI: each print below is individually commentable ----------
    module.next(msg)