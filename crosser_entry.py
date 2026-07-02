"""Crosser Python-module entry point for the pallet pipeline.

Crosser calls ``process(message)`` once per incoming message. We read
the pallet id and data folder from the message, run the pipeline, and
write the results back onto the same message dict.

Expected input fields on ``message``:
    PalletId   (str)  -- required, e.g. "1778162250"
    RootDir    (str)  -- optional; folder holding the 6 CSVs for this
                         pallet. If omitted, falls back to the
                         CROSSER_PALLET_ROOT env var on the Edge Node.

Output fields written back to ``message``:
    Final              -- consolidated box count, -999 on rule violation
    Violate            -- bool, True if pipeline flagged a rule violation
    Reason             -- str, violation reason (only when Violate)
    BoxCountPerLayer   -- list[int], bottom -> top
    GridBased          -- bool
    MatchedType        -- int or None
    Error              -- str, present only if an exception was raised
"""

from __future__ import annotations

import os
import traceback
from typing import Any, Dict

from box_count_consolidation_call import main


def process(message: Dict[str, Any]) -> Dict[str, Any]:
    pallet_id = message.get("PalletId")
    if not pallet_id:
        message["Error"] = "PalletId missing from message"
        message["Final"] = -999
        return message

    root_dir = message.get("RootDir") or os.environ.get("CROSSER_PALLET_ROOT", "")
    if not root_dir:
        message["Error"] = "RootDir not in message and CROSSER_PALLET_ROOT not set"
        message["Final"] = -999
        return message

    try:
        final, info = main(str(pallet_id), root_dir=str(root_dir))
    except Exception as e:
        message["Error"] = f"{type(e).__name__}: {e}"
        message["Traceback"] = traceback.format_exc()
        message["Final"] = -999
        return message

    message["Final"] = final
    message["Violate"] = bool(info.get("violate"))
    if info.get("violate"):
        message["Reason"] = info.get("reason")
    message["BoxCountPerLayer"] = info.get("bcpl")
    message["GridBased"] = info.get("gridbased")
    message["MatchedType"] = info.get("matched_type")
    return message


if __name__ == "__main__":
    # Quick local smoke test mirroring how Crosser would invoke us.
    test_msg = {
        "PalletId": "1778162250",
        "RootDir": r"C:\Users\sesa655336\Downloads\OneDrive_2026-05-13"
                   r"\images for kate consolidation\Batch 2",
    }
    out = process(test_msg)
    print(out)