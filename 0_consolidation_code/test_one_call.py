import json
import os
import re
from pathlib import Path

from box_count_consolidation_Crosser import main
# Thirdstep's loader searches both .env and the repo-root daniel.env
# (Crosser's only looks for .env in the cwd).
from Thirdstep_ceiling_top_layer_count import _load_dotenv_simple

# Load WORK_FILE_PATH / NOT_WORK_FILE_PATH (and the rest of the env) from
# .env / daniel.env so the data folders aren't hardcoded here.
_load_dotenv_simple()


DISPLAY_LABELS = {
    "pallet_id": "Pallet ID",
    "final": "Final box count",
    "violate": "Violation code",
    "reason": "Reason",
    "source": "Source",
    "bcpl": "Boxes per layer",
    "gridbased": "Grid based",
    "middle_front_back_pallet": "Middle front/back pallet",
    "sides_middle_front_back": "Sides middle front/back",
    "matched_type": "Matched type",
    "rotation": "Rotation",
    "mapping": "Mapping",
    "standard_max_layers": "Standard max layers",
    "wls_lines": "WLS lines",
    "layer_cluster_info": "Layer cluster info",
      "depth_violate": "Depth violation code",
    "depth_reason": "Depth reason",
    "k_expected": "Expected K",
    "k_actual": "Actual K",
    "h_box_estimate": "Estimated box height",
    "counts_by_group": "Counts by group",
    "inset_frac": "Inset fraction",
    "raw_result": "Raw pipeline result",
}


def _rename_keys_for_display(value):
    if isinstance(value, dict):
        return {
            DISPLAY_LABELS.get(key, key): _rename_keys_for_display(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_rename_keys_for_display(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_rename_keys_for_display(item) for item in value)
    return value


def _is_scalar(value):
    return value is None or isinstance(value, (str, int, float, bool))


def _is_scalar_sequence(value):
    return isinstance(value, (list, tuple)) and all(_is_scalar(item) for item in value)


def _is_matrix_like(value):
    return (
        isinstance(value, (list, tuple))
        and bool(value)
        and all(_is_scalar_sequence(row) for row in value)
    )


def _is_inline_dict(value):
    return isinstance(value, dict) and value and len(value) <= 6 and all(_is_scalar(item) for item in value.values())


def _format_scalar(value):
    return json.dumps(value, ensure_ascii=False, default=str)


def _format_inline_dict(value):
    parts = [f"{key}: {_format_scalar(item)}" for key, item in value.items()]
    return "{" + ", ".join(parts) + "}"


def _format_compact(value, indent=0):
    pad = " " * indent
    child_pad = " " * (indent + 2)

    if isinstance(value, dict):
        if _is_inline_dict(value):
            return f"{pad}{_format_inline_dict(value)}"
        if not value:
            return f"{pad}{{}}"
        lines = []
        for key, item in value.items():
            if _is_scalar(item):
                lines.append(f"{pad}{key}: {_format_scalar(item)}")
            else:
                lines.append(f"{pad}{key}:")
                lines.append(_format_compact(item, indent + 2))
        return "\n".join(lines)

    if _is_scalar_sequence(value):
        return f"{pad}{json.dumps(list(value), ensure_ascii=False, default=str)}"

    if _is_matrix_like(value):
        rows = [f"{child_pad}{json.dumps(list(row), ensure_ascii=False, default=str)}" for row in value]
        return f"{pad}[\n" + ",\n".join(rows) + f"\n{pad}]"

    if isinstance(value, (list, tuple)):
        if not value:
            return f"{pad}[]"
        lines = [f"{pad}["]
        for item in value:
            if _is_scalar(item):
                lines.append(f"{child_pad}{_format_scalar(item)},")
            elif _is_inline_dict(item):
                lines.append(f"{child_pad}{_format_inline_dict(item)},")
            else:
                formatted = _format_compact(item, indent + 2)
                lines.append(formatted + ",")
        lines.append(f"{pad}]")
        return "\n".join(lines)

    return f"{pad}{_format_scalar(value)}"


def print_info_pretty(info):
    pretty_info = _rename_keys_for_display(info)
    print("info:")
    print(_format_compact(pretty_info))


# Process many in a loop
# for pid in  [
#       "1778169279",
#       "1778169515",
#       "1778168860",
#       "1778168466",
#       "1778162986",
#       "1778165060",
#       "1778162678",
#       "1778167970",
#       "1778168949",
#       "1778168743",
#       "1778167925",
#       "1778162250",
#       "1778163527",
#       "1778164202",
#       "1778169151",
#   ]:
#     try:
#         final, info = main(pid)
#         print(f"{pid}: {final}")
#     except Exception as e:
#         print(f"{pid}: ERROR {e!r}")

# Process all COMPLETE pallet IDs found in a folder. A pallet is
# considered complete only if it has all 6 required files: detection
# CSVs for the 4 stack-view sides (Side1-4) plus the ceiling box-coord
# CSV and the ceiling depth_raw CSV. Pallets missing any of these are
# reported separately so we can tell data problems apart from real
# pipeline failures.

#      ______________________________________________________________
#
PID_RE = re.compile(r"(\d{10})")
# batch 2 is good
work_file_path = Path(os.environ["WORK_FILE_PATH"])
#not good
not_work_file_path = Path(os.environ["NOT_WORK_FILE_PATH"])

# Map each pid to the set of "tags" (side code + file type) we found.
# Tags we care about for completeness: the 6 entries in REQUIRED below.

#################################
####################################
#######################

# folder = work_file_path
# REQUIRED = {
#     "152_0_box_coord",   # Side1 detections
#     "152_90_box_coord",  #  side2 detections
#     "122_0_box_coord",   # Side3 detections
#     "122_90_box_coord",  # Side4 detections
#     "245_0_box_coord",   # ceiling detections
#     "245_0_depth_raw",   # ceiling depth grid
# }
# # Filenames look like img_<side_code>_<pid>_<suffix>.csv. We extract
# # (side_code, suffix-without-extension) and check it's in REQUIRED.
# TAG_RE = re.compile(
#     r"img_(?P<side>122_0|122_90|152_0|152_90|245_0)_\d{10}_(?P<suffix>box_coord|depth_raw)\.csv$",
#     re.IGNORECASE,
# )
#
# pid_to_tags: dict[str, set[str]] = {}
# for p in folder.rglob("*"):
#     if not p.is_file():
#         continue
#     m_pid = PID_RE.search(p.name)
#     m_tag = TAG_RE.search(p.name)
#     if not m_pid or not m_tag:
#         continue
#     pid = m_pid.group(1)
#     tag = f"{m_tag.group('side')}_{m_tag.group('suffix')}"
#     pid_to_tags.setdefault(pid, set()).add(tag)
#
# complete = sorted([pid for pid, tags in pid_to_tags.items() if REQUIRED <= tags])
# incomplete = sorted([pid for pid, tags in pid_to_tags.items() if not (REQUIRED <= tags)])
#
# print(f"Found {len(pid_to_tags)} pallet ids total")
# print(f"  complete  (all 6 files): {len(complete)}")
# print(f"  incomplete (missing files): {len(incomplete)}")
# for pid in incomplete:
#     missing = sorted(REQUIRED - pid_to_tags[pid])
#     print(f"    {pid}: missing {missing}")
# print()
#
# ok = err = violate_999 = violate_111 = 0
# for pid in complete:
#     try:
#         final, info = main(pid, root_dir=str(folder))
#         if final == -999:
#             violate_999 += 1
#         elif final == -111:
#             violate_111 +=1
#         else:
#             ok += 1
#         print(f"  {pid}: {final}")
#         # Print layer clustering info by side
#         layer_info = info.get("layer_cluster_info", {})
#         if layer_info:
#             print(f"  layer_cluster: {layer_info}")
#         print (f" {info}")
#     except Exception as e:
#         err += 1
#         print(f"  {pid}: ERROR {e!r}")
# print()
# print(f"RESULT over {len(complete)} complete pallets: "
#       f"{ok} resolved | {violate_999} -999 || {violate_111} -111  {err} exceptions")

###########################
##################################
###################


# Optional: single-pallet deep debug block (uncomment when needed).
folder = not_work_file_path

#pallet_id ="1779251004" # 245_0 missing 1 box, just count only 2 box, instead of 3
# pallet_id ="1779287767" #got an extra box, id 8 on 122_0
# pallet_id = "1779283895" #this is real problem, middle front/back to strict ---> SOLVED
# pallet_id ="1779303588" #MFB SOLVED
# pallet_id = '1779302791' #cone, SOLVED
# ne needs to be removed --- Solved
# pallet_id ="1779288419" --- MFB solved
# pallet_id ='1779288058' # problems with so many background boxes - SOLVED
pallet_id ='1779288823' #side 4 122.90, picking boxes on far left , have to remove background boxes another time.c
final, info = main(pallet_id, root_dir=str(folder))
print_info_pretty(info)
print("got", final)
