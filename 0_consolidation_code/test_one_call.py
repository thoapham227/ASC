import json
import re
from pathlib import Path

from box_count_consolidation_Crosser import main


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
    "depth_rows": "Depth rows",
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
# folder = Path(r"C:\Users\sesa655336\Downloads\OneDrive_2026-05-13\images for kate consolidation\Batch 2")
# Batch 4 now not good
folder = Path(r"C:\Users\sesa655336\Downloads\OneDrive_2026-05-13\images for kate consolidation\Batch 4")

# Map each pid to the set of "tags" (side code + file type) we found.
# Tags we care about for completeness: the 6 entries in REQUIRED below.
REQUIRED = {
    "152_0_box_coord",   # Side1 detections
    "152_90_box_coord",  # Side2 detections
    "122_0_box_coord",   # Side3 detections
    "122_90_box_coord",  # Side4 detections
    "245_0_box_coord",   # ceiling detections
    "245_0_depth_raw",   # ceiling depth grid
}
# Filenames look like img_<side_code>_<pid>_<suffix>.csv. We extract
# (side_code, suffix-without-extension) and check it's in REQUIRED.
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
#
#

  #      ______________________________________________________________
# TEST MANY PALLET IDs ON REMOTE/LOCAL ROOT
# root_dir = r"D:\ASC"
# "1782915204", "1782915480", "1782916030", "1782916075", "1782916143",
#     "1782916189", "1782916265", "1782916431", "1782916503", "1782916548",
#     "1782916700", "1782916961", "1782917006", "1782917070", "1782917115",
#     "1782917401", "1782917722", "1782920567", "1782920659", "1782920812",
#     "1782920905", "1782921204", "1782921249", "1782921301", "1782921410",
#     "1782921530", "1782921574", "1782921675", "1782921742", "1782921932",
#     "1782921976", "1782922282", "1782922327", "1782922389", "1782922628",
#     "1782922757", "1782923040", "1782923383", "1782923601", "1782923711",
# 18: "1782924089", "1782924426",
# See another box on 122_0: "1782924471",
# pids = [
#         "1782924089", "1782924426", "1782924471", "1782924515", "1782924576",
#     "1782924719", "1782924764", "1782924864", "1782924909", "1782924970",
#     "1782925076", "1782925140", "1782925210", "1782925317", "1782925483",
#     "1782925528", "1782925628", "1782925841", "1782926122", "1782926193",
#     "1782926291", "1782926472", "1782926520", "1782926710", "1782926755",
#     "1782926851", "1782926925", "1782927099", "1782927946", "1782928118",
# ]
#
# # Keep order, remove duplicates if any were pasted twice.
# pids = list(dict.fromkeys(pids))
#
# import time
#
# ok = violate_999 = violate_111 = err = 0
# print(f"Running {len(pids)} pids on root_dir={root_dir}\n")
# per_pid_times = []
#
# for pid in pids:
#     t0 = time.time()
#     try:
#         final, info = main(pid, root_dir=root_dir)
#         reason = info.get("reason")
#         if final == -999:
#             violate_999 += 1
#         elif final == -111:
#             violate_111 += 1
#         else:
#             ok += 1
#         elapsed = time.time() - t0
#         per_pid_times.append((pid, elapsed))
#         print(f"{pid}: {final} ({elapsed:.2f}s)  reason={reason}")
#     except Exception as e:
#         err += 1
#         elapsed = time.time() - t0
#         per_pid_times.append((pid, elapsed))
#         print(f"{pid}: ERROR ({elapsed:.2f}s) {e!r}")
#
# print()
# if per_pid_times:
#     avg_time = sum(t for _, t in per_pid_times) / len(per_pid_times)
#     print(f"Average per-pallet: {avg_time:.2f}s")
# print(
#     f"RESULT over {len(pids)} pids: "
#     f"{ok} resolved | {violate_999} -999 | {violate_111} -111 | {err} exceptions"
# )

# Optional: single-pallet deep debug block (uncomment when needed).
final, info = main("1779289160", root_dir=str(folder))
print("got", final)
print_info_pretty(info)
