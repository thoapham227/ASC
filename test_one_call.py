import re
from pathlib import Path

from box_count_consolidation_call import main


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
TAG_RE = re.compile(
    r"img_(?P<side>122_0|122_90|152_0|152_90|245_0)_\d{10}_(?P<suffix>box_coord|depth_raw)\.csv$",
    re.IGNORECASE,
)

pid_to_tags: dict[str, set[str]] = {}
for p in folder.rglob("*"):
    if not p.is_file():
        continue
    m_pid = PID_RE.search(p.name)
    m_tag = TAG_RE.search(p.name)
    if not m_pid or not m_tag:
        continue
    pid = m_pid.group(1)
    tag = f"{m_tag.group('side')}_{m_tag.group('suffix')}"
    pid_to_tags.setdefault(pid, set()).add(tag)

complete = sorted([pid for pid, tags in pid_to_tags.items() if REQUIRED <= tags])
incomplete = sorted([pid for pid, tags in pid_to_tags.items() if not (REQUIRED <= tags)])

print(f"Found {len(pid_to_tags)} pallet ids total")
print(f"  complete  (all 6 files): {len(complete)}")
print(f"  incomplete (missing files): {len(incomplete)}")
for pid in incomplete:
    missing = sorted(REQUIRED - pid_to_tags[pid])
    print(f"    {pid}: missing {missing}")
print()

ok = err = violate_999 = violate_111 = 0
for pid in complete:
    try:
        final, info = main(pid, root_dir=str(folder))
        if final == -999:
            violate_999 += 1
        elif final == -111:
            violate_111 +=1
        else:
            ok += 1
        print(f"  {pid}: {final}")
        print (f" {info}")
    except Exception as e:
        err += 1
        print(f"  {pid}: ERROR {e!r}")
print()
print(f"RESULT over {len(complete)} complete pallets: "
      f"{ok} resolved | {violate_999} -999 || {violate_111} -111  {err} exceptions")



  #      ______________________________________________________________
# #TEST ONE PALLET ID
# final, info = main("1778162250", root_dir=r"C:\Users\sesa655336\Downloads\OneDrive_2026-05-13\images for kate consolidation\Batch 2")
#
#
# # # Process one pallet
# print("got", final)
#
# # ---- PRIN MORE INFOR:
# Step 3 depth clustering ----
# if info["depth_violate"]:
#     print(f"step3 VIOLATE: {info['depth_reason']}")
# else:
#     print(f"step3: k_expected={info['k_expected']}  "
#           f"k_actual={info['k_actual']}  "
#           f"h_box_estimate={info['h_box_estimate']:.4f}m  "
#           f"counts_by_group={info['counts_by_group']}  "
#           f"inset_frac={info['inset_frac']}")
#     print(f"  {'box_id':>6} {'depth_raw':>10} {'depth_off':>10} "
#           f"{'height':>8}  cluster_id  group_name")
#     for r in info["depth_rows"]:
#         raw = r.get("avg_depth_raw")
#         raw_s = f"{raw:>10.4f}" if raw is not None else f"{'-':>10}"
#         print(f"  {r['box_id']:>6} {raw_s} {r['avg_depth']:>10.4f} "
#               f"{r['height_above_ground']:>8.4f}  "
#               f"{r['cluster_group']:>10}  {r['group_name']}")