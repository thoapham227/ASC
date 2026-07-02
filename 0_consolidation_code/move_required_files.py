import argparse
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

PID_RE = re.compile(r"(\d{10})")
TAG_RE = re.compile(
    r"img_(?P<side>122_0|122_90|152_0|152_90|245_0)_\d{10}_(?P<suffix>box_coord|depth_raw)\.csv$",
    re.IGNORECASE,
)

REQUIRED = {
    "152_0_box_coord",   # Side1 detections
    "152_90_box_coord",  # Side2 detections
    "122_0_box_coord",   # Side3 detections
    "122_90_box_coord",  # Side4 detections
    "245_0_box_coord",   # ceiling detections
    "245_0_depth_raw",   # ceiling depth grid
}

DEFAULT_SOURCE = Path(
    r"C:\Users\sesa655336\Downloads\OneDrive_2026-05-13\images for kate consolidation\to_move"
)
DEFAULT_DEST = Path(r"C:\Users\sesa655336\PycharmProjects\ASC\0_consolidation_code\notwork")


@dataclass
class CopyStats:
    total_ids: int = 0
    complete_ids: int = 0
    incomplete_ids: int = 0
    copied_files: int = 0
    skipped_existing: int = 0


def collect_required_files(source: Path):
    """Return mapping: pid -> tag -> source file path for required CSV files only."""
    pid_to_tag_files = defaultdict(dict)

    for p in source.rglob("*"):
        if not p.is_file():
            continue
        m_pid = PID_RE.search(p.name)
        m_tag = TAG_RE.search(p.name)
        if not m_pid or not m_tag:
            continue

        pid = m_pid.group(1)
        tag = f"{m_tag.group('side')}_{m_tag.group('suffix').lower()}"
        if tag not in REQUIRED:
            continue

        # If duplicate tag files appear for the same pid, keep first and warn later.
        pid_to_tag_files[pid].setdefault(tag, p)

    return pid_to_tag_files


def copy_complete_pallet_files(source: Path, dest: Path, dry_run: bool, overwrite: bool):
    pid_to_tag_files = collect_required_files(source)
    stats = CopyStats(total_ids=len(pid_to_tag_files))

    if not dry_run:
        dest.mkdir(parents=True, exist_ok=True)

    for pid, tag_files in sorted(pid_to_tag_files.items()):
        missing = sorted(REQUIRED - set(tag_files.keys()))
        if missing:
            stats.incomplete_ids += 1
            print(f"SKIP {pid}: missing {missing}")
            continue

        stats.complete_ids += 1
        print(f"PID {pid}: copying {len(tag_files)} files")

        for tag in sorted(REQUIRED):
            src = tag_files[tag]
            dst = dest / src.name

            if dst.exists() and not overwrite:
                stats.skipped_existing += 1
                print(f"  EXISTS (skip): {dst}")
                continue

            if dry_run:
                print(f"  DRY-RUN copy: {src} -> {dst}")
                stats.copied_files += 1
            else:
                shutil.copy2(str(src), str(dst))
                stats.copied_files += 1
                print(f"  copied: {src.name}")

    return stats


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Copy required pallet CSVs (the 6 REQUIRED tags) from source folder to destination. "
            "Only complete pallet IDs are copied."
        )
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help=f"Source folder (default: {DEFAULT_SOURCE})")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help=f"Destination folder (default: {DEFAULT_DEST})")
    parser.add_argument("--dry-run", action="store_true", help="Preview copies without changing files")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite destination files if they already exist")
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.source.exists():
        raise FileNotFoundError(f"Source folder does not exist: {args.source}")

    stats = copy_complete_pallet_files(
        source=args.source,
        dest=args.dest,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
    )

    print("\nSummary")
    print(f"- pallet IDs found: {stats.total_ids}")
    print(f"- complete IDs copied: {stats.complete_ids}")
    print(f"- incomplete IDs skipped: {stats.incomplete_ids}")
    print(f"- files copied: {stats.copied_files}")
    print(f"- existing files skipped: {stats.skipped_existing}")


if __name__ == "__main__":
    main()

