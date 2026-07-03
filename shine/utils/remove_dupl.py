#!/usr/bin/env python3
"""
remove_duplicates_by_name.py

Delete from --src only those files whose *filename* also exists in --ref.
Comparison is by filename only (Path.name), not by file contents.

Usage:
  python remove_duplicates_by_name.py --src folderA --ref folderB --dry-run
  python remove_duplicates_by_name.py --src folderA --ref folderB --delete

Options:
  --recursive   include subfolders in both src and ref
  --ext .xyz    only consider files with this extension (default: .xyz)
"""

import argparse
from pathlib import Path
from typing import Iterable, List, Tuple


def iter_files(folder: Path, recursive: bool, ext: str) -> Iterable[Path]:
    ext = ext.lower()
    if recursive:
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix.lower() == ext:
                yield p
    else:
        for p in folder.iterdir():
            if p.is_file() and p.suffix.lower() == ext:
                yield p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Folder to delete duplicates from (A).")
    ap.add_argument("--ref", required=True, help="Folder to compare against (B).")
    ap.add_argument("--ext", default=".xyz", help="File extension to consider (default: .xyz).")
    ap.add_argument("--recursive", action="store_true", help="Recurse into subfolders.")
    ap.add_argument("--dry-run", action="store_true", help="Print what would be deleted.")
    ap.add_argument("--delete", action="store_true", help="Actually delete.")
    args = ap.parse_args()

    src = Path(args.src).resolve()
    ref = Path(args.ref).resolve()
    if not src.is_dir():
        raise SystemExit(f"[ERROR] --src is not a directory: {src}")
    if not ref.is_dir():
        raise SystemExit(f"[ERROR] --ref is not a directory: {ref}")
    if not (args.dry_run or args.delete):
        raise SystemExit("[ERROR] Choose one: --dry-run or --delete")
    if not args.ext.startswith("."):
        args.ext = "." + args.ext

    # Collect reference filenames
    ref_files = list(iter_files(ref, args.recursive, args.ext))
    ref_names = {p.name for p in ref_files}

    # Find src files whose names exist in ref
    matches: List[Tuple[Path, str]] = []
    src_files = list(iter_files(src, args.recursive, args.ext))
    for p in src_files:
        if p.name in ref_names:
            matches.append((p, p.name))

    print(f"[INFO] Reference files scanned : {len(ref_files)}")
    print(f"[INFO] Source files scanned    : {len(src_files)}")
    print(f"[INFO] Duplicate filenames     : {len(matches)}")
    if not matches:
        print("[OK] No duplicates found by filename.")
        return

    print(f"[OK] Duplicates (by filename) found: {len(matches)}")
    for p, name in matches[:100]:
        print(f"  DUP: {p}")
    if len(matches) > 100:
        print(f"  ... and {len(matches) - 100} more")

    if args.dry_run:
        print("[DRY-RUN] Nothing deleted.")
        return

    deleted = 0
    for p, _ in matches:
        try:
            p.unlink()
            deleted += 1
        except Exception as e:
            print(f"[WARN] Failed to delete {p}: {e}")

    print(f"[OK] Deleted {deleted}/{len(matches)} files from src.")


if __name__ == "__main__":
    main()

