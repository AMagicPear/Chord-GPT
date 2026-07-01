"""Fetch the Hooktheory sheetsage corpus and run a sanity check.

Hooktheory's data is freely available from Chris Donahue's sheetsage
repository. We do not bundle it in this repo (it's >100 MB). This script
either downloads it once into ./data/ or extracts it from a local tarball
the user already has on disk.

Usage:
    python scripts/prepare_dataset.py
    python scripts/prepare_dataset.py --from-tarball /path/to/HookTheory.tar.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

DATA_DIR = Path("data")
DATA_FILE = DATA_DIR / "Hooktheory.json.gz"
# Public mirror published by Chris Donahue / Hooktheory under the sheetsage
# project — same file the original code consumed.
SOURCE_URL = (
    "https://raw.githubusercontent.com/chrisdonahue/sheetsage/master/"
    "data/abc/Hooktheory.json.gz"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage Hooktheory.json.gz into ./data/")
    p.add_argument(
        "--from-tarball",
        type=Path,
        default=None,
        help="Path to a local HookTheory*.tar.gz that contains Hooktheory.json.gz",
    )
    return p.parse_args()


def from_tarball(tarball: Path) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[prepare] extracting Hooktheory.json.gz from {tarball}")
    with tarfile.open(tarball, "r:gz") as tar:
        # Find the inner member — common layouts include
        # HookTheory/Hooktheory.json.gz or just Hooktheory.json.gz.
        members = [m for m in tar.getmembers() if m.name.endswith("Hooktheory.json.gz")]
        if not members:
            raise FileNotFoundError(
                f"Hooktheory.json.gz not found inside {tarball}"
            )
        member = members[0]
        with tar.extractfile(member) as src, DATA_FILE.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    print(f"[prepare] saved to {DATA_FILE} ({DATA_FILE.stat().st_size:,} bytes)")


def download() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DATA_FILE.exists():
        print(f"[prepare] {DATA_FILE} already exists ({DATA_FILE.stat().st_size:,} bytes)")
        return

    print(f"[prepare] downloading {SOURCE_URL}")
    with urllib.request.urlopen(SOURCE_URL) as resp, DATA_FILE.open("wb") as out:
        shutil.copyfileobj(resp, out)
    print(f"[prepare] saved to {DATA_FILE} ({DATA_FILE.stat().st_size:,} bytes)")


def report_splits() -> dict[str, int]:
    counts: dict[str, int] = {}
    with gzip.open(DATA_FILE, "rt") as fh:
        data = json.load(fh)
    for payload in data.values():
        split = payload.get("split", "UNKNOWN")
        counts[split] = counts.get(split, 0) + 1
    print("[prepare] split distribution:")
    for split, count in sorted(counts.items()):
        print(f"  {split:<10} {count:>5} songs")
    return counts


def main() -> int:
    args = parse_args()
    try:
        if args.from_tarball is not None:
            from_tarball(args.from_tarball)
        else:
            download()
    except Exception as exc:  # network or permission failure
        print(f"[prepare] failed: {exc}", file=sys.stderr)
        print(
            "[prepare] either retry with internet access, or pass "
            "--from-tarball /path/to/HookTheory.tar.gz",
            file=sys.stderr,
        )
        return 1

    report_splits()
    print("[prepare] ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())