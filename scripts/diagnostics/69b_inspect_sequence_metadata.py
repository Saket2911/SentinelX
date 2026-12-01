"""Inspect the V3 sequence metadata files.

Reports, per partition: row count, target row range, contiguous segments,
label distribution and the first/last target rows. Read-only.

Usage:
    python scripts/diagnostics/69b_inspect_sequence_metadata.py
    python scripts/diagnostics/69b_inspect_sequence_metadata.py --datasets-dir path
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASETS_DIR = PROJECT_ROOT / "Datasets"

PARTITIONS = ("train", "validation", "test")

# Columns every V3 metadata file carries.
REQUIRED_COLUMNS = [
    "Target State Row",
    "Target Timestamp",
    "Target CaptureDay",
    "Target Label",
    "Segment ID",
]

# Written by scripts/pipeline/68_generate_lstm_sequences_v3.py; the
# arrays produced before that script was tracked omit it.
OPTIONAL_COLUMNS = ["Sample Index"]


def inspect(datasets_dir: Path, partition: str) -> None:
    path = datasets_dir / f"sentinelx_{partition}_metadata_seq10_v3.csv"

    print(f"\n--- {partition.upper()} ---")

    if not path.is_file():
        print(f"Metadata missing: {path}")
        return

    frame = pd.read_csv(path)

    print(f"File: {path}")
    print(f"Rows: {len(frame):,}")
    print(f"Columns: {list(frame.columns)}")

    missing = [name for name in REQUIRED_COLUMNS if name not in frame.columns]

    if missing:
        print(f"ERROR: missing required columns: {missing}")
        return

    absent_optional = [
        name for name in OPTIONAL_COLUMNS if name not in frame.columns
    ]

    if absent_optional:
        print(f"Optional columns absent: {absent_optional}")

    if len(frame) == 0:
        print("Metadata is empty.")
        return

    targets = frame["Target State Row"].to_numpy()
    segments = frame.groupby("Segment ID", sort=False)

    print(
        "Target State Row range: "
        f"{int(targets.min()):,} .. {int(targets.max()):,}"
    )
    if "Sample Index" in frame.columns:
        print(
            f"First sequence: Sample Index "
            f"{int(frame['Sample Index'].iloc[0]):,}"
        )
        print(
            f"Last sequence:  Sample Index "
            f"{int(frame['Sample Index'].iloc[-1]):,}"
        )
    print(f"Segments represented: {len(segments):,}")

    non_contiguous = 0

    for _, group in segments:
        rows = group["Target State Row"].to_numpy()
        if len(rows) != rows[-1] - rows[0] + 1:
            non_contiguous += 1

    print(f"Non-contiguous segment target runs: {non_contiguous}")

    print("\nFirst target rows:")
    print(frame.head(3).to_string(index=False))

    print("\nLast target rows:")
    print(frame.tail(2).to_string(index=False))

    print("\nTarget label distribution:")
    counts = frame["Target Label"].value_counts()
    for label, count in counts.items():
        share = count / len(frame) * 100
        print(f"  {label}: {count:,} ({share:.2f}%)")

    print("\nCaptures covered:", sorted(frame["Target CaptureDay"].unique()))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect V3 sequence metadata."
    )
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=DEFAULT_DATASETS_DIR,
    )
    parser.add_argument(
        "--partitions",
        default=",".join(PARTITIONS),
        help="Comma-separated partitions to inspect.",
    )

    args = parser.parse_args()

    requested = [
        name.strip() for name in args.partitions.split(",") if name.strip()
    ]

    for partition in requested:
        inspect(args.datasets_dir.resolve(), partition)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
