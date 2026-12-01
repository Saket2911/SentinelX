"""Generate the SentinelX V3 LSTM sequence arrays.

This is the tracked V3 counterpart of the historical
``scripts/pipeline/68_generate_lstm_sequences.py`` (V1: 212 features,
``*_v1.npy`` filenames), which was deleted during the V1/V2 retirement.
It reproduces the artifacts the existing model was trained on:

    sentinelx_{partition}_X_seq10_v3.npy        (n, 10, 209) float32
    sentinelx_{partition}_y_seq10_v3.npy        (n, 209)     float32
    sentinelx_{partition}_metadata_seq10_v3.csv

Sequence semantics are identical to
``sentinelx.features.sequences.make_sequences``:

* states are grouped by ``Segment ID`` and windows never cross a segment;
* each sample is the 10 network states preceding the target state;
* ``y`` is the immediately following network state;
* the metadata target timestamp/label belong to that next state;
* ``n = sum(max(0, len(segment) - sequence_length))`` per partition.

The model therefore learns P(S(t+1) | S(t-9) .. S(t)). It is not a classifier.

Memory: the state matrix and both output arrays are memory-mapped ``.npy``
files, so no partition is ever materialised in RAM.

Usage:
    python scripts/pipeline/68_generate_lstm_sequences_v3.py
    python scripts/pipeline/68_generate_lstm_sequences_v3.py \
        --output-dir scratch/v3_sequences --partitions test
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASETS_DIR = PROJECT_ROOT / "Datasets"

SEQUENCE_LENGTH = 10
EXPECTED_FEATURES = 209
CHUNK_SIZE = 10_000

METADATA_COLUMNS = ("Timestamp", "CaptureDay", "Label", "Segment ID")

METADATA_FIELDS = [
    "Sample Index",
    "Target Timestamp",
    "Target CaptureDay",
    "Target Label",
    "Segment ID",
    "Target State Row",
]

# Verified against the V3 artifacts produced by the uncommitted V3 run.
PARTITIONS = {
    "train": {"rows": 199_120, "sequences": 197_389},
    "validation": {"rows": 51_303, "sequences": 50_870},
    "test": {"rows": 31_426, "sequences": 31_406},
}


# ---------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------


def load_feature_columns(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Feature contract missing: {path}")

    with path.open("r", encoding="utf-8") as handle:
        columns = json.load(handle)

    if not isinstance(columns, list):
        raise ValueError("Feature contract must contain a JSON list.")

    if not all(isinstance(name, str) and name for name in columns):
        raise ValueError("Feature contract contains invalid feature names.")

    if len(columns) != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_FEATURES} features, found {len(columns)}."
        )

    if len(set(columns)) != EXPECTED_FEATURES:
        raise ValueError("Duplicate feature names in the V3 contract.")

    return columns


def output_paths(output_dir: Path, partition: str) -> dict[str, Path]:
    return {
        "X": output_dir / f"sentinelx_{partition}_X_seq10_v3.npy",
        "y": output_dir / f"sentinelx_{partition}_y_seq10_v3.npy",
        "metadata": output_dir
        / f"sentinelx_{partition}_metadata_seq10_v3.csv",
    }


# ---------------------------------------------------------------
# Pass 1: preprocessed CSV -> float32 state matrix (memory-mapped)
# ---------------------------------------------------------------


def load_partition_states(
    input_path: Path,
    feature_columns: list[str],
    states_path: Path,
    expected_rows: int,
):
    """Stream one preprocessed partition into a float32 memmap.

    Returns the memmap path plus the per-row segment ids, timestamps,
    capture days and labels needed for the metadata file.
    """

    if not input_path.is_file():
        raise FileNotFoundError(f"Preprocessed partition missing: {input_path}")

    states = np.lib.format.open_memmap(
        states_path,
        mode="w+",
        dtype=np.float32,
        shape=(expected_rows, len(feature_columns)),
    )

    segment_ids = np.empty(expected_rows, dtype=np.int64)
    timestamps = np.empty(expected_rows, dtype=object)
    capture_days = np.empty(expected_rows, dtype=object)
    labels = np.empty(expected_rows, dtype=object)

    reader = pd.read_csv(
        input_path,
        chunksize=CHUNK_SIZE,
        usecols=[*METADATA_COLUMNS, *feature_columns],
    )

    row = 0
    previous_segment = None

    for chunk in reader:
        end = row + len(chunk)

        if end > expected_rows:
            raise RuntimeError(
                f"{input_path.name}: more than {expected_rows:,} rows."
            )

        values = chunk.loc[:, feature_columns]

        non_numeric = values.select_dtypes(
            exclude=[np.number]
        ).columns.tolist()

        if non_numeric:
            raise ValueError(
                f"{input_path.name}: non-numerical features: "
                f"{non_numeric[:10]}"
            )

        array = values.to_numpy(dtype=np.float32)

        if not np.isfinite(array).all():
            raise ValueError(
                f"{input_path.name}: NaN or infinite state values "
                f"between rows {row:,} and {end:,}."
            )

        states[row:end] = array

        chunk_segments = chunk["Segment ID"].to_numpy(dtype=np.int64)

        if previous_segment is not None and chunk_segments[0] != previous_segment:
            # A segment may not reappear after it has ended.
            if chunk_segments[0] < previous_segment:
                raise RuntimeError(
                    f"{input_path.name}: segment ids are not ordered."
                )

        repeated = np.flatnonzero(
            chunk_segments[1:] != chunk_segments[:-1]
        )

        if len(repeated):
            for position in repeated:
                later = chunk_segments[position + 1:]
                if (later == chunk_segments[position]).any():
                    raise RuntimeError(
                        f"{input_path.name}: segment "
                        f"{chunk_segments[position]} is not contiguous."
                    )

        segment_ids[row:end] = chunk_segments
        timestamps[row:end] = chunk["Timestamp"].astype(str).to_numpy()
        capture_days[row:end] = chunk["CaptureDay"].astype(str).to_numpy()
        labels[row:end] = chunk["Label"].astype(str).to_numpy()

        previous_segment = chunk_segments[-1]
        row = end

        if row % 50_000 < CHUNK_SIZE:
            print(f"    loaded {row:,}/{expected_rows:,} states")

    states.flush()

    if row != expected_rows:
        raise RuntimeError(
            f"{input_path.name}: expected {expected_rows:,} rows, "
            f"found {row:,}."
        )

    return states, segment_ids, timestamps, capture_days, labels


def segment_bounds(segment_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(segment_ids) == 0:
        raise ValueError("Cannot window an empty partition.")

    boundaries = np.flatnonzero(segment_ids[1:] != segment_ids[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(segment_ids)]))

    return starts, ends


# ---------------------------------------------------------------
# Pass 2 and 3: segment-safe sliding windows -> X, y, metadata
# ---------------------------------------------------------------


def build_sequences(
    partition: str,
    states: np.ndarray,
    segment_ids: np.ndarray,
    timestamps: np.ndarray,
    capture_days: np.ndarray,
    labels: np.ndarray,
    feature_count: int,
    paths: dict[str, Path],
    expected_sequences: int,
) -> None:

    starts, ends = segment_bounds(segment_ids)
    lengths = ends - starts

    sample_count = int(np.maximum(lengths - SEQUENCE_LENGTH, 0).sum())

    print(f"    segments: {len(starts):,}")
    print(f"    expected sequences: {expected_sequences:,}")
    print(f"    computed sequences: {sample_count:,}")

    if sample_count != expected_sequences:
        raise RuntimeError(
            f"{partition}: computed {sample_count:,} sequences, "
            f"expected {expected_sequences:,}."
        )

    if sample_count == 0:
        raise RuntimeError(f"{partition}: no sequences could be created.")

    X = np.lib.format.open_memmap(
        paths["X"],
        mode="w+",
        dtype=np.float32,
        shape=(sample_count, SEQUENCE_LENGTH, feature_count),
    )

    y = np.lib.format.open_memmap(
        paths["y"],
        mode="w+",
        dtype=np.float32,
        shape=(sample_count, feature_count),
    )

    metadata_parts = []
    sample = 0

    for start, end in zip(starts, ends):
        length = int(end - start)
        segment_samples = max(0, length - SEQUENCE_LENGTH)

        if segment_samples == 0:
            continue

        values = np.asarray(states[start:end], dtype=np.float32)

        # window_shape + 1 rows so the final row is the prediction target.
        windows = np.lib.stride_tricks.sliding_window_view(
            values,
            window_shape=SEQUENCE_LENGTH + 1,
            axis=0,
        )

        windows = windows.transpose(0, 2, 1)

        stop = sample + segment_samples

        X[sample:stop] = windows[:, :-1, :]
        y[sample:stop] = windows[:, -1, :]

        targets = np.arange(
            start + SEQUENCE_LENGTH, end, dtype=np.int64
        )

        if len(targets) != segment_samples:
            raise RuntimeError(
                f"{partition}: target count mismatch for segment "
                f"{segment_ids[start]}."
            )

        metadata_parts.append(
            pd.DataFrame(
                {
                    "Sample Index": np.arange(
                        sample, stop, dtype=np.int64
                    ),
                    "Target Timestamp": timestamps[targets],
                    "Target CaptureDay": capture_days[targets],
                    "Target Label": labels[targets],
                    "Segment ID": segment_ids[targets],
                    "Target State Row": targets,
                }
            )
        )

        sample = stop

    X.flush()
    y.flush()

    del X, y
    gc.collect()

    if sample != sample_count:
        raise RuntimeError(
            f"{partition}: wrote {sample:,} sequences, "
            f"expected {sample_count:,}."
        )

    metadata = pd.concat(metadata_parts, ignore_index=True)
    metadata_parts.clear()

    if list(metadata.columns) != METADATA_FIELDS:
        raise RuntimeError(f"{partition}: unexpected metadata columns.")

    if len(metadata) != sample_count:
        raise RuntimeError(
            f"{partition}: metadata has {len(metadata):,} rows, "
            f"expected {sample_count:,}."
        )

    metadata.to_csv(paths["metadata"], index=False)


# ---------------------------------------------------------------
# Verification of what was actually written to disk
# ---------------------------------------------------------------


def verify_outputs(
    partition: str,
    paths: dict[str, Path],
    expected_sequences: int,
    expected_rows: int,
    feature_count: int,
) -> None:

    X = np.load(paths["X"], mmap_mode="r")
    y = np.load(paths["y"], mmap_mode="r")

    expected_X = (expected_sequences, SEQUENCE_LENGTH, feature_count)
    expected_y = (expected_sequences, feature_count)

    if X.shape != expected_X:
        raise RuntimeError(f"{partition}: X shape {X.shape} != {expected_X}")
    if y.shape != expected_y:
        raise RuntimeError(f"{partition}: y shape {y.shape} != {expected_y}")
    if X.dtype != np.float32 or y.dtype != np.float32:
        raise RuntimeError(f"{partition}: arrays are not float32.")

    for name, array in (("X", X), ("y", y)):
        for start in range(0, len(array), 50_000):
            block = np.asarray(array[start:start + 50_000])
            if not np.isfinite(block).all():
                raise RuntimeError(
                    f"{partition}: non-finite values in {name} "
                    f"near sample {start:,}."
                )

    metadata = pd.read_csv(paths["metadata"])

    if list(metadata.columns) != METADATA_FIELDS:
        raise RuntimeError(f"{partition}: metadata header mismatch.")

    if len(metadata) != expected_sequences:
        raise RuntimeError(
            f"{partition}: metadata rows {len(metadata):,} != "
            f"{expected_sequences:,}"
        )

    targets = metadata["Target State Row"].to_numpy()

    if targets[0] != SEQUENCE_LENGTH:
        raise RuntimeError(
            f"{partition}: first target row {targets[0]} != "
            f"{SEQUENCE_LENGTH}"
        )

    if targets[-1] != expected_rows - 1:
        raise RuntimeError(
            f"{partition}: last target row {targets[-1]} != "
            f"{expected_rows - 1}"
        )

    if not np.all(np.diff(targets) >= 1):
        raise RuntimeError(f"{partition}: target rows are not increasing.")

    del X, y
    gc.collect()

    print(f"    verified: X{X.shape if False else expected_X} "
          f"y{expected_y} metadata {len(metadata):,} rows")


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------


def generate_partition(
    partition: str,
    datasets_dir: Path,
    output_dir: Path,
    feature_columns: list[str],
) -> None:

    config = PARTITIONS[partition]
    expected_rows = config["rows"]
    expected_sequences = config["sequences"]

    input_path = (
        datasets_dir / f"sentinelx_expanded_{partition}_preprocessed_v3.csv"
    )

    paths = output_paths(output_dir, partition)

    existing = [path for path in paths.values() if path.exists()]

    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing output:\n"
            + "\n".join(str(path) for path in existing)
            + "\nChoose a different --output-dir or move the files aside."
        )

    states_path = (
        output_dir / f".states_tmp_{partition}_v3.npy"
    )

    if states_path.exists():
        raise FileExistsError(f"Temporary state file exists: {states_path}")

    print("=" * 70)
    print(f"PARTITION: {partition.upper()}")
    print("=" * 70)
    print(f"    input: {input_path}")

    try:
        print("  Pass 1: preprocessed CSV -> network state matrix")
        states, segment_ids, timestamps, capture_days, labels = (
            load_partition_states(
                input_path,
                feature_columns,
                states_path,
                expected_rows,
            )
        )

        print("  Pass 2/3: segment-safe sliding windows")
        build_sequences(
            partition,
            states,
            segment_ids,
            timestamps,
            capture_days,
            labels,
            len(feature_columns),
            paths,
            expected_sequences,
        )

        del states
        gc.collect()

    finally:
        try:
            states_path.unlink()
        except FileNotFoundError:
            pass

    print("  Verify: checking written artifacts")
    verify_outputs(
        partition,
        paths,
        expected_sequences,
        expected_rows,
        len(feature_columns),
    )

    for key, path in paths.items():
        print(f"    {key}: {path} ({path.stat().st_size / 1024 ** 2:.1f} MB)")

    print()


def main(argv: list[str] | None = None) -> int:

    parser = argparse.ArgumentParser(
        description=(
            "Generate the V3 LSTM sequence arrays from preprocessed "
            "SentinelX network states."
        )
    )
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=DEFAULT_DATASETS_DIR,
        help="Directory holding the preprocessed CSVs and feature contract.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for the generated arrays (default: the datasets "
            "directory). Existing outputs are never overwritten."
        ),
    )
    parser.add_argument(
        "--partitions",
        default="train,validation,test",
        help="Comma-separated partitions to generate.",
    )

    args = parser.parse_args(argv)

    datasets_dir = args.datasets_dir.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else datasets_dir
    )

    requested = [
        name.strip() for name in args.partitions.split(",") if name.strip()
    ]

    unknown = [name for name in requested if name not in PARTITIONS]

    if unknown or not requested:
        parser.error(
            f"unknown partition(s): {unknown or requested}; "
            f"choose from {sorted(PARTITIONS)}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    feature_columns = load_feature_columns(
        datasets_dir / "sentinelx_model_features_v3.json"
    )

    print("SENTINELX V3 SEQUENCE GENERATION")
    print(f"Sequences: {len(feature_columns)} features, "
          f"length {SEQUENCE_LENGTH}, float32")
    print(f"Datasets: {datasets_dir}")
    print(f"Output:   {output_dir}")
    print()

    for partition in requested:
        generate_partition(
            partition,
            datasets_dir,
            output_dir,
            feature_columns,
        )

    print("=" * 70)
    print("SEQUENCE GENERATION COMPLETE")
    print("=" * 70)

    for partition in requested:
        print(
            f"  {partition}: {PARTITIONS[partition]['sequences']:,} "
            f"sequences"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
