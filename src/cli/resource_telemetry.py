"""Summarize memory, swap and GPU measurements recorded during an experiment."""

from __future__ import annotations

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from typing import Any


NUMERIC_FIELDS = (
    "memory_used_mib",
    "memory_available_mib",
    "swap_used_mib",
    "gpu_memory_used_mib",
    "gpu_utilization_pct",
)


def _finite_values(rows: list[dict[str, str]], field: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        raw = str(row.get(field, "")).strip()
        if not raw:
            continue
        value = float(raw)
        if isfinite(value):
            values.append(value)
    return values


def summarize_resource_samples(path: str | Path) -> dict[str, Any]:
    """Return peak and boundary statistics for a resource-sample CSV."""
    input_path = Path(path)
    with input_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Resource telemetry contains no samples: {input_path}")

    missing = sorted(set(("timestamp", *NUMERIC_FIELDS)).difference(rows[0]))
    if missing:
        raise ValueError(f"Resource telemetry is missing columns: {missing}")

    values = {field: _finite_values(rows, field) for field in NUMERIC_FIELDS}
    memory_used = values["memory_used_mib"]
    memory_available = values["memory_available_mib"]
    swap_used = values["swap_used_mib"]
    gpu_memory = values["gpu_memory_used_mib"]
    gpu_utilization = values["gpu_utilization_pct"]
    initial_swap = swap_used[0] if swap_used else None
    peak_swap = max(swap_used) if swap_used else None

    return {
        "status": "recorded",
        "sample_count": len(rows),
        "start_timestamp": rows[0]["timestamp"],
        "end_timestamp": rows[-1]["timestamp"],
        "peak_memory_used_mib": max(memory_used) if memory_used else None,
        "minimum_memory_available_mib": min(memory_available) if memory_available else None,
        "initial_swap_used_mib": initial_swap,
        "peak_swap_used_mib": peak_swap,
        "peak_swap_growth_mib": (
            max(0.0, peak_swap - initial_swap)
            if peak_swap is not None and initial_swap is not None
            else None
        ),
        "peak_gpu_memory_used_mib": max(gpu_memory) if gpu_memory else None,
        "peak_gpu_utilization_pct": max(gpu_utilization) if gpu_utilization else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize experiment resource usage")
    parser.add_argument("--input", required=True, help="Resource sample CSV")
    parser.add_argument("--output", required=True, help="Summary JSON path")
    args = parser.parse_args()

    summary = summarize_resource_samples(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
