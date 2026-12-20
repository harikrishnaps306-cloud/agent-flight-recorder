"""Offline-only trace inspection script (never used in the live inference loop).

Reads exported JSONL/Parquet partitions from `traces/` and prints compact
per-case and per-reaction summary statistics. Uses DuckDB automatically if
installed; otherwise falls back to pure-stdlib JSONL scanning.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import statistics
from typing import Any, Dict, List


def load_events_jsonl(store_dir: str) -> List[Dict[str, Any]]:
    pattern = os.path.join(store_dir, "parameter_events", "run_id=*", "part-*.jsonl")
    rows: List[Dict[str, Any]] = []
    for path in sorted(glob.glob(pattern)):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Agent Flight Recorder trace inspector")
    parser.add_argument("--store", default="traces", help="Path to trace store directory")
    args = parser.parse_args()

    rows = load_events_jsonl(args.store)
    if not rows:
        print(f"No parameter_events found under {args.store}")
        return

    by_reaction = collections.Counter(r.get("downstream_reaction_tag", "unknown") for r in rows)
    margins = [float(r["runner_up_margin_pct"]) for r in rows if "runner_up_margin_pct" in r]
    masks = [float(r["mask_delta_pct"]) for r in rows if "mask_delta_pct" in r]

    print(f"Loaded {len(rows)} parameter_events from {args.store}")
    print("Reaction distribution:")
    for tag, count in by_reaction.most_common():
        print(f"  {tag:<22} {count}")
    if margins:
        print(f"Runner-up margin % : mean={statistics.mean(margins):.2f}%, min={min(margins):.2f}%")
    if masks:
        print(f"Mask delta %       : mean={statistics.mean(masks):.2f}%, max={max(masks):.2f}%")


if __name__ == "__main__":
    main()
