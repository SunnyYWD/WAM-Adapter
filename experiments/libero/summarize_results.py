#!/usr/bin/env python
"""Summarize LIBERO evaluation results across multiple tasks and GPUs.

Usage:
    python experiments/libero/summarize_results.py --results_dir results/libero/eval_001
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize LIBERO eval results")
    parser.add_argument("--results_dir", required=True, help="Directory containing *results.json files")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.is_dir():
        print(f"ERROR: {results_dir} is not a directory")
        sys.exit(1)

    # Collect all result files
    result_files = list(results_dir.rglob("gpu*_task*_results.json"))
    if not result_files:
        print(f"No result files found under {results_dir}")
        sys.exit(1)

    # Parse
    suite_results: dict[str, list[dict]] = defaultdict(list)
    for rf in sorted(result_files):
        data = json.loads(rf.read_text())
        suite_results[data["task_suite"]].append(data)

    # Summarise
    print(f"\n{'='*70}")
    print(f"LIBERO Evaluation Summary")
    print(f"Results directory: {results_dir}")
    print(f"Result files: {len(result_files)}")
    print(f"{'='*70}\n")

    grand_successes = 0
    grand_total = 0

    for suite_name in sorted(suite_results):
        tasks = sorted(suite_results[suite_name], key=lambda x: x["task_id"])
        print(f"{'─'*50}")
        print(f"  {suite_name}")
        print(f"{'─'*50}")
        suite_successes = 0
        suite_total = 0

        for t in tasks:
            s = t["successes"]
            n = t["total_episodes"]
            pct = 100.0 * s / n
            bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
            print(f"    task {t['task_id']:2d}  {bar}  {s:2d}/{n:2d}  ({pct:5.1f}%)  [{t['duration']:.0f}s]  {t['task_description'][:60]}")
            suite_successes += s
            suite_total += n

        suite_pct = 100.0 * suite_successes / suite_total
        print(f"    {'─'*40}")
        print(f"    SUITE TOTAL:  {suite_successes}/{suite_total}  ({suite_pct:.1f}%)\n")
        grand_successes += suite_successes
        grand_total += suite_total

    grand_pct = 100.0 * grand_successes / grand_total if grand_total > 0 else 0.0
    print(f"{'='*50}")
    print(f"  OVERALL:  {grand_successes}/{grand_total}  ({grand_pct:.1f}%)")
    print(f"{'='*50}\n")

    # Save summary JSON
    summary = {
        "results_dir": str(results_dir),
        "total_files": len(result_files),
        "per_suite": {
            suite: {
                "successes": sum(t["successes"] for t in tasks),
                "total": sum(t["total_episodes"] for t in tasks),
                "rate": round(100.0 * sum(t["successes"] for t in tasks) / sum(t["total_episodes"] for t in tasks), 1),
            }
            for suite, tasks in suite_results.items()
        },
        "overall": {
            "successes": grand_successes,
            "total": grand_total,
            "rate": round(grand_pct, 1),
        },
    }
    summary_path = results_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Summary saved to {summary_path}")

    # Save CSV
    csv_path = results_dir / "task_success_rates.csv"
    with csv_path.open("w") as f:
        f.write("suite,task_id,successes,total,rate,duration,description\n")
        for suite_name in sorted(suite_results):
            for t in sorted(suite_results[suite_name], key=lambda x: x["task_id"]):
                f.write(
                    f"{t['task_suite']},{t['task_id']},"
                    f"{t['successes']},{t['total_episodes']},"
                    f"{100.0*t['successes']/t['total_episodes']:.1f},"
                    f"{t['duration']:.0f},"
                    f"\"{t['task_description'][:80]}\"\n"
                )
    print(f"CSV saved to {csv_path}")


if __name__ == "__main__":
    main()
