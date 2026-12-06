"""Verify a completed four-suite LIBERO run from episode-level records."""

import argparse
from collections import Counter
import json
from pathlib import Path


SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def verify(root: Path) -> dict:
    status = (root / "run_status.txt").read_text(encoding="utf-8")
    if "mode=full" not in status or "exit_code=0" not in status:
        raise ValueError(f"Full evaluation did not finish successfully: {status!r}")
    summary = (root / "summary.txt").read_text(encoding="utf-8")
    if "successful_suites: 4/4" not in summary or "worker_failures: 0" not in summary:
        raise ValueError("Summary does not report four successful suite workers")

    suites = {}
    for suite in SUITES:
        if (root / f"{suite}.status").read_text().strip() != "0":
            raise ValueError(f"{suite} did not exit successfully")
        records = [
            json.loads(line)
            for line in (root / suite / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        if len(records) != 500:
            raise ValueError(f"{suite}: expected 500 episodes, found {len(records)}")
        counts = Counter(int(row["task_id"]) for row in records)
        if counts != {task: 50 for task in range(10)}:
            raise ValueError(f"{suite}: task counts differ: {counts}")
        for task in range(10):
            indices = sorted(int(row["episode_id"]) for row in records if int(row["task_id"]) == task)
            if indices != list(range(50)):
                raise ValueError(f"{suite} task {task}: missing or repeated episode IDs")
        successes = sum(bool(row["success"]) for row in records)
        results = (root / suite / f"{suite}_eval_results.txt").read_text(encoding="utf-8")
        if f"Total episodes: 500" not in results or f"Total success: {successes}" not in results:
            raise ValueError(f"{suite}: aggregate file disagrees with episodes")
        suites[suite] = {"episodes": 500, "successes": successes, "success_rate": successes / 500}

    total = sum(value["successes"] for value in suites.values())
    expected_line = f"overall: {total}/2000 = {total / 20:.2f}%"
    if expected_line not in summary:
        raise ValueError(f"Summary disagrees with episodes: expected {expected_line}")
    return {"suites": suites, "episodes": 2000, "successes": total, "success_rate": total / 2000}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(args.eval_dir)
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
