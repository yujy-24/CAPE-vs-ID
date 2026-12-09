"""Compute CAPE lambda from completed, no-update C-line calibration logs."""

import argparse
import json
from pathlib import Path
import re
from statistics import mean


PATTERN = re.compile(r"\[aux-calibration\] arm=(id|cape) microstep=(\d+) loss_aux=([0-9.eE+-]+)")


def read(path: Path, arm: str) -> list[float]:
    status = (path / "status.txt").read_text()
    if "mode=calibrate" not in status or f"arm={arm}" not in status or "exit_code=0" not in status:
        raise ValueError(f"Calibration did not finish successfully: {path}")
    values = [float(m[3]) for m in map(PATTERN.search, (path / "launcher.log").open()) if m and m[1] == arm]
    if len(values) != 50:
        raise ValueError(f"Expected 50 {arm} measurements, found {len(values)} in {path}")
    return values


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("id_run", type=Path)
    p.add_argument("cape_run", type=Path)
    args = p.parse_args()
    id_mean = mean(read(args.id_run, "id"))
    cape_mean = mean(read(args.cape_run, "cape"))
    if cape_mean <= 0:
        raise ValueError("CAPE mean loss must be positive")
    print(json.dumps({
        "id_mean_loss": id_mean,
        "cape_mean_loss": cape_mean,
        "lambda_id": 0.05,
        "lambda_cape": 0.05 * id_mean / cape_mean,
        "id_run": str(args.id_run),
        "cape_run": str(args.cape_run),
    }, indent=2))


if __name__ == "__main__":
    main()
