"""Remove only auxiliary predictor-head weights for official policy serving."""

import argparse
from pathlib import Path
import torch


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit(f"Output already exists: {args.output}")
    payload = torch.load(args.source, map_location="cpu", weights_only=False, mmap=True)
    predictor = payload["predictor"]
    aux_keys = [k for k in predictor if k.startswith("aux_head.")]
    if not aux_keys:
        raise SystemExit("No aux_head.* keys found; control checkpoint needs no export")
    payload["predictor"] = {k: v for k, v in predictor.items() if k not in aux_keys}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(args.output)
    print(f"EXPORTED {args.output} removed_aux_keys={len(aux_keys)} source_step={payload.get('step')}")


if __name__ == "__main__":
    main()
