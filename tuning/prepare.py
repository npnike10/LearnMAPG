"""Render one reviewable W&B sweep. This module never contacts W&B."""

import argparse
from pathlib import Path

import yaml

from .config import HERE, build, canonical, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("algorithm")
    parser.add_argument("family")
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--seeds", type=int, nargs=2, required=True)
    parser.add_argument("--count", type=int, choices=(10, 15))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--machine", choices=list(load(HERE / "machines.yaml")))
    mode.add_argument("--distributed", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    spec, _ = build(args.algorithm, args.family, args.horizon, args.seeds,
                    count=args.count, machine=args.machine)
    path = args.output or HERE / "sweeps" / (spec["name"] + ".yaml")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and canonical(load(path)) != canonical(spec):
        parser.error(f"{path} already exists with different settings. Choose another --output.")
    path.write_text(yaml.safe_dump(spec, sort_keys=False))
    print(f"Prepared {path}. Inspect it before running python -m tuning.verify {path}")


if __name__ == "__main__":
    main()
