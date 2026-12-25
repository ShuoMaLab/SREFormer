"""Unified evaluation entry for SREFormer."""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def infer_dataset(config: str | None, dataset: str | None) -> str:
    if dataset:
        return dataset.lower()
    if config:
        name = Path(config).stem.lower()
        if "msd_brain" in name.replace("-", "_"):
            return "msd_brain"
        if "acdc" in name:
            return "acdc"
        if "synapse" in name:
            return "synapse"
    return "synapse"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SREFormer")
    parser.add_argument("--dataset", choices=["msd_brain", "synapse", "acdc"], default=None)
    parser.add_argument("--config", default=None)
    args, extra = parser.parse_known_args()

    dataset = infer_dataset(args.config, args.dataset)
    if dataset == "msd_brain":
        print("MSD-Brain standalone evaluation will be released with the cleaned checkpoint package.")
        return

    target = ROOT / "src" / "synapse" / "validate_ours_synapse8_best.py"
    sys.argv = [str(target), *extra]
    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()
