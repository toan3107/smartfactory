"""Train a TRIFOR ensemble on the provided CSV dataset."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import load_csv, load_station_config
from src.runtime import configure, load_config
from src.training import TRIFOREnsemble


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("data/TRIFOR_Bosch52_processed.csv")
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/trifor.json")
    parser.add_argument(
        "--station-config", type=Path, default=ROOT / "configs/bosch_52stations.json"
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/trifor_s42"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=positive)
    parser.add_argument("--members", type=positive)
    parser.add_argument("--limit-scenarios", type=positive)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(
            "Output directory must be absent or empty; choose a fresh output path"
        )
    config = load_config(args.config)
    for name in ("seed", "epochs", "members"):
        if getattr(args, name) is not None:
            config["training"][name] = getattr(args, name)
    device = configure(
        config["training"]["seed"], args.device, config["training"]["threads"]
    )
    stations = load_station_config(args.station_config)
    train = load_csv(args.data, "train", stations, limit_scenarios=args.limit_scenarios)
    checkpoint = load_csv(
        args.data, "checkpoint", stations, limit_scenarios=args.limit_scenarios
    )
    print(
        f"Training: {len(train['truth'])} scenario/views; checkpoint: {len(checkpoint['truth'])}; device: {device}",
        flush=True,
    )
    model = TRIFOREnsemble(stations["trans"], config, device)
    model.fit(train, checkpoint, args.output)
    model.save(args.output)
    with args.data.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = dict(
        seed=config["training"]["seed"],
        device=device,
        data_sha256=digest,
        limit_scenarios=args.limit_scenarios,
        config=config,
    )
    (args.output / "run.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Saved TRIFOR ensemble: {args.output.resolve()}")


if __name__ == "__main__":
    main()
