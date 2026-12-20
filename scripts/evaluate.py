"""Evaluate a saved TRIFOR ensemble; optionally write metric/action CSV files."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.dataset import load_csv, load_station_config
from src.metrics import evaluate
from src.runtime import configure
from src.training import TRIFOREnsemble


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("data/TRIFOR_Bosch52_processed.csv")
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--station-config", type=Path, default=ROOT / "configs/bosch_52stations.json"
    )
    parser.add_argument(
        "--split", choices=["checkpoint", "development", "test"], default="test"
    )
    parser.add_argument("--mismatch", type=float, choices=[0.15, 0.30, 0.45])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--limit-scenarios", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory must be absent or empty")
    device = configure(42, args.device)
    station_config = load_station_config(args.station_config)
    model = TRIFOREnsemble.load(args.model, device)
    np.testing.assert_array_equal(model.adjacency, np.asarray(station_config["trans"]))
    dataset = load_csv(
        args.data, args.split, station_config, args.mismatch, args.limit_scenarios
    )
    prediction = model.predict(dict(seq=dataset["seq"], bank=dataset["bank"]))
    rows = []
    selections = []
    for mismatch in np.unique(dataset["mismatch_level"]):
        mask = np.isclose(dataset["mismatch_level"], mismatch)
        metrics, choice, regret = evaluate(dataset["truth"][mask], prediction[mask])
        rows.append(
            dict(split=args.split, mismatch_level=round(float(mismatch), 2), **metrics)
        )
        for local, index in enumerate(np.flatnonzero(mask)):
            action = int(choice[local])
            selections.append(
                dict(
                    scenario_id=int(dataset["scenario_id"][index]),
                    twin_view_id=int(dataset["view_id"][index]),
                    mismatch_level=round(float(mismatch), 2),
                    action_id=action,
                    action_type=int(dataset["actions"][index, action, 0]),
                    target_station_index=int(dataset["actions"][index, action, 1]),
                    reference_utility=float(dataset["truth"][index, action]),
                    regret=float(regret[local]),
                )
            )
    mean = {
        key: float(np.mean([row[key] for row in rows]))
        for key in ("R", "S", "A", "mean_rank", "P")
    }
    print(json.dumps(dict(per_mismatch=rows, equal_mismatch_mean=mean), indent=2))
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, records in (
            ("metrics.csv", rows),
            ("selected_actions.csv", selections),
        ):
            with (args.output / name).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)


if __name__ == "__main__":
    main()
