"""Read grouped action observations and labels from the released CSV."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_NAMES = (
    "cycle_time_div20",
    "failure_prob_times100",
    "degradation_rate_times20",
    "queue_div50",
    "degradation",
    "elapsed_maintenance_div500",
    "downtime_div4",
    "horizon_temperature_mean_div40",
    "horizon_temperature_max_div40",
    "action_maintain",
    "action_slow",
    "action_speed_up",
)
SPLITS = ("train", "checkpoint", "development", "test")
KEYS = ["twin_view_id", "mismatch_level", "scenario_id", "action_id"]


def feature_columns(stations):
    return [
        f"{station}__{feature}" for station in stations for feature in FEATURE_NAMES
    ]


def load_csv(path, split, station_config, mismatch=None, limit_scenarios=None):
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    if limit_scenarios is not None and limit_scenarios < 1:
        raise ValueError("limit_scenarios must be positive")
    stations = station_config["stations"]
    features = feature_columns(stations)
    scalars = ["reference_utility", "utility_se", "advantage_se", "contrast_se"]
    bank_columns = [f"twin_rep_{i:02d}" for i in range(1, 10)]
    pair_columns = [f"pair_se_vs_action_{i}" for i in range(5)]
    required = [
        "split",
        *KEYS,
        "target_station_index",
        "twin_replication_count",
        *features,
        *scalars,
        *bank_columns,
        *pair_columns,
    ]
    header = pd.read_csv(path, nrows=0)
    missing = set(required) - set(header.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")
    numeric = {
        name: np.float32 for name in features + scalars + bank_columns + pair_columns
    }
    parts = []
    for chunk in pd.read_csv(
        path,
        usecols=required,
        dtype=numeric,
        chunksize=10000,
        float_precision="round_trip",
    ):
        mask = chunk["split"].eq(split)
        if mismatch is not None:
            mask &= np.isclose(chunk.mismatch_level, float(mismatch))
        selected = chunk.loc[mask]
        if len(selected):
            parts.append(selected)
    if not parts:
        raise ValueError(f"No records for split={split}, mismatch={mismatch}")
    frame = pd.concat(parts, ignore_index=True)
    ids = np.sort(frame.scenario_id.unique())
    if limit_scenarios is not None:
        ids = ids[:limit_scenarios]
        frame = frame.loc[frame.scenario_id.isin(ids)]
    frame = frame.sort_values(KEYS, kind="stable").reset_index(drop=True)
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate scenario/view/action records")
    if len(frame) % 5:
        raise ValueError("Every scenario/view must contain five actions")
    count = len(frame) // 5
    np.testing.assert_array_equal(
        frame.action_id.to_numpy(), np.tile(np.arange(5), count)
    )
    groups = (
        frame[["scenario_id", "twin_view_id", "mismatch_level"]]
        .to_numpy()
        .reshape(count, 5, 3)
    )
    if not np.all(groups == groups[:, :1, :]):
        raise ValueError("Incomplete or mixed action groups")
    counts = frame.twin_replication_count.unique()
    if len(counts) != 1 or int(counts[0]) not in (1, 9):
        raise ValueError(
            "A loaded split must have a consistent twin-bank count (1 or 9)"
        )
    nrep = int(counts[0])
    values = frame[features].to_numpy(dtype=np.float32, copy=True)
    truth = frame.reference_utility.to_numpy(dtype=np.float32, copy=True).reshape(
        count, 5
    )
    bank = (
        frame[bank_columns[:nrep]]
        .to_numpy(dtype=np.float32, copy=True)
        .reshape(count, 5, nrep)
        .transpose(0, 2, 1)
        .copy()
    )
    if (
        not np.isfinite(values).all()
        or not np.isfinite(truth).all()
        or not np.isfinite(bank).all()
    ):
        raise ValueError(
            "Non-finite station features, labels, or available twin observations"
        )
    seq = values.reshape(count, 5, 1, len(stations), 12)
    station_indices = frame.target_station_index.to_numpy(dtype=np.int16).reshape(
        count, 5
    )
    if not np.all((station_indices >= -1) & (station_indices < len(stations))):
        raise ValueError("Invalid target station index")
    indicators = seq[:, :, -1, :, 9:12]
    if not np.isin(indicators, (0, 1)).all():
        raise ValueError("Action indicators must be binary")
    sums = indicators.sum((-1, -2))
    np.testing.assert_array_equal(sums, (station_indices >= 0).astype(int))
    expected = np.zeros_like(indicators)
    kinds = indicators.sum(-2).argmax(-1) + 1
    kinds[station_indices < 0] = 0
    for row, action in np.ndindex(station_indices.shape):
        target = station_indices[row, action]
        if target >= 0:
            expected[row, action, target, kinds[row, action] - 1] = 1
    np.testing.assert_array_equal(indicators, expected)
    result = dict(
        seq=seq,
        bank=bank,
        truth=truth,
        actions=np.stack([kinds, station_indices], -1).astype(np.int16),
        pair_se=frame[pair_columns]
        .to_numpy(dtype=np.float32, copy=True)
        .reshape(count, 5, 5),
        episode_id=np.searchsorted(ids, groups[:, 0, 0]).astype(np.int64),
        view_id=groups[:, 0, 1].astype(np.int64),
        mismatch_level=groups[:, 0, 2].astype(np.float32),
        scenario_id=groups[:, 0, 0].astype(np.int64),
    )
    for name in ("utility_se", "advantage_se", "contrast_se"):
        result[name] = (
            frame[name].to_numpy(dtype=np.float32, copy=True).reshape(count, 5)
        )
    for name in ("pair_se", "utility_se", "advantage_se", "contrast_se"):
        if not np.isfinite(result[name]).all() or (result[name] < 0).any():
            raise ValueError(f"Invalid reference standard errors in {name}")
    np.testing.assert_allclose(
        result["pair_se"], result["pair_se"].transpose(0, 2, 1), atol=1e-7
    )
    if split == "train":
        views = np.unique(result["view_id"])
        if not np.array_equal(views, np.arange(len(views))):
            raise ValueError("Training view IDs must start at zero and be contiguous")
        np.testing.assert_array_equal(
            result["episode_id"], np.tile(np.arange(len(ids)), len(views))
        )
        for key in ("truth", "actions", "pair_se", "advantage_se"):
            grouped = result[key].reshape(len(views), len(ids), *result[key].shape[1:])
            for view in grouped[1:]:
                np.testing.assert_array_equal(grouped[0], view)
        if nrep < 2:
            raise ValueError(
                "Training requires repeated twin draws to estimate covariance"
            )
    return result


def load_station_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    n = config["n_stations"]
    adjacency = np.asarray(config["trans"])
    if (
        len(config["stations"]) != n
        or adjacency.shape != (n, n)
        or (adjacency < 0).any()
    ):
        raise ValueError("Invalid station configuration")
    return config
