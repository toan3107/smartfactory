"""Training/development twin views, independent of held-out test settings."""

import numpy as np
from .data import rng_for


def parameters(nominal, split, views=3, magnitude=0.12):
    """Perturb only known twin parameters; never infer hidden reference values."""
    out = [nominal]
    for view in range(1, views):
        rng = rng_for(f"twin-augmentation/{split}/{view}")
        p = nominal.copy()
        for key in ("cycle_time", "fail_prob", "degr_rate"):
            setattr(
                p,
                key,
                getattr(p, key)
                * rng.uniform(1 - magnitude, 1 + magnitude, p.n_stations),
            )
        out.append(p)
    return out


def combine(datasets):
    count = len(datasets[0]["truth"])
    for dataset in datasets[1:]:
        for key in ("truth", "actions", "contrast_se"):
            if not np.array_equal(datasets[0][key], dataset[key]):
                raise ValueError(
                    "Twin views must preserve physical scenarios, actions and oracle labels"
                )
    result = {
        key: np.concatenate([d[key] for d in datasets], axis=0) for key in datasets[0]
    }
    result["episode_id"] = np.tile(np.arange(count), len(datasets))
    result["view_id"] = np.repeat(np.arange(len(datasets)), count)
    return result
