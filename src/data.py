"""Grouped decision data with independent oracle and twin random streams."""

import hashlib
import json
from pathlib import Path

import numpy as np

from . import sim

SEED = 42
TRAINING_SEED = 42
VERSION = "decision-s42-v2-paired-oracle-uncertainty"


def rng_for(name):
    # Benchmark remains fixed at SEED; independent training streams use TRAINING_SEED.
    tag = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
    training = name.startswith(
        (
            "gated-residual/",
            "tabular/",
            "comparison/classical-prefix-augmentation",
            "comparison/listnet-sublists/",
        )
    )
    seed = TRAINING_SEED if training else SEED
    return np.random.default_rng(np.random.SeedSequence([seed, tag]))


def int_seed(name):
    return int(rng_for(name).integers(0, 2**31 - 1))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def param_dict(p):
    return {
        k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(p).items()
    }


def batch_run(p, state, actions, temps, seeds):
    """(replication, action, KPI) bank. CRN across actions, not A versus B.

    Each seed exactly reproduces sim.run for every action. All station draws
    are consumed even during downtime, matching the original simulator.
    """
    r, k, n = len(seeds), len(actions), p.n_stations
    queue = np.broadcast_to(state["queue"], (r, k, n)).copy()
    degr = np.broadcast_to(state["degr"], (r, k, n)).copy()
    down = np.broadcast_to(state["down"], (r, k, n)).astype(int).copy()
    cycles = np.broadcast_to(p.cycle_time, (k, n)).copy()
    for j, (kind, idx) in enumerate(actions):
        if kind == "maintain":
            degr[:, j, idx] = 0
        elif kind == "slow":
            cycles[j, idx] *= 1.15
        elif kind == "speed_up":
            cycles[j, idx] *= 0.90
    draws = np.stack(
        [np.random.default_rng(int(s)).random((len(temps), n)) for s in seeds]
    )
    throughput = np.zeros((r, k))
    failures = np.zeros((r, k))
    for t, temp in enumerate(temps):
        risk = p.fail_prob * (1 + p.temp_sens * max(0, temp - sim.TEMP_REF))
        risk = np.clip(risk * (1 + degr) ** 2, 0, 1)
        failed = (down == 0) & (draws[:, t, None, :] < risk)
        failures += failed.sum(-1)
        down[failed] = sim.REPAIR_HOURS
        capacity = np.where(down > 0, 0.0, 3600 / cycles)
        queue[:, :, 0] += p.feed_rate
        processed = np.minimum(queue, capacity)
        moved = processed @ p.trans
        queue += moved - processed
        throughput += processed.sum(-1) - moved.sum(-1)
        degr += p.degr_rate * processed / 1000
        degr[failed] += 0.15
        down = np.maximum(down - 1, 0)
    return np.stack([throughput, failures], axis=-1)


def temperatures(hours, rng):
    h = np.arange(hours)
    return (
        rng.uniform(22, 38)
        + 7 * np.sin(2 * np.pi * h / 24 + rng.uniform(0, 2 * np.pi))
        + rng.normal(0, 1, hours)
    )


def episode(p, rng, window, hours):
    warm = sim.run(
        p,
        sim.init_state(p, rng),
        sim.NOOP,
        temperatures(window, rng),
        seed=int(rng.integers(2**31)),
        collect=True,
    )
    state = warm["state"]
    # Original trace is pre-step. Shift it to END exactly at decision time.
    history = warm["trace"][1:] + [state]
    assert len(history) == window
    return state, history, temperatures(hours, rng)


def candidates(p_twin, state, rng, k=5):
    criticality = (1 + state["degr"]) * p_twin.fail_prob * (1 + state["queue"])
    hot = np.argsort(-criticality)[: max(2, k // 2)]
    pool = [(kind, int(i)) for i in hot for kind in ("maintain", "slow", "speed_up")]
    # NOOP is always the first anchor. No duplicates, same candidate set for all policies.
    if len(pool) < k - 1:
        pool = [a for a in sim.action_space(p_twin.n_stations) if a != sim.NOOP]
    picked = rng.choice(len(pool), k - 1, replace=False)
    return [sim.NOOP] + [pool[int(i)] for i in picked]


def node_features(p, st, action, temps):
    n = p.n_stations
    onehot = np.zeros((n, 3))
    if action != sim.NOOP:
        onehot[action[1], {"maintain": 0, "slow": 1, "speed_up": 2}[action[0]]] = 1
    return np.column_stack(
        [
            p.cycle_time / 20,
            p.fail_prob * 100,
            p.degr_rate * 20,
            st["queue"] / 50,
            st["degr"],
            st["since_maint"] / 500,
            st["down"] / 4,
            np.full(n, np.mean(temps) / 40),
            np.full(n, np.max(temps) / 40),
            onehot,
        ]
    ).astype(np.float32)


def build(
    p_ref,
    p_twin,
    count,
    split,
    hours,
    window,
    oracle_reps,
    twin_reps,
    cache_dir,
    source_hash,
):
    """Separate named split RNGs; no action-level train/test split.

    Scenario states/candidates/oracle draws are shared across drift values.
    Candidate proposals use a fixed nominal twin for fair drift comparisons.
    """
    spec = dict(
        version=VERSION,
        source=source_hash,
        reference=param_dict(p_ref),
        twin=param_dict(p_twin),
        count=count,
        split=split,
        hours=hours,
        window=window,
        oracle_reps=oracle_reps,
        twin_reps=twin_reps,
        seed=SEED,
    )
    path = Path(cache_dir) / (split + "_" + fingerprint(spec) + ".npz")
    if path.exists():
        print(f"  cache {split}: {path.name}", flush=True)
        with np.load(path, allow_pickle=False) as z:
            return {key: z[key] for key in z.files}
    oracle_spec = {
        key: value for key, value in spec.items() if key not in ("twin", "twin_reps")
    }
    oracle_path = Path(cache_dir) / (
        split + "_oracle_" + fingerprint(oracle_spec) + ".npz"
    )
    oracle_cache = None
    if oracle_path.exists():
        with np.load(oracle_path, allow_pickle=False) as z:
            oracle_cache = {key: z[key] for key in z.files}
    rng = rng_for("episodes/" + split)
    rt, ro = rng_for("twin/" + split), rng_for("oracle/" + split)
    proposal = sim.apply_drift(p_ref, 0.30, seed=SEED)
    sequences, banks, outcomes, sems, actions_all = [], [], [], [], []
    pair_se_all, advantage_se_all, utility_se_all = [], [], []
    for i in range(count):
        st, hist, temps = episode(p_ref, rng, window, hours)
        acts = candidates(proposal, st, rng)
        seq = np.stack(
            [np.stack([node_features(p_twin, h, a, temps) for h in hist]) for a in acts]
        )
        twin = batch_run(p_twin, st, acts, temps, rt.integers(2**31, size=twin_reps))
        oracle_seeds = ro.integers(2**31, size=oracle_reps)
        sequences.append(seq)
        banks.append(twin[:, :, 0])
        if oracle_cache is None:
            truth = batch_run(p_ref, st, acts, temps, oracle_seeds)
            outcomes.append(truth[:, :, 0].mean(0))
            # SE on action-versus-noop contrasts preserves CRN covariance.
            contrasts = truth[:, :, 0] - truth[:, :1, 0]
            sems.append(contrasts.std(0, ddof=1) / np.sqrt(oracle_reps))
            utility = truth[:, :, 0]
            paired = utility[:, :, None] - utility[:, None, :]
            pair_se_all.append(paired.std(0, ddof=1) / np.sqrt(oracle_reps))
            advantage = utility - utility.mean(1, keepdims=True)
            advantage_se_all.append(advantage.std(0, ddof=1) / np.sqrt(oracle_reps))
            utility_se_all.append(utility.std(0, ddof=1) / np.sqrt(oracle_reps))
        else:
            outcomes.append(oracle_cache["truth"][i])
            sems.append(oracle_cache["contrast_se"][i])
            pair_se_all.append(oracle_cache["pair_se"][i])
            advantage_se_all.append(oracle_cache["advantage_se"][i])
            utility_se_all.append(oracle_cache["utility_se"][i])
        actions_all.append(
            [
                [{"noop": 0, "maintain": 1, "slow": 2, "speed_up": 3}[a[0]], a[1]]
                for a in acts
            ]
        )
        if (i + 1) % 25 == 0 or i + 1 == count:
            print(f"  {split}: {i+1}/{count} episodes", flush=True)
    result = dict(
        seq=np.stack(sequences),
        bank=np.stack(banks).astype(np.float32),
        truth=np.stack(outcomes).astype(np.float32),
        contrast_se=np.stack(sems).astype(np.float32),
        pair_se=np.stack(pair_se_all).astype(np.float32),
        advantage_se=np.stack(advantage_se_all).astype(np.float32),
        utility_se=np.stack(utility_se_all).astype(np.float32),
        actions=np.asarray(actions_all, dtype=np.int16),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **result)
    temporary.replace(path)
    if oracle_cache is None:
        temporary = oracle_path.with_suffix(".tmp.npz")
        np.savez_compressed(
            temporary,
            **{
                k: result[k]
                for k in (
                    "truth",
                    "contrast_se",
                    "pair_se",
                    "advantage_se",
                    "utility_se",
                )
            },
        )
        temporary.replace(oracle_path)
    return result
