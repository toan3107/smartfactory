"""
Stochastic flow simulator of a multi-station production line.

Two instances are used throughout the study:
  * Sim A -- the REFERENCE SYSTEM. Stands in for the physical plant.
             Its parameters are the ground truth and are never exposed
             to the agent.
  * Sim B -- the AGENT'S DIGITAL TWIN. Same structure, but its
             parameters are perturbed by a controlled drift magnitude
             `delta`, and it is blind to temperature sensitivity.
"""

from dataclasses import dataclass, replace
import numpy as np

TEMP_REF = 25.0


@dataclass
class LineParams:
    n_stations: int
    cycle_time: np.ndarray  # seconds per unit
    fail_prob: np.ndarray  # base hourly failure probability
    temp_sens: np.ndarray  # extra failure risk per degC above TEMP_REF
    degr_rate: np.ndarray  # degradation accrued per 1k processed units
    trans: np.ndarray  # (n, n) row-stochastic routing matrix
    feed_rate: float  # units fed into the line per hour

    def copy(self) -> "LineParams":
        return replace(
            self,
            cycle_time=self.cycle_time.copy(),
            fail_prob=self.fail_prob.copy(),
            temp_sens=self.temp_sens.copy(),
            degr_rate=self.degr_rate.copy(),
            trans=self.trans.copy(),
        )


def default_params(n_stations: int = 39, seed: int = 0) -> LineParams:
    """Fallback line used when the Bosch-derived config is unavailable."""
    rng = np.random.default_rng(seed)
    trans = np.zeros((n_stations, n_stations))
    for i in range(n_stations - 1):
        # mostly forward, occasionally skip a station
        trans[i, i + 1] = 0.85
        if i + 2 < n_stations:
            trans[i, i + 2] = 0.15
        else:
            trans[i, i + 1] = 1.0
    trans[-1, -1] = 0.0
    row = trans.sum(axis=1, keepdims=True)
    trans = np.divide(trans, row, out=np.zeros_like(trans), where=row > 0)
    return LineParams(
        n_stations=n_stations,
        cycle_time=rng.uniform(8.0, 20.0, n_stations),
        fail_prob=rng.uniform(0.0015, 0.0075, n_stations),
        temp_sens=rng.uniform(0.02, 0.10, n_stations),
        degr_rate=rng.uniform(0.01, 0.05, n_stations),
        trans=trans,
        feed_rate=260.0,
    )


def params_from_config(cfg: dict) -> LineParams:
    """Build params from a Bosch-derived twin_config.json."""
    n = int(cfg["n_stations"])
    return LineParams(
        n_stations=n,
        cycle_time=np.asarray(cfg["cycle_time"], dtype=float),
        fail_prob=np.asarray(cfg["fail_prob"], dtype=float),
        temp_sens=np.asarray(cfg["temp_sens"], dtype=float),
        degr_rate=np.asarray(cfg["degr_rate"], dtype=float),
        trans=np.asarray(cfg["trans"], dtype=float),
        feed_rate=float(cfg["feed_rate"]),
    )


def apply_drift(p: LineParams, delta: float, seed: int = 0) -> LineParams:
    """
    Produce the agent's twin from the reference params.

    `delta` is the relative magnitude of the perturbation. At delta=0 the
    twin differs from reality only by being blind to temperature, which is
    the irreducible modelling gap every twin has.
    """
    rng = np.random.default_rng(seed)
    q = p.copy()
    if delta > 0:
        q.cycle_time *= 1.0 + rng.uniform(-delta, delta, p.n_stations)
        q.fail_prob *= 1.0 + rng.uniform(-delta, delta, p.n_stations)
        q.degr_rate *= 1.0 + rng.uniform(-delta, delta, p.n_stations)
    q.temp_sens = np.zeros_like(p.temp_sens)  # twin does not model heat
    return q


# ----------------------------------------------------------------------
# actions
# ----------------------------------------------------------------------
NOOP = ("noop", -1)


def action_space(n_stations: int):
    """All admissible control actions."""
    acts = [NOOP]
    for i in range(n_stations):
        acts.append(("maintain", i))
        acts.append(("slow", i))
        acts.append(("speed_up", i))
    return acts


def _effective(p: LineParams, state: dict, action):
    """Apply an action to the parameter/state pair, returning copies."""
    cycle = p.cycle_time.copy()
    degr = state["degr"].copy()
    kind, idx = action
    if kind == "maintain" and idx >= 0:
        degr[idx] = 0.0
    elif kind == "slow" and idx >= 0:
        cycle[idx] *= 1.15
    elif kind == "speed_up" and idx >= 0:
        cycle[idx] *= 0.90
    return cycle, degr


def init_state(p: LineParams, rng: np.random.Generator) -> dict:
    return {
        "queue": rng.uniform(0.0, 40.0, p.n_stations),
        "degr": rng.uniform(0.0, 0.6, p.n_stations),
        "since_maint": rng.uniform(0.0, 400.0, p.n_stations),
        "down": np.zeros(p.n_stations),
    }


def _snapshot(queue, degr, since_maint, down_for) -> dict:
    """The observable state of the line at one instant."""
    return {
        "queue": queue.copy(),
        "degr": degr.copy(),
        "since_maint": since_maint.copy(),
        "down": down_for.astype(float).copy(),
    }


REPAIR_HOURS = 4


def run(
    p: LineParams,
    state: dict,
    action,
    temps: np.ndarray,
    seed: int = 0,
    collect: bool = False,
) -> dict:
    """
    Advance the line for len(temps) hours under `action`.

    A station that fails is out of service for REPAIR_HOURS, which is what
    makes maintenance decisions consequential: letting a worn station run
    into a stoppage costs far more than the hour of the stoppage itself.
    Failure risk compounds with accumulated wear and with heat, and the
    agent's twin is blind to the heat term.

    Returns the KPI pair the agent optimises -- units completed and station
    failures observed -- together with the state the line ends in. With
    `collect`, it also returns the hour-by-hour observable state, which is
    what supplies the agent with a genuine observation window rather than a
    reconstruction.
    """
    rng = np.random.default_rng(seed)
    cycle, degr = _effective(p, state, action)
    queue = state["queue"].copy()
    since_maint = state["since_maint"].copy()
    n = p.n_stations
    down_for = np.asarray(state.get("down", np.zeros(n)), dtype=int).copy()

    kind, idx = action
    if kind == "maintain" and idx >= 0:
        since_maint[idx] = 0.0

    completed = 0.0
    failures = 0
    trace = []

    for t in range(len(temps)):
        if collect:
            trace.append(_snapshot(queue, degr, since_maint, down_for))

        temp = temps[t]
        heat = 1.0 + p.temp_sens * max(0.0, temp - TEMP_REF)
        wear = (1.0 + degr) ** 2  # wear compounds
        risk = p.fail_prob * heat * wear

        running = down_for == 0
        new_down = running & (rng.random(n) < np.clip(risk, 0.0, 1.0))
        failures += int(new_down.sum())
        down_for[new_down] = REPAIR_HOURS

        capacity = np.where(down_for > 0, 0.0, 3600.0 / cycle)
        queue[0] += p.feed_rate
        processed = np.minimum(queue, capacity)
        queue -= processed

        # route output downstream; whatever leaves the last station is done
        moved = p.trans.T @ processed
        queue += moved
        completed += float(processed.sum() - moved.sum())

        degr += p.degr_rate * processed / 1000.0
        degr[new_down] += 0.15  # a stoppage leaves the station worse off
        down_for = np.maximum(down_for - 1, 0)
        since_maint += 1.0

    out = {
        "throughput": completed,
        "failures": float(failures),
        "state": _snapshot(queue, degr, since_maint, down_for),
    }
    if collect:
        out["trace"] = trace
    return out
