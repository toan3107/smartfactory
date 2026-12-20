"""Decision-quality metrics for finite candidate sets."""

import numpy as np


def evaluate(truth, prediction, tolerance=1e-5):
    truth = np.asarray(truth, dtype=np.float64)
    prediction = np.asarray(prediction)
    if truth.shape != prediction.shape or truth.ndim != 2 or len(truth) == 0:
        raise ValueError("Expected nonempty matching scenario-by-action arrays")
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("Metrics require finite labels and scores")
    choice = prediction.argmax(-1)
    selected = truth[np.arange(len(truth)), choice]
    best, worst = truth.max(-1), truth.min(-1)
    regret = best - selected
    width = best - worst
    utility = np.ones(len(truth))
    np.divide(selected - worst, width, out=utility, where=width > tolerance)
    rank = 1 + (truth > selected[:, None] + tolerance).sum(-1)
    metrics = dict(
        R=float(regret.mean()),
        S=float(100 * utility.mean()),
        A=float(100 * np.mean(regret <= tolerance)),
        mean_rank=float(rank.mean()),
        P=float(np.quantile(regret, 0.95, method="linear")),
    )
    return metrics, choice, regret
