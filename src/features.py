"""Regional summaries and replication-aware twin observation features."""

import numpy as np


def focused_features(seq, adjacency):
    e, k, t, n, _ = seq.shape
    physical = seq[..., 3:9]
    mask = seq[:, :, -1, :, 9:12].sum(-1)
    adj = np.asarray(adjacency, dtype=np.float32)
    reach = adj + adj @ adj + adj @ adj @ adj
    np.fill_diagonal(reach, 0.0)
    upstream = np.einsum("ekn,nj->ekj", mask, reach.T)
    downstream = np.einsum("ekn,nj->ekj", mask, reach)
    upstream /= np.maximum(upstream.sum(-1, keepdims=True), 1e-08)
    downstream /= np.maximum(downstream.sum(-1, keepdims=True), 1e-08)

    def weighted(values, weights):
        return np.einsum("ektnf,ekn->ektf", values, weights)

    regions = np.stack(
        [
            physical.mean(3),
            weighted(physical, mask),
            weighted(physical, upstream),
            weighted(physical, downstream),
        ],
        axis=3,
    )
    global_ = np.concatenate([physical.std(3), physical.max(3)], axis=-1)
    action = seq[:, :, -1, :, 9:12].sum(2)
    position = (mask * np.linspace(0.0, 1.0, n)).sum(-1, keepdims=True)
    meta = np.concatenate([action, position, position**2], axis=-1)
    static = seq[:, :, -1, :, :3]
    twin = np.concatenate(
        [
            static.mean(2),
            static.std(2),
            static.max(2),
            np.einsum("eknf,ekn->ekf", static, mask),
            np.einsum("eknf,ekn->ekf", static, upstream),
            np.einsum("eknf,ekn->ekf", static, downstream),
        ],
        axis=-1,
    )
    return [a.astype(np.float32) for a in (regions, global_, meta, twin)]


def noise_covariance(bank):
    d = bank - bank.mean(1, keepdims=True)
    return np.einsum("erk,erl->kl", d, d) / (len(d) * (d.shape[1] - 1))


def prefix_mean(bank, counts):
    sums = np.cumsum(bank, axis=1)
    e, k = counts.shape
    return sums[np.arange(e)[:, None], counts - 1, np.arange(k)[None, :]] / counts


def observation_features(mean, counts, noise, center, scale, action_scale):
    overlap = np.minimum(counts[:, :, None], counts[:, None, :]) / (
        counts[:, :, None] * counts[:, None, :]
    )
    cov = noise[None] * overlap
    diag = np.diagonal(cov, axis1=1, axis2=2)
    diff = diag[:, :, None] + diag[:, None, :] - 2 * cov
    return np.stack(
        [
            (mean - center) / scale,
            (mean - mean.mean(1, keepdims=True)) / action_scale,
            np.broadcast_to((mean.mean(1, keepdims=True) - center) / scale, mean.shape),
            np.sqrt(np.maximum(diag, 0)) / scale,
            np.sqrt(np.maximum(diff.mean(-1), 0)) / action_scale,
            np.log(counts),
            np.broadcast_to(np.log(counts.sum(1, keepdims=True)), mean.shape),
        ],
        -1,
    ).astype(np.float32)
