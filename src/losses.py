"""Utility, centered, uncertainty-weighted ranking, and consistency losses."""

import torch
from torch.nn import functional as F


def loss_components(mu, truth, pair_se, advantage_se, residual_scale, action_scale):
    """All-action centering only; no no-operation-relative residual target."""
    error = (mu - truth) / residual_scale
    absolute = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none").mean(
        -1
    )
    predicted = (mu - mu.mean(-1, keepdim=True)) / action_scale
    target = (truth - truth.mean(-1, keepdim=True)) / action_scale
    precision = 1 / (1 + (advantage_se / action_scale) ** 2)
    centered = (F.smooth_l1_loss(predicted, target, reduction="none") * precision).mean(
        -1
    )
    gap = truth[:, :, None] - truth[:, None, :]
    predicted_gap = (mu[:, :, None] - mu[:, None, :]) / action_scale
    denominator = torch.sqrt(pair_se.square() + (0.05 * action_scale) ** 2)
    preference = (gap / denominator.clamp_min(1e-06)).sigmoid().detach()
    weight = (gap.abs() / action_scale).clamp(max=3.0) * (
        gap.abs() / (gap.abs() + pair_se + 1e-06)
    )
    mask = torch.triu(torch.ones_like(gap), diagonal=1)
    weighted = weight * mask
    ranking = (
        F.binary_cross_entropy_with_logits(
            predicted_gap / 0.5, preference, reduction="none"
        )
        * weighted
    ).sum((-1, -2)) / weighted.sum((-1, -2)).clamp_min(1e-06)
    return dict(
        absolute=absolute,
        centered=centered,
        ranking=ranking,
        predicted_advantage=predicted,
        target_advantage=target,
        pair_weight=weighted,
    )


def trifor_loss(
    mu, aux, truth, pair_se, advantage_se, residual_scale, action_scale, views, weights
):
    terms = loss_components(
        mu, truth, pair_se, advantage_se, residual_scale, action_scale
    )
    per_episode = terms["absolute"] + weights["center"] * terms["centered"]
    per_episode = per_episode + weights["ranking"] * terms["ranking"]
    loss = per_episode.mean()
    consistency = mu.new_tensor(0.0)
    if views > 1:
        if len(mu) % views:
            raise ValueError("Complete matched twin-view groups are required")
        adv = terms["predicted_advantage"].reshape(views, -1, mu.shape[-1])
        consistency = F.smooth_l1_loss(adv, adv.mean(0, keepdim=True).expand_as(adv))
        loss = loss + weights["consistency"] * consistency
    extra = weights["twin"] * F.smooth_l1_loss(
        (aux["corrected_twin"] - truth) / residual_scale, torch.zeros_like(mu)
    )
    loss = loss + extra
    diagnostics = dict(
        absolute=terms["absolute"].mean(),
        centered=terms["centered"].mean(),
        ranking=terms["ranking"].mean(),
        consistency=consistency,
        method_extra=extra,
        total=loss,
    )
    return loss, diagnostics
