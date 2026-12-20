"""TRIFOR action-utility network."""

import torch
from torch import nn
from .encoder import GatedContext


def mlp(width, output=1):
    return nn.Sequential(
        nn.Linear(width, 96),
        nn.GELU(),
        nn.Linear(96, 64),
        nn.GELU(),
        nn.Linear(64, output),
    )


class ActionInteraction(nn.Module):

    def __init__(self, gate=True):
        super().__init__()
        self.enabled = gate
        self.embed = nn.Linear(89, 64, bias=False)
        self.query = nn.Linear(64, 64, bias=False)
        self.key = nn.Linear(64, 64, bias=False)
        self.value = nn.Linear(64, 64, bias=False)
        self.gate = nn.Linear(128, 64)
        nn.init.constant_(self.gate.bias, -2.0)

    def forward(self, x):
        z = self.embed(x)
        weights = (self.query(z) @ self.key(z).transpose(-1, -2) / 8).softmax(-1)
        value = self.value(z)
        contrast = weights @ value - value
        if self.enabled:
            contrast = (
                contrast
                * self.gate(
                    torch.cat([z, (z - z.mean(1, keepdim=True)).abs()], -1)
                ).sigmoid()
            )
        return torch.cat([x, contrast], -1)


class UtilityDecoder(nn.Module):

    def __init__(self, method, utility_center, utility_scale, action_scale):
        super().__init__()
        self.method = method
        self.register_buffer(
            "normalization",
            torch.tensor(
                [utility_center, utility_scale, action_scale], dtype=torch.float32
            ),
        )
        self.level = mlp(153)
        self.advantage = mlp(153)
        self.twin_residual = mlp(153)
        self.fusion_gate = mlp(153)
        nn.init.constant_(self.fusion_gate[-1].bias, 3.0)

    def forward(self, h, means):
        center, scale, action_scale = self.normalization
        level = center + scale * self.level(h.mean(1))
        aux = {}
        advantage = self.advantage(h)[..., 0]
        advantage = advantage - advantage.mean(1, keepdim=True)
        utility = level + action_scale * advantage
        corrected_twin = means + action_scale * self.twin_residual(h)[..., 0]
        fusion = self.fusion_gate(h)[..., 0].sigmoid()
        aux.update(corrected_twin=corrected_twin, fusion=fusion)
        utility = fusion * utility + (1 - fusion) * corrected_twin
        return (utility, aux)


class TRIFORNetwork(nn.Module):
    """Regional encoding, cross-action interaction, and twin-prior utility fusion."""

    def __init__(self, n_stations, normalizations):
        super().__init__()
        self.backbone = GatedContext(n_stations, graph=True, temporal=False)
        self.interaction = ActionInteraction(True)
        self.decoder = UtilityDecoder("TRIFOR", *normalizations)

    def forward(self, inputs, observations, means):
        x = torch.cat([self.backbone.encode(*inputs), inputs[3], observations], -1)
        return self.decoder(self.interaction(x), means)
