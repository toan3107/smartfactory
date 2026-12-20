"""Regional encoder with the frozen TRIFOR parameter initialization.

Temporal compatibility parameters are retained for checkpoint parity. The
TRIFOR network uses temporal=False and encodes the current station state.
"""

import numpy as np
import torch
from torch import nn


class FocusedNetwork(nn.Module):

    def __init__(self, n_stations, hidden=48, graph=True, temporal=True):
        super().__init__()
        self.graph, self.temporal = (graph, temporal)
        self.temporal_net = nn.Sequential(
            nn.Conv1d(6, hidden, 3, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, 3, padding=4, dilation=2),
            nn.GELU(),
        )
        self.current = nn.Linear(6, hidden)
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.key = nn.Linear(hidden, hidden, bias=False)
        self.value = nn.Linear(hidden, hidden, bias=False)
        self.region_embedding = nn.Parameter(torch.zeros(4, hidden))
        self.station_embedding = nn.Embedding(n_stations + 1, 16)
        self.context = nn.Sequential(
            nn.Linear(4 * hidden + 12 + 5 + 16, 128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
        )
        self.reference = nn.Linear(64, 1)
        self.twin = nn.Sequential(nn.Linear(64 + 18, 64), nn.GELU(), nn.Linear(64, 1))


class GatedContext(FocusedNetwork):

    def __init__(self, n_stations, graph=True, temporal=True):
        super().__init__(n_stations, graph=graph, temporal=False)
        self.temporal = temporal
        hidden = self.current.out_features
        self.history = nn.Sequential(
            nn.Conv1d(6, hidden, 3, padding=2, bias=False),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, 3, padding=6, dilation=3, bias=False),
            nn.GELU(),
        )
        self.history_projection = nn.Linear(hidden, hidden, bias=False)
        self.gate = nn.Sequential(
            nn.Linear(hidden + 6 + 5, 32), nn.GELU(), nn.Linear(32, 1)
        )
        nn.init.constant_(self.gate[-1].bias, -3.0)
        self.history_scale = 1.0
        self.last_gate = None

    def encode(self, regions, global_, meta, twin, station):
        b, k, t, r, f = regions.shape
        current = regions[:, :, -1].reshape(b * k, r, f)
        z = self.current(current)
        if self.temporal and self.history_scale > 0:
            delta = regions - regions[:, :, -1:]
            x = delta.permute(0, 1, 3, 4, 2).reshape(b * k * r, f, t)
            x = self.history[1](self.history[0](x)[..., :t])
            x = self.history[3](self.history[2](x)[..., :t])
            correction = self.history_projection(
                x[..., -1].reshape(b * k, r, -1)
            ).tanh()
            variation = delta.abs().mean(2).reshape(b * k, r, f)
            action = meta.reshape(b * k, 1, -1).expand(-1, r, -1)
            gate = self.gate(torch.cat([z, variation, action], -1)).sigmoid()
            self.last_gate = gate
            z = z + self.history_scale * gate * correction
        else:
            self.last_gate = None
        if self.graph:
            z = z + self.region_embedding
            attention = (
                self.query(z) @ self.key(z).transpose(-1, -2) / np.sqrt(z.shape[-1])
            ).softmax(-1)
            z = z + attention @ self.value(z)
        return self.context(
            torch.cat(
                [
                    z.reshape(b, k, -1),
                    global_[:, :, -1],
                    meta,
                    self.station_embedding(station),
                ],
                -1,
            )
        )
