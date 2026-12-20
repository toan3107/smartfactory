"""Matched-view TRIFOR fitting and portable checkpoint persistence."""

import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .features import (
    focused_features,
    noise_covariance,
    prefix_mean,
    observation_features,
)
from .data import int_seed, rng_for
from .losses import trifor_loss
from .model import TRIFORNetwork


class TRIFOREnsemble:
    def __init__(self, adjacency, config, device="cpu"):
        self.adjacency = np.asarray(adjacency)
        self.config = config
        self.epochs = config["training"]["epochs"]
        self.members = config["training"]["members"]
        self.device = device
        self.method = "TRIFOR"
        self.variant = "full"
        self.nets = []

    def _network(self):
        return TRIFORNetwork(
            len(self.adjacency),
            (self.utility_center, self.utility_scale, self.action_scale),
        ).to(self.device)

    def prepare(self, seq, fit=False):
        values = focused_features(seq, self.adjacency)
        n = seq.shape[-2]
        mask = seq[:, :, -1, :, 9:12].sum(-1)
        station = np.where(mask.sum(-1) > 0, mask.argmax(-1), n)
        if fit:
            self.centers = [v.mean(tuple(range(v.ndim - 1))) for v in values]
            self.scales = [
                np.maximum(
                    v.std(tuple(range(v.ndim - 1))),
                    self.config["training"]["feature_scale_floor"],
                )
                for v in values
            ]
        return [
            torch.as_tensor((v - c) / s, device=self.device)
            for v, c, s in zip(values, self.centers, self.scales)
        ] + [torch.as_tensor(station, device=self.device)]

    def _obs(self, mean, counts):
        x = observation_features(
            mean,
            counts,
            self.noise,
            self.twin_center,
            self.twin_scale,
            self.action_scale,
        )
        return torch.as_tensor(x, device=self.device)

    def corrected(self, seq, mean, counts):
        return self.corrected_prepared(self.prepare(seq), mean, counts)

    def corrected_prepared(self, inputs, mean, counts):
        obs = self._obs(mean, counts)
        base = torch.as_tensor(mean, dtype=torch.float32, device=self.device)
        outputs = []
        with torch.no_grad():
            for net in self.nets:
                outputs.append(
                    torch.cat(
                        [
                            net(
                                [v[j : j + 128] for v in inputs],
                                obs[j : j + 128],
                                base[j : j + 128],
                            )[0]
                            for j in range(0, len(mean), 128)
                        ]
                    )
                    .cpu()
                    .numpy()
                )
        return np.stack(outputs)

    def fit(self, train, val, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        a = self.prepare(train["seq"], fit=True)
        av = self.prepare(val["seq"])
        ids = train["episode_id"]
        views = int(train["view_id"].max()) + 1
        groups = len(np.unique(ids))
        np.testing.assert_array_equal(ids, np.tile(np.arange(groups), views))
        self.noise = noise_covariance(train["bank"])
        initial = train["bank"][:, 0]
        residual = train["truth"] - initial
        self.residual_center = float(residual.mean())
        self.residual_scale = max(float(residual.std()), 1.0)
        self.twin_center = float(initial.mean())
        self.twin_scale = max(float(initial.std()), 1.0)
        self.action_scale = max(
            float((train["truth"] - train["truth"].mean(1, keepdims=True)).std()), 1.0
        )
        self.utility_center = float(train["truth"].mean())
        self.utility_scale = max(float(train["truth"].std()), 1.0)
        labels = {
            key: torch.as_tensor(train[key], device=self.device)
            for key in ("truth", "pair_se", "advantage_se")
        }
        countsval = np.ones_like(val["truth"], dtype=int)
        meansval = val["bank"][:, 0]
        obsval = self._obs(meansval, countsval)
        baseval = torch.as_tensor(meansval, device=self.device)
        settings = dict(
            method=self.method,
            variant=self.variant,
            components=dict(
                region_attention=True,
                gate=True,
                centering=True,
                ranking=True,
                consistency=True,
            ),
            epochs=self.epochs,
            members=self.members,
            views=views,
            groups=groups,
            weights=self.config["loss_weights"],
            scales=dict(
                utility_center=self.utility_center,
                utility_scale=self.utility_scale,
                action_scale=self.action_scale,
                residual_scale=self.residual_scale,
            ),
            training_observations="Matched scenario/view groups and mixed twin prefixes",
        )
        path = directory / "settings.json"
        if path.exists() and json.loads(path.read_text()) != settings:
            raise ValueError("Checkpoint configuration mismatch")
        path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        self.member_validation = []
        self.training_diagnostics = []
        for member in range(self.members):
            torch.manual_seed(int_seed(f"gated-residual/member/{member}"))
            net = self._network()
            checkpoint = directory / f"member_{member}.pt"
            diagnostic_path = directory / f"member_{member}_diagnostics.json"
            optimizer = torch.optim.AdamW(
                net.parameters(),
                lr=self.config["training"]["learning_rate"],
                weight_decay=self.config["training"]["weight_decay"],
            )
            random = rng_for(f"gated-residual/batches/{member}")
            best, bad, state = (float("inf"), 0, None)
            history = []
            for epoch in range(self.epochs):
                net.train()
                order = random.permutation(groups)
                counts = random.integers(
                    1, train["bank"].shape[1] + 1, size=(groups, initial.shape[1])
                )
                mode = random.random(groups)
                synchronized = random.integers(
                    1, train["bank"].shape[1] + 1, size=(groups, 1)
                )
                counts[mode < self.config["prefix_sampling"]["minimal"]] = 1
                mask = (mode >= self.config["prefix_sampling"]["minimal"]) & (
                    mode
                    < self.config["prefix_sampling"]["minimal"]
                    + self.config["prefix_sampling"]["shared_uniform"]
                )
                counts[mask] = synchronized[mask]
                counts = np.tile(counts, (views, 1))
                means = prefix_mean(train["bank"], counts).astype(np.float32)
                obs = self._obs(means, counts)
                base = torch.as_tensor(means, device=self.device)
                totals = {}
                batches = 0
                for start in range(
                    0, groups, self.config["training"]["batch_scenarios"]
                ):
                    physical = order[
                        start : start + self.config["training"]["batch_scenarios"]
                    ]
                    ix = np.concatenate([physical + v * groups for v in range(views)])
                    optimizer.zero_grad(set_to_none=True)
                    mu, aux = net([value[ix] for value in a], obs[ix], base[ix])
                    loss, diag = trifor_loss(
                        mu,
                        aux,
                        labels["truth"][ix],
                        labels["pair_se"][ix],
                        labels["advantage_se"][ix],
                        self.residual_scale,
                        self.action_scale,
                        views,
                        self.config["loss_weights"],
                    )
                    if not torch.isfinite(loss):
                        raise RuntimeError("Non-finite TRIFOR loss")
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        net.parameters(), self.config["training"]["gradient_clip"]
                    )
                    optimizer.step()
                    for key, value in diag.items():
                        totals[key] = totals.get(key, 0.0) + float(value.detach())
                    batches += 1
                net.eval()
                with torch.no_grad():
                    pred = (
                        torch.cat(
                            [
                                net(
                                    [v[j : j + 128] for v in av],
                                    obsval[j : j + 128],
                                    baseval[j : j + 128],
                                )[0]
                                for j in range(0, len(meansval), 128)
                            ]
                        )
                        .cpu()
                        .numpy()
                    )
                regret = float(
                    (
                        val["truth"].max(1)
                        - val["truth"][np.arange(len(pred)), pred.argmax(1)]
                    ).mean()
                )
                history.append(
                    dict(
                        epoch=epoch + 1,
                        checkpoint_regret=regret,
                        **{k: v / batches for k, v in totals.items()},
                    )
                )
                if regret < best - self.config["training"]["min_improvement"]:
                    best, bad = (regret, 0)
                    state = {
                        key: value.detach().cpu().clone()
                        for key, value in net.state_dict().items()
                    }
                else:
                    bad += 1
                if (
                    epoch == 0
                    or (epoch + 1) % 10 == 0
                    or bad >= self.config["training"]["patience"]
                ):
                    print(
                        f"  {self.method}/{self.variant} member {member + 1} epoch {epoch + 1}: val_regret={regret:.4f} best={best:.4f}",
                        flush=True,
                    )
                if bad >= self.config["training"]["patience"]:
                    break
            net.load_state_dict(state)
            diagnostic_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(state, temporary)
            temporary.replace(checkpoint)
            self.nets.append(net.eval())
            self.member_validation.append(best)
            self.training_diagnostics.append(history)
        prediction = self.corrected(val["seq"], meansval, countsval).mean(0)
        regret = float(
            (
                val["truth"].max(1)
                - val["truth"][np.arange(len(prediction)), prediction.argmax(1)]
            ).mean()
        )
        self.selection = dict(
            history_scale=0.0,
            validation_mean_regret=regret,
            criterion="Mean checkpoint regret across prespecified twin mismatches; no development/test checkpoint selection",
        )
        return self

    def predict(self, observed):
        """Use observable state/twin draws only; utility labels are not read."""
        if set(observed) != {"seq", "bank"}:
            raise ValueError("predict expects only 'seq' and 'bank'")
        means = observed["bank"][:, 0]
        counts = np.ones(means.shape, dtype=int)
        return self.corrected(observed["seq"], means, counts).mean(0)

    def save(self, directory):
        directory = Path(directory)
        arrays = {"adjacency": self.adjacency, "noise": self.noise}
        arrays.update({f"center_{i}": v for i, v in enumerate(self.centers)})
        arrays.update({f"scale_{i}": v for i, v in enumerate(self.scales)})
        np.savez(directory / "preprocessing.npz", **arrays)
        keys = (
            "utility_center",
            "utility_scale",
            "action_scale",
            "residual_center",
            "residual_scale",
            "twin_center",
            "twin_scale",
        )
        meta = dict(
            config=self.config,
            normalizations={k: float(getattr(self, k)) for k in keys},
            selection=self.selection,
        )
        (directory / "model.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory, device="cpu"):
        directory = Path(directory)
        meta = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        with np.load(directory / "preprocessing.npz", allow_pickle=False) as arrays:
            model = cls(arrays["adjacency"].copy(), meta["config"], device)
            model.noise = arrays["noise"].copy()
            model.centers = [arrays[f"center_{i}"].copy() for i in range(4)]
            model.scales = [arrays[f"scale_{i}"].copy() for i in range(4)]
        for key, value in meta["normalizations"].items():
            setattr(model, key, value)
        model.selection = meta["selection"]
        for member in range(model.members):
            net = model._network()
            net.load_state_dict(
                torch.load(
                    directory / f"member_{member}.pt",
                    map_location=device,
                    weights_only=True,
                )
            )
            model.nets.append(net.eval())
        return model
