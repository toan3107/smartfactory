"""Configuration validation and deterministic training setup."""

import json
import os
import random
from pathlib import Path

import numpy as np

from . import data


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    training = config["training"]
    for key in ("epochs", "members", "batch_scenarios", "patience", "threads"):
        if not isinstance(training[key], int) or training[key] < 1:
            raise ValueError(f"training.{key} must be a positive integer")
    for key in ("learning_rate", "gradient_clip", "feature_scale_floor"):
        if training[key] <= 0:
            raise ValueError(f"training.{key} must be positive")
    if training["weight_decay"] < 0 or training["min_improvement"] < 0:
        raise ValueError("Weight decay and improvement threshold must be nonnegative")
    if any(value < 0 for value in config["loss_weights"].values()):
        raise ValueError("Loss weights must be nonnegative")
    prefix = config["prefix_sampling"]
    if any(value < 0 for value in prefix.values()) or not np.isclose(
        sum(prefix.values()), 1
    ):
        raise ValueError("Prefix probabilities must be nonnegative and sum to one")
    fixed = dict(
        name="TRIFOR",
        neighborhood_depth=3,
        regional_width=48,
        context_width=64,
        interaction_width=64,
        station_embedding_width=16,
        context_hidden_widths=[128, 64],
        utility_head_hidden_widths=[96, 64],
        activation="GELU",
        interaction_gate_initial_bias=-2.0,
        fusion_gate_initial_bias=3.0,
    )
    if config["model"] != fixed:
        raise ValueError(
            "model records the fixed architecture; change src/model.py for architecture edits"
        )
    fixed_numerics = dict(
        huber_delta=1.0,
        preference_temperature=0.05,
        ranking_temperature=0.5,
        pair_weight_cap=3.0,
        loss_epsilon=1e-6,
        neighborhood_epsilon=1e-8,
        utility_scale_floor=1.0,
    )
    if config["fixed_numerics"] != fixed_numerics:
        raise ValueError(
            "fixed_numerics records implementation constants; edit the corresponding source to change them"
        )
    return config


def configure(seed, device, threads=2):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data.TRAINING_SEED = seed
    return device
