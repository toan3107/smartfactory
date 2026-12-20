# TRIFOR

Implementation of **TRIFOR: Operational Action Ranking for Smart Factories with Imperfect Digital Twins**.

TRIFOR ranks candidate interventions using regional production-line context,
cross-action interaction, and imperfect digital-twin evidence.

## Dataset

[Download dataset from Google Drive](https://drive.google.com/file/d/1JtnKnuqdeWJf-VRtabzqvQp8wHh9bWPy/view?usp=sharing).

## Installation

Use Python 3.11 or later:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

For GPU training, use a CUDA-enabled PyTorch installation.

## Quick start

Download the dataset, train TRIFOR, then evaluate the saved model:

```bash
python scripts/download_dataset.py
python scripts/train.py --device cuda --output outputs/trifor_s42
python scripts/evaluate.py --model outputs/trifor_s42 --device cuda
```

To run on CPU, replace `--device cuda` with `--device cpu`.
If downloading manually, place `TRIFOR_Bosch52_processed.csv` in `data/`.

A small example is included for a quick functional check:

```bash
python scripts/train.py --data examples/tiny.csv --device cpu --epochs 2 --members 1 --output outputs/example
python scripts/evaluate.py --data examples/tiny.csv --model outputs/example --device cpu
```

Training uses only the training and checkpoint splits. Model selection minimizes
checkpoint regret; development and test labels do not select checkpoints.
Evaluation reports mean regret, normalized utility, top-action accuracy, mean
selected-action rank, and 95th-percentile regret. Use `--output outputs/evaluation`
with `evaluate.py` to save numeric metrics and selected actions as CSV files.

## Configuration

| File | Contents |
| --- | --- |
| `configs/bosch_52stations.json` | Station identities, routing matrix, and line parameters |
| `configs/benchmark.json` | Split sizes, random streams, horizon, mismatch levels, and replication budgets |
| `configs/trifor.json` | TRIFOR architecture, optimizer settings, loss weights, and prefix sampling |

The `model` and `fixed_numerics` sections record the fixed architecture and numerical constants.
Training settings, loss weights, and prefix probabilities are configurable.
For example:

```bash
python scripts/train.py --config configs/trifor.json --seed 123 --device cuda --output outputs/trifor_s123
```

## Code structure

```text
configs/               Model and benchmark configuration
src/model.py           Action interaction and utility fusion
src/encoder.py         Regional context encoder
src/features.py        Regional and twin observation features
src/losses.py          TRIFOR training objective
src/training.py        Ensemble fitting and checkpoint loading
src/dataset.py         CSV reader and input validation
src/sim.py             Production-line simulator
src/data.py            Benchmark data generation and named random streams
src/twin_views.py      Matched training views
src/metrics.py         Decision-quality metrics
scripts/               Dataset download, training, and evaluation
examples/tiny.csv      Small runnable example
```

## License and citation

Code is released under the [MIT License](LICENSE).
See [CITATION.cff](CITATION.cff) for citation metadata.
