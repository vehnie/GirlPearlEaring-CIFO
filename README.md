# Girl with a Pearl Earring - Genetic Triangle Approximation

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A Python genetic algorithm that recreates Vermeer's *Girl with a Pearl Earring*
with 100 semi-transparent triangles. The project is built as a small,
hackable research playground for evolutionary image approximation: individuals
are rendered as layered polygons, scored against a target image, and improved
through selection, crossover, mutation, elitism, local search, and optional
diversity mechanisms.

![Evolution snapshots over 10,000 generations](data/snapshots_10k/evolution_snapshots.png)

## Features

- Triangle-based image encoding with 100 RGBA polygons per individual.
- RMSE fitness by default, with optional hybrid and perceptual scoring modes.
- Multiple parent selection methods: tournament, roulette, and rank.
- Multiple crossover operators: triangle-level, gene-level, blend, and
  fitness-weighted blend.
- Multiple mutation operators: Gaussian noise, vertex jitter, color
  perturbation, triangle reset, swap, adaptive mutation, and multi-mutation.
- Optional local search on elite individuals.
- Optional island model with periodic migration.
- Optional diversity controls: fitness sharing and restricted mating.
- Experiment scripts for parameter sweeps, random search, and component
  ablation studies.

## Example Result

![Target, generated result, and amplified difference](data/snapshots/final_comparison.png)

The repository includes saved snapshots and experiment logs so results can be
inspected without rerunning every long experiment.

## Installation

Clone the repository and install the Python dependencies:

```bash
git clone https://github.com/vehnie/genetic-triangle-art.git
cd genetic-triangle-art

python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

The code uses Python 3.10+ syntax.

## Quick Start

Run a short smoke test:

```bash
python3 run.py \
  --pop-size 30 \
  --generations 25 \
  --fast-fitness \
  --snapshot-interval 0 \
  --log-dir outputs/logs \
  --output-image outputs/smoke_result.png \
  --run-id smoke
```

Run the default configuration:

```bash
python3 run.py \
  --config experiments/configs/default.yaml \
  --snapshot-dir outputs/snapshots \
  --log-dir outputs/logs \
  --output-image outputs/baseline_result.png \
  --run-id baseline
```

Run with custom parameters:

```bash
python3 run.py \
  --pop-size 100 \
  --generations 5000 \
  --selection-method rank \
  --crossover-method uniform \
  --mutation-method multi \
  --mutation-rate 0.05 \
  --sigma 10 \
  --elite-size 2 \
  --seed 42 \
  --log-dir outputs/logs \
  --output-image outputs/custom_result.png \
  --run-id custom-run
```

Outputs are written to:

- `outputs/<name>_result.png` for the final rendered image in the examples above.
- `outputs/snapshots/gen_<N>.png` when `--snapshot-interval` is enabled and
  `--snapshot-dir outputs/snapshots` is used.
- `outputs/logs/<run-id>.csv` for convergence history in the examples above.

The saved report artifacts under `data/`, `experiments/logs/`, and
`report/` are versioned so the submitted results can be inspected without
rerunning long experiments.

## Configuration

Configuration files are YAML dictionaries. The default configuration lives at
`experiments/configs/default.yaml`:

```yaml
pop_size: 150
generations: 3000
selection_method: rank
crossover_method: uniform
crossover_rate: 0.8
mutation_method: multi
mutation_rate: 0.05
sigma: 10.0
elite_size: 2
seed: 42
early_stop_generations: 0
snapshot_interval: 500
fast_fitness: true
fitness_mode: rmse
local_search_iterations: 5
```

Command-line arguments override values loaded from a config file.

Useful options:

- `--fast-fitness` evaluates downscaled renders for faster iteration;
  `--no-fast-fitness` forces full-resolution evaluation when a config enables it.
- `--fitness-mode {rmse,hybrid,perceptual}` switches the scoring function.
- `--island-model --num-islands 4` enables multiple sub-populations.
- `--fitness-sharing` encourages population diversity.
- `--restricted-mating` pairs parents using partial-match similarity.
- `--local-search-iterations N` applies hill climbing to elites.

See all available options:

```bash
python3 run.py --help
```

## How It Works

Each individual is a NumPy array with shape `(100, 10)`. Each row encodes one
triangle:

| Genes | Meaning |
| --- | --- |
| `x1, y1, x2, y2, x3, y3` | Triangle vertices on a 300 x 400 canvas |
| `r, g, b` | Fill color channels in `[0, 255]` |
| `alpha` | Opacity in `[0.1, 0.8]` |

The genetic algorithm repeatedly:

1. Renders each individual as layered translucent triangles.
2. Computes fitness against `data/target.png`.
3. Selects parents using the configured selection method.
4. Applies crossover and mutation to produce children.
5. Preserves the best individuals through elitism.
6. Records best, average, and worst fitness per generation.

Lower fitness is better.

## Experiments

Run one-factor parameter sweeps:

```bash
python3 experiments/sweep.py
```

Run random hyperparameter search:

```bash
python3 experiments/random_search.py --n-configs 20 --seeds 42 123
```

Run the ablation study comparing GA components:

```bash
python3 -m src.challenge
```

These experiments can be long-running. Results are saved under
`experiments/logs/` and `experiments/figures/`.

## Project Layout

```text
.
|-- data/                  Target image, generated snapshots, saved arrays
|-- experiments/           Sweep scripts, random search, logs, and figures
|-- notebooks/             Exploratory analysis and result notebooks
|-- report/                Exported project report
|-- src/
|   |-- challenge.py       Ablation study helpers
|   |-- crossover.py       Crossover operators
|   |-- diversity.py       Fitness sharing and restricted mating
|   |-- fitness.py         Target loading and fitness functions
|   |-- ga.py              Main GA and island-model loops
|   |-- mutation.py        Mutation operators
|   |-- rendering.py       Triangle rasterization
|   |-- representation.py  Genome constants and random initialization
|   `-- selection.py       Parent selection operators
|-- run.py                 Command-line entry point
|-- requirements.txt       Runtime dependencies
`-- LICENSE                MIT license
```

## Reproducibility

Most commands accept `--seed` for deterministic runs. Reproducibility can still
depend on Python, NumPy, and dependency versions, so keep `requirements.txt`
fixed when comparing runs.

For a lightweight code sanity check:

```bash
python3 -m compileall run.py src experiments tests
python3 -m unittest discover -s tests
```

## Contributing

Contributions are welcome. Useful areas include faster rendering, richer fitness
metrics, better experiment tooling, cleaner notebooks, and additional benchmark
targets.

Before opening a pull request:

- Keep changes focused and documented.
- Include a small run or compile check when possible.
- Avoid committing large generated artifacts unless they are needed to explain
  a benchmark or result.

## License

This project is released under the [MIT License](LICENSE).

The painting itself is in the public domain. Image-file reuse rights can depend
on the reproduction source, so verify asset terms before redistributing modified
image datasets outside this repository.
