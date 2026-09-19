# VIPER-JEPA

**A robot policy that imagines the consequence of an action before committing to it.**

A vision-language-action policy for robot manipulation that does not just react
to what it sees: it proposes an action, uses a **V-JEPA 2 world model to imagine
the observation that action would produce**, and revises the action in light of
it — all in latent space, without ever rendering an image.

Evaluated on the [LIBERO](https://libero-project.github.io/) benchmark.

<img src="./docs/assets/libero_goal_success_rates.png" alt="Success rate per task on LIBERO-Goal" width="600" />

---

## How it works

```
frames    ──V-JEPA 2──►  z_obs   ──┐
instruction ──CLIP──►    z_text  ──┼──► ACTOR ──► proposed action chunk
joints    ──linear──►    z_joint ──┘                      │
                                                          ▼
                     z_obs + first proposed action ──► PREDICTOR ──► imagined future
                                                          │
                                  actor context + imagined future
                                                          │
                                                          ▼
                                                      REFINER ──► refined action chunk
```

The actor is the baseline — a competent policy on its own. The refiner is the
experiment: it sees one extra piece of evidence, the imagined consequence of
what the actor just proposed. Evaluation compares the two on identical initial
states, so the difference between them measures exactly what the world model
contributes.

Full details in [docs/architecture.md](docs/architecture.md).

---

## Installation

Dependencies are managed with [uv](https://docs.astral.sh/uv/). There is no
`requirements.txt`: `pyproject.toml` declares the compatible ranges and
`uv.lock` records the exact resolved versions, so every machine installs the
same thing.

### 1. This repository

```sh
# uv itself, once per machine
curl -LsSf https://astral.sh/uv/install.sh | sh

git clone https://github.com/cybernetic-m/viper_jepa.git
cd viper_jepa
uv sync
```

`uv sync` creates `.venv/`, installs the locked dependencies and the dev tools,
and installs this project in editable mode. It needs no pre-existing Python:
uv downloads the interpreter if the machine has none that fits.

Run anything through `uv run`, which keeps the environment in sync
automatically:

```sh
uv run python scripts/train_policy.py --help
uv run pytest tests/
uv run ruff check .
```

The rest of this README writes plain `python scripts/...`, which works once the
environment is active (`source .venv/bin/activate`); otherwise prefix the
command with `uv run`.

<details>
<summary>Day-to-day uv commands</summary>

| Command | What it does |
|---|---|
| `uv sync` | Make `.venv` match `uv.lock` exactly — adds, removes and downgrades |
| `uv run <cmd>` | Run inside the environment, syncing first if needed |
| `uv add <pkg>` | Add a dependency to `pyproject.toml`, re-lock and install |
| `uv remove <pkg>` | The inverse |
| `uv lock --upgrade` | Re-resolve within the declared ranges and refresh the lock |
| `uv sync --frozen` | Install from the lock without re-resolving (use in CI) |

**Commit `uv.lock`.** It is what makes a run reproducible; `pyproject.toml`
alone is not enough. Never edit it by hand — change `pyproject.toml` and
re-lock.

Coming from conda or pip? `uv sync` replaces
`conda create` + `pip install -r requirements.txt` + `pip install -e .`, and
the old `myenv` conda environment can be deleted once `.venv` works.

</details>

### 2. LIBERO

```sh
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
cd LIBERO && pip install -r requirements.txt && pip install -e . && cd ..
```

**PyTorch 2.6+ fix.** `torch.load` now defaults to `weights_only=True`, which
makes LIBERO fail with `UnpicklingError: Weights only load failed` when it
loads a task's pickled initial states. Apply the patched file:

```sh
cp patches/libero_benchmark_init.py LIBERO/libero/libero/benchmark/__init__.py
```

### 3. jepa-wms

The action-conditioned predictor lives here. It ships no packaging metadata, so
it is cloned rather than installed — `viper_jepa/third_party.py` finds it:

```sh
git clone https://github.com/facebookresearch/jepa-wms.git
```

`transformers` is already a declared dependency, so there is nothing else to
install here.

### 4. Pre-trained backbones

```sh
python scripts/download_models.py
```

Downloads V-JEPA 2 ViT-G, CLIP ViT-L and the action-conditioned predictor into
`checkpoints/`.

---

## Quickstart

```sh
# 1. Replay LIBERO demonstrations to produce the training frames
python scripts/resample_data.py --datasets libero_object

# 2. Drop the replays that failed to reproduce the original outcome
python scripts/clean_data.py --labels assets/cleaning_labels/libero_object.json

# 3. Train
python scripts/train_policy.py --datasets libero_object

# 4. Evaluate the actor, the refiner and their average in closed loop
python scripts/evaluate.py results/policy/<run>

# 5. Plot the curves and the success rates
python scripts/plot_metrics.py results/policy/<run>
```

### LIBERO datasets

Needed only for training. Inside the LIBERO clone:

```sh
python benchmark_scripts/download_libero_datasets.py --datasets libero_object
# if that fails:
python benchmark_scripts/download_libero_datasets.py --use-huggingface
```

| Suite | Size |
|---|---|
| `libero_10` | 13.7 GB |
| `libero_90` | 66.7 GB |
| `libero_goal` | 6.37 GB |
| `libero_object` | 7.44 GB |
| `libero_spatial` | 6.24 GB |

---

## Commands

| Command | What it does |
|---|---|
| `scripts/download_models.py` | Fetch the three pre-trained backbones |
| `scripts/resample_data.py` | Replay LIBERO demonstrations into training tensors |
| `scripts/clean_data.py` | Remove failed replays, by label file or by hand |
| `scripts/train_policy.py` | Train the policy |
| `scripts/train_predictor.py` | Pre-train the world model on LIBERO alone |
| `scripts/evaluate.py` | Closed-loop rollouts and success-rate reports |
| `scripts/plot_metrics.py` | Training curves and success-rate bar charts |

Every script has `--help`. Every configuration key has a matching flag:

```sh
python scripts/train_policy.py --num-epochs 50 --datasets libero_goal --no-mixed-precision
```

---

## Layout

```
pyproject.toml      dependencies, tooling config
uv.lock             exact resolved versions — commit this
configs/            model.json, training.json, paths.json
scripts/            one entry point per operation
src/viper_jepa/
  config.py         typed configuration + CLI overrides
  third_party.py    the only place that touches sys.path
  data/             datasets, resampling, cleaning
  models/           the policy, its encoders, token pooling
  training/         epoch loop, trainer, metrics, schedules
  evaluation/       LIBERO rollouts
  utils/            device/seed, video writing, plotting
tests/              smoke tests: no GPU, data or checkpoints needed
docs/               documentation
patches/            the LIBERO file to replace for PyTorch >= 2.6
assets/             human cleaning labels
```

Run the smoke tests with `uv run pytest tests/`. They need no GPU, no
datasets and no checkpoints, so they run anywhere in about a second.

---

## Documentation

| Document | Covers |
|---|---|
| [architecture.md](docs/architecture.md) | Components, data flow, tensor shapes, design rationale |
| [data.md](docs/data.md) | Resampling, cleaning, windowing, on-disk formats |
| [training.md](docs/training.md) | Objective, metrics, schedules, run outputs |
| [evaluation.md](docs/evaluation.md) | Closed-loop rollouts and the three policy heads |
| [configuration.md](docs/configuration.md) | Every key, its meaning and its default |

---

## Author

**Massimo Romano** — Master's thesis, Sapienza University of Rome

GitHub: [@cybernetic-m](https://github.com/cybernetic-m) ·
LinkedIn: [Massimo Romano](https://www.linkedin.com/in/massimo-romano-01/) ·
Website: [massimo-romano.com](https://www.massimo-romano.com)

## License

MIT — see [LICENSE](./LICENSE).
