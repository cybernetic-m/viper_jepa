# Documentation

VIPER-JEPA is a vision-language-action policy that refines its own actions with
a V-JEPA 2 world model, evaluated on the [LIBERO](https://libero-project.github.io/)
manipulation benchmark.

| Document | What it covers |
|---|---|
| [architecture.md](architecture.md) | The model: components, data flow, tensor shapes, design rationale |
| [data.md](data.md) | From LIBERO's HDF5 files to training batches: resampling, cleaning, windowing |
| [training.md](training.md) | The objective, the metrics, the schedules, what a run writes to disk |
| [evaluation.md](evaluation.md) | Closed-loop rollouts, the three policy heads, success-rate reports |
| [configuration.md](configuration.md) | Every configuration key, its meaning and its default |
| [plan.md](plan.md) | The refactoring plan this layout came from (Italian) |

## Repository layout

```
pyproject.toml  dependencies and tooling config (no requirements.txt)
uv.lock         exact resolved versions, committed for reproducibility
configs/      three JSON files: model, training, paths
scripts/      one command-line entry point per operation
src/viper_jepa/
  config.py       typed configuration and CLI overrides
  third_party.py  the only place that touches sys.path
  data/           datasets, resampling, cleaning
  models/         the policy, its encoders, token pooling
  training/       epoch loop, trainer, metrics, schedules
  evaluation/     LIBERO rollouts
  utils/          device/seed, video writing, plotting
tests/        smoke tests that need no GPU, data or checkpoints
patches/      the LIBERO file that must be replaced for PyTorch >= 2.6
assets/       human cleaning labels
```

## Environment

Managed with [uv](https://docs.astral.sh/uv/): `uv sync` builds `.venv` from
`uv.lock`, `uv run <cmd>` executes inside it. Dependency ranges live in
`pyproject.toml`; the lock file is what pins exact versions. See the README for
the full setup, including the two repositories that are cloned rather than
installed (LIBERO and jepa-wms).

## The short version

1. **Download** the three frozen backbones — V-JEPA 2 ViT-G, CLIP ViT-L, and the
   action-conditioned V-JEPA 2 predictor.
2. **Resample** LIBERO demonstrations by replaying them in the simulator; this
   is what produces the frames, which the raw files do not contain.
3. **Clean** the replays, because a replay does not always reproduce the
   original outcome.
4. **Train** the policy: an actor proposes an action chunk, the world model
   imagines its effect, a refiner corrects the chunk.
5. **Evaluate** in closed loop and compare the actor, the refiner and their
   average on identical initial states.
