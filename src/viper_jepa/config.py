"""Typed experiment configuration.

Configuration lives in three JSON files under ``configs/`` and is mirrored by
three dataclasses.  Every field can be overridden from the command line, so an
experiment is fully described by ``<json files> + <CLI flags>``.

The JSON payload of :meth:`ExperimentConfig.to_dict` is written next to every
checkpoint, which makes a training run reproducible and lets
``scripts/evaluate.py`` rebuild the exact architecture that produced it.
"""

from __future__ import annotations

import argparse
import json
import typing
import warnings
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

# Hugging Face identifiers of the three frozen/pre-trained backbones.  They are
# used both to download the weights and to locate them inside the checkpoints
# directory, so they are defined exactly once.
VJEPA_ENCODER_REPO = "facebook/vjepa2-vitg-fpc64-256"
CLIP_ENCODER_REPO = "openai/clip-vit-large-patch14"
VJEPA_PREDICTOR_FILE = "facebook/jepa-wms/vjepa2_ac_droid.pth.tar/vjepa2_ac_droid.pth.tar"

#: Token aggregation strategies accepted by the actor and the refiner.
AGGREGATION_MODES = ("CMA", "GAP", "MAX")

#: Loss-weighting schedules accepted by the training loop.
LOSS_WEIGHT_SCHEDULES = ("constant", "curriculum")

T = TypeVar("T", bound="_BaseConfig")


class _BaseConfig:
    """Mixin adding lenient JSON (de)serialisation to a dataclass."""

    @classmethod
    def from_dict(cls: type[T], data: dict[str, Any]) -> T:
        """Build a config from a dictionary, ignoring unknown keys.

        Tolerating unknown keys is deliberate: ``config.json`` files saved
        alongside older checkpoints contain fields that no longer exist
        (``policy``, ``finetuned_pred``, ``aggregation_mode``).  They are
        reported as a warning rather than raising, so old runs stay loadable.

        Args:
            data: Raw dictionary, typically decoded from JSON.

        Returns:
            An instance of the config class, with defaults for missing keys.
        """
        known = {f.name for f in fields(cls)}  # type: ignore[arg-type]
        unknown = sorted(set(data) - known)
        if unknown:
            warnings.warn(
                f"{cls.__name__}: ignoring unknown config keys {unknown}",
                stacklevel=2,
            )
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def from_json(cls: type[T], path: str | Path) -> T:
        """Load a config from a JSON file.

        Args:
            path: Path to the JSON file.

        Returns:
            An instance of the config class.
        """
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def to_dict(self) -> dict[str, Any]:
        """Return the config as a plain JSON-serialisable dictionary."""
        return {f.name: getattr(self, f.name) for f in fields(self)}  # type: ignore[arg-type]


@dataclass
class ModelConfig(_BaseConfig):
    """Architecture hyper-parameters of :class:`~viper_jepa.models.ActionJEPA`.

    Attributes:
        num_frames: Frames stacked as visual context. V-JEPA 2 consumes frames
            in tubelets of 2, so this must be even-sized for the predictor.
        action_chunk_size: Number of future actions predicted in one forward
            pass (action chunking).
        embed_dim: Width of the shared multimodal latent space.
        vision_dim: Output width of the V-JEPA 2 encoder (1408 for ViT-G).
        language_dim: Output width of the CLIP text encoder (768 for ViT-L).
        action_dim: Action size: 3 translation + 3 axis-angle + 1 gripper.
        joint_dim: Proprioception size (7 joint positions of the Franka arm).
        max_length: Token budget of the CLIP tokenizer.
        frozen_backbone: Freeze the vision and language encoders.
        aggregation_mode_actor: How observation tokens are pooled for the
            actor; one of :data:`AGGREGATION_MODES`.
        aggregation_mode_refiner: Same, for the predicted-future tokens fed to
            the refiner.
        transformer_layers: Decoder depth, shared by actor and refiner.
        transformer_heads: Attention heads per decoder layer.
        transformer_ff_dim: Feed-forward width inside a decoder layer.
        transformer_dropout: Dropout inside the decoder layers.
        mlp_hidden_dims: Hidden widths of the actor/refiner regression heads.
        mlp_dropout: Dropout inside the regression heads.
    """

    num_frames: int = 2
    action_chunk_size: int = 4
    embed_dim: int = 768
    vision_dim: int = 1408
    language_dim: int = 768
    action_dim: int = 7
    joint_dim: int = 7
    max_length: int = 77
    frozen_backbone: bool = True
    aggregation_mode_actor: str = "CMA"
    aggregation_mode_refiner: str = "GAP"
    transformer_layers: int = 6
    transformer_heads: int = 12
    transformer_ff_dim: int = 3072
    transformer_dropout: float = 0.1
    mlp_hidden_dims: list[int] = field(default_factory=lambda: [512, 256, 128])
    mlp_dropout: float = 0.1

    def __post_init__(self) -> None:
        """Reject invalid combinations early, at construction time."""
        for name in ("aggregation_mode_actor", "aggregation_mode_refiner"):
            mode = getattr(self, name)
            if mode not in AGGREGATION_MODES:
                raise ValueError(f"{name}={mode!r} is not one of {AGGREGATION_MODES}")
        if self.embed_dim % self.transformer_heads != 0:
            raise ValueError(
                f"embed_dim={self.embed_dim} must be divisible by transformer_heads={self.transformer_heads}"
            )


@dataclass
class TrainingConfig(_BaseConfig):
    """Optimisation and data-loading hyper-parameters.

    Attributes:
        num_epochs: Total epochs; also the period of the cosine LR decay.
        batch_size: Windows per optimisation step.
        learning_rate: Initial AdamW learning rate.
        datasets: LIBERO suites to train on, e.g. ``["libero_object"]``.
        task_ids: Task indices to keep inside each suite.
        mixed_precision: Run the forward pass in float16 on CUDA tensor cores.
        num_workers: DataLoader worker processes.
        prefetch_factor: Batches pre-loaded per worker.
        full_load_ram: Hold every demonstration in RAM. Much faster, but the
            whole split must fit in memory.
        loss_weight_schedule: How the actor/refiner loss weights evolve; one of
            :data:`LOSS_WEIGHT_SCHEDULES`.
        lambda_predictor: Fixed weight of the world-model consistency loss.
        train_split: Fraction of windows used for training.
        val_split: Fraction used for validation; the remainder is the test set.
        seed: Seed for ``torch``, ``numpy`` and ``random``.
    """

    num_epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 1e-4
    datasets: list[str] = field(default_factory=lambda: ["libero_object"])
    task_ids: list[int] = field(default_factory=lambda: list(range(10)))
    mixed_precision: bool = True
    num_workers: int = 8
    prefetch_factor: int = 4
    full_load_ram: bool = True
    loss_weight_schedule: str = "constant"
    lambda_predictor: float = 1.0
    train_split: float = 0.7
    val_split: float = 0.2
    seed: int = 46

    def __post_init__(self) -> None:
        """Reject invalid combinations early, at construction time."""
        if self.loss_weight_schedule not in LOSS_WEIGHT_SCHEDULES:
            raise ValueError(
                f"loss_weight_schedule={self.loss_weight_schedule!r} is not one of {LOSS_WEIGHT_SCHEDULES}"
            )
        if not 0.0 < self.train_split + self.val_split <= 1.0:
            raise ValueError("train_split + val_split must lie in (0, 1]")


@dataclass
class PathsConfig(_BaseConfig):
    """Filesystem layout of weights, datasets and outputs.

    Attributes:
        checkpoints_dir: Where the pre-trained backbones are downloaded.
        results_dir: Root of the per-run output directories.
        libero_datasets_dir: LIBERO's raw HDF5 demonstrations.
        resampled_data_dir: Output of ``scripts/resample_data.py``.
        libero_dir: Clone of the LIBERO repository.
        jepa_wms_dir: Clone of the ``jepa-wms`` repository, which provides the
            action-conditioned predictor and is not pip-installable.
    """

    checkpoints_dir: str = "./checkpoints"
    results_dir: str = "./results/policy"
    libero_datasets_dir: str = "./LIBERO/libero/datasets"
    resampled_data_dir: str = "./resampled_data"
    libero_dir: str = "./LIBERO"
    jepa_wms_dir: str = "./jepa-wms"

    @property
    def vjepa_encoder_path(self) -> str:
        """Local path of the V-JEPA 2 vision encoder weights."""
        return str(Path(self.checkpoints_dir) / VJEPA_ENCODER_REPO)

    @property
    def clip_encoder_path(self) -> str:
        """Local path of the CLIP text encoder weights."""
        return str(Path(self.checkpoints_dir) / CLIP_ENCODER_REPO)

    @property
    def vjepa_predictor_path(self) -> str:
        """Local path of the action-conditioned V-JEPA 2 predictor weights."""
        return str(Path(self.checkpoints_dir) / VJEPA_PREDICTOR_FILE)


@dataclass
class ExperimentConfig:
    """The three config sections bundled together.

    Attributes:
        model: Architecture hyper-parameters.
        training: Optimisation hyper-parameters.
        paths: Filesystem layout.
    """

    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)

    @classmethod
    def load(cls, configs_dir: str | Path = "configs") -> ExperimentConfig:
        """Load ``model.json``, ``training.json`` and ``paths.json``.

        Missing files fall back to the dataclass defaults, so a fresh clone
        runs without any configuration.

        Args:
            configs_dir: Directory holding the three JSON files.

        Returns:
            The fully populated experiment configuration.
        """
        directory = Path(configs_dir)
        sections: dict[str, Any] = {}
        for name, config_cls in (
            ("model", ModelConfig),
            ("training", TrainingConfig),
            ("paths", PathsConfig),
        ):
            path = directory / f"{name}.json"
            sections[name] = config_cls.from_json(path) if path.exists() else config_cls()
        return cls(**sections)

    def to_dict(self) -> dict[str, Any]:
        """Return the config in the layout stored next to each checkpoint.

        The ``{"training": ..., "model": ...}`` layout is kept for backward
        compatibility with the ``config.json`` of existing runs.
        """
        return {
            "training": self.training.to_dict(),
            "model": self.model.to_dict(),
            "paths": self.paths.to_dict(),
        }

    def save(self, path: str | Path) -> None:
        """Write the config as JSON.

        Args:
            path: Destination file, created with its parent directories.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=4), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Command-line overrides
# --------------------------------------------------------------------------- #

_SECTIONS: dict[str, type[_BaseConfig]] = {
    "model": ModelConfig,
    "training": TrainingConfig,
    "paths": PathsConfig,
}


def _field_specs(section: str) -> dict[str, tuple[type, type | None]]:
    """Map every field of a section to ``(type, element type)``.

    Args:
        section: One of ``"model"``, ``"training"`` or ``"paths"``.

    Returns:
        Dictionary keyed by field name; the element type is not ``None`` only
        for list-valued fields.
    """
    config_cls = _SECTIONS[section]
    hints = typing.get_type_hints(config_cls)
    specs: dict[str, tuple[type, type | None]] = {}
    for f in fields(config_cls):  # type: ignore[arg-type]
        hint = hints[f.name]
        if typing.get_origin(hint) is list:
            specs[f.name] = (list, typing.get_args(hint)[0])
        else:
            specs[f.name] = (hint, None)
    return specs


def add_config_arguments(
    parser: argparse.ArgumentParser,
    sections: tuple[str, ...] = ("model", "training", "paths"),
) -> None:
    """Add one CLI flag per config field.

    Flags are derived from the dataclasses, so a new config field becomes
    overridable without touching any argument parser.  Defaults are ``None``:
    only flags the user actually typed override the JSON files.

    Args:
        parser: Parser to extend.
        sections: Config sections to expose.
    """
    for section in sections:
        group = parser.add_argument_group(f"{section} config overrides")
        for name, (kind, element) in _field_specs(section).items():
            flag = f"--{name.replace('_', '-')}"
            if kind is bool:
                group.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
            elif kind is list:
                group.add_argument(flag, nargs="+", type=element, default=None)
            else:
                group.add_argument(flag, type=kind, default=None)


def apply_overrides(config: ExperimentConfig, args: argparse.Namespace) -> ExperimentConfig:
    """Apply the CLI flags that were explicitly provided.

    Args:
        config: Configuration loaded from JSON.
        args: Parsed arguments produced by a parser extended with
            :func:`add_config_arguments`.

    Returns:
        The same ``config`` object, mutated in place and re-validated.
    """
    for section in _SECTIONS:
        target = getattr(config, section)
        for name in _field_specs(section):
            value = getattr(args, name, None)
            if value is not None:
                setattr(target, name, value)
        if hasattr(target, "__post_init__"):
            target.__post_init__()
    return config
