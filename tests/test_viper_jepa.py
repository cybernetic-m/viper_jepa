"""Smoke tests that need neither a GPU, nor the datasets, nor the checkpoints.

They cover the pure logic that is easy to break silently while refactoring:
config round-trips, loss-weight schedules, token aggregation, the boundary
padding of the dataset, and the metric helpers.

Run with ``pytest tests/`` or directly with ``python tests/test_viper_jepa.py``.
Tests whose dependencies are missing are skipped rather than failed.
"""

from __future__ import annotations

import json
import sys
import tempfile
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from viper_jepa.config import (  # noqa: E402
    ExperimentConfig,
    ModelConfig,
    PathsConfig,
    TrainingConfig,
)
from viper_jepa.training.schedules import get_loss_weights  # noqa: E402

try:
    import numpy as np
    import torch

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the environment
    TORCH_AVAILABLE = False


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


def test_config_roundtrip() -> None:
    """A config survives a JSON round-trip unchanged."""
    original = ModelConfig(embed_dim=512, transformer_heads=8, mlp_hidden_dims=[64, 32])
    assert ModelConfig.from_dict(original.to_dict()) == original


def test_config_ignores_legacy_keys() -> None:
    """Keys from older checkpoints are dropped with a warning, not an error."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        config = ModelConfig.from_dict({"embed_dim": 768, "policy": "transformer", "finetuned_pred": False})
    assert config.embed_dim == 768
    assert len(caught) == 1
    assert "policy" in str(caught[0].message)


def test_config_validation() -> None:
    """Invalid aggregation modes and head counts are rejected at construction."""
    for kwargs in (
        {"aggregation_mode_actor": "NOPE"},
        {"embed_dim": 100, "transformer_heads": 12},
    ):
        try:
            ModelConfig(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"ModelConfig({kwargs}) should have raised")

    try:
        TrainingConfig(loss_weight_schedule="nonsense")
    except ValueError:
        pass
    else:
        raise AssertionError("TrainingConfig should reject an unknown schedule")


def test_backbone_paths_derive_from_checkpoints_dir() -> None:
    """Backbone paths follow the configured checkpoints directory."""
    paths = PathsConfig(checkpoints_dir="/weights")
    assert paths.vjepa_encoder_path.startswith("/weights/facebook/")
    assert paths.clip_encoder_path.startswith("/weights/openai/")
    assert paths.vjepa_predictor_path.endswith(".pth.tar")


def test_experiment_config_save_layout() -> None:
    """The saved config keeps the layout that evaluation reads back."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "config.json"
        ExperimentConfig().save(path)
        saved = json.loads(path.read_text())

    assert set(saved) == {"training", "model", "paths"}
    assert saved["model"]["embed_dim"] == ModelConfig().embed_dim
    # Evaluation rebuilds the architecture from exactly these two keys.
    assert ModelConfig.from_dict(saved["model"]) == ModelConfig()


def test_defaults_match_shipped_configs() -> None:
    """The JSON files in configs/ agree with the dataclass defaults."""
    configs_dir = Path(__file__).resolve().parents[1] / "configs"
    if not configs_dir.exists():  # pragma: no cover
        return
    loaded = ExperimentConfig.load(configs_dir)
    assert loaded.model == ModelConfig()
    assert loaded.training == TrainingConfig()
    assert loaded.paths == PathsConfig()


# --------------------------------------------------------------------------- #
# Loss-weight schedules
# --------------------------------------------------------------------------- #


def test_constant_schedule_is_flat() -> None:
    """The default schedule reproduces the previously hard-coded weights."""
    for epoch in (0, 50, 99):
        assert get_loss_weights("constant", epoch, 100) == (1.0, 1.0)


def test_curriculum_schedule_shifts_to_refiner() -> None:
    """The curriculum ramps the refiner up and the actor down, then holds."""
    start = get_loss_weights("curriculum", 0, 100)
    middle = get_loss_weights("curriculum", 30, 100)
    end = get_loss_weights("curriculum", 99, 100)

    assert start == (1.0, 0.5)
    assert start[1] < middle[1] < end[1]
    assert start[0] >= middle[0] >= end[0]
    assert end == (0.5, 2.0)


def test_unknown_schedule_raises() -> None:
    """An unknown schedule name fails loudly."""
    try:
        get_loss_weights("nonsense", 0, 10)
    except ValueError:
        return
    raise AssertionError("an unknown schedule should raise")


# --------------------------------------------------------------------------- #
# Token aggregation
# --------------------------------------------------------------------------- #


def test_aggregation_modes() -> None:
    """Every mode pools (B, N, D) into (B, 1, D) with the expected semantics."""
    if not TORCH_AVAILABLE:
        return
    from viper_jepa.models.aggregation import aggregate_tokens

    tokens = torch.randn(4, 16, 8)
    query = torch.randn(4, 1, 8)

    for mode in ("CMA", "GAP", "MAX"):
        pooled = aggregate_tokens(tokens, mode, query=query)
        assert pooled.shape == (4, 1, 8)

    assert torch.allclose(aggregate_tokens(tokens, "GAP"), tokens.mean(dim=1, keepdim=True))
    assert torch.allclose(aggregate_tokens(tokens, "MAX"), tokens.max(dim=1, keepdim=True)[0])

    # CMA is a convex combination, so it cannot leave the tokens' range.
    pooled = aggregate_tokens(tokens, "CMA", query=query)
    assert bool((pooled <= tokens.max(dim=1, keepdim=True)[0] + 1e-5).all())
    assert bool((pooled >= tokens.min(dim=1, keepdim=True)[0] - 1e-5).all())

    for bad_call in (
        lambda: aggregate_tokens(tokens, "CMA"),
        lambda: aggregate_tokens(tokens, "UNKNOWN"),
    ):
        try:
            bad_call()
        except ValueError:
            continue
        raise AssertionError("aggregate_tokens should have raised")


# --------------------------------------------------------------------------- #
# Dataset windowing
# --------------------------------------------------------------------------- #


def test_frame_window_pads_at_the_start() -> None:
    """Early timesteps repeat the first frame to keep the window size fixed."""
    if not TORCH_AVAILABLE:
        return
    from viper_jepa.data.policy_dataset import _frame_window

    frames = np.arange(5 * 2 * 2 * 3, dtype=np.uint8).reshape(5, 2, 2, 3)

    window = _frame_window(frames, step=0, num_frames=3)
    assert window.shape == (3, 2, 2, 3)
    assert np.array_equal(window[0], frames[0])
    assert np.array_equal(window[1], frames[0])
    assert np.array_equal(window[2], frames[0])

    window = _frame_window(frames, step=3, num_frames=3)
    assert np.array_equal(window, frames[1:4])


def test_action_chunk_pads_at_the_end() -> None:
    """Late timesteps repeat the last action instead of running out."""
    if not TORCH_AVAILABLE:
        return
    from viper_jepa.data.policy_dataset import _action_chunk

    actions = torch.arange(5 * 7, dtype=torch.float32).reshape(5, 7)

    assert torch.equal(_action_chunk(actions, 0, 4), actions[0:4])

    chunk = _action_chunk(actions, 3, 4)
    assert chunk.shape == (4, 7)
    assert torch.equal(chunk[0], actions[3])
    assert all(torch.equal(chunk[i], actions[4]) for i in range(1, 4))

    # Past the last action: frames outnumber actions by one.
    chunk = _action_chunk(actions, 5, 4)
    assert chunk.shape == (4, 7)
    assert all(torch.equal(row, actions[-1]) for row in chunk)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def test_action_metrics_are_zero_on_a_perfect_prediction() -> None:
    """A perfect prediction gives zero error and unit orientation similarity."""
    if not TORCH_AVAILABLE:
        return
    from viper_jepa.training.metrics import MetricAccumulator, action_metrics

    target = torch.randn(3, 4, 7)
    metrics = action_metrics(target, target, "actor")

    assert set(metrics) == {"actor_mae_xyz", "actor_mae_gripper", "actor_cosim_ori"}
    assert metrics["actor_mae_xyz"] == 0.0
    assert metrics["actor_mae_gripper"] == 0.0
    assert abs(metrics["actor_cosim_ori"] - 1.0) < 1e-5

    # Actor and refiner must be measured against their own predictions: this
    # regression test guards the bug that made them report identical numbers.
    other = action_metrics(torch.zeros_like(target) + 5.0, target, "refiner")
    assert other["refiner_mae_xyz"] > 0.0

    accumulator = MetricAccumulator()
    assert accumulator.average() == {}
    accumulator.update({"loss": 1.0})
    accumulator.update({"loss": 3.0})
    assert accumulator.average() == {"loss": 2.0}


def test_mlp_shapes() -> None:
    """The regression head maps embeddings to actions."""
    if not TORCH_AVAILABLE:
        return
    from viper_jepa.models.encoders.mlp import MLP

    head = MLP(input_dim=16, hidden_dims=[8, 4], output_dim=7, dropout=0.1)
    assert head(torch.randn(5, 16)).shape == (5, 7)


if __name__ == "__main__":
    if not TORCH_AVAILABLE:
        print("torch is not installed: only the dependency-free tests will run\n")

    passed = failed = 0
    for name, function in sorted(globals().items()):
        if not name.startswith("test_") or not callable(function):
            continue
        try:
            function()
            print(f"PASS  {name}")
            passed += 1
        except AssertionError as error:
            print(f"FAIL  {name}: {error}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
