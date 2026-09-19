"""Sliding-window dataset over resampled LIBERO demonstrations."""

from __future__ import annotations

import glob
import os
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


class PolicyDataset(Dataset):
    """One training sample per timestep of every selected demonstration.

    A sample is a window of ``num_frames`` frames ending at the current step,
    the joint state at that step, and the next ``action_chunk_size`` actions.
    Windows that would run past either end of a demonstration are padded by
    repeating the boundary element, so every timestep yields a usable sample.

    Args:
        root: Directory produced by ``scripts/resample_data.py``.
        datasets: LIBERO suites to include, e.g. ``["libero_object"]``.
        task_ids: Task indices to include inside each suite.
        num_frames: Frames of visual context per sample.
        action_chunk_size: Future actions predicted per sample.
        full_load_ram: Keep every demonstration in RAM. Much faster, at the
            cost of holding the whole split in memory.

    Raises:
        FileNotFoundError: If the selection matches no demonstration file.
    """

    def __init__(
        self,
        root: str,
        datasets: list[str],
        task_ids: list[int],
        num_frames: int,
        action_chunk_size: int,
        full_load_ram: bool = False,
    ) -> None:
        super().__init__()

        self.num_frames = num_frames
        self.action_chunk_size = action_chunk_size
        self.full_load_ram = full_load_ram

        self.file_paths: list[str] = []
        for dataset in datasets:
            for task_id in task_ids:
                pattern = os.path.join(root, dataset, str(task_id), "data", "*.pt")
                self.file_paths.extend(glob.glob(pattern))
        self.file_paths.sort()

        if not self.file_paths:
            raise FileNotFoundError(
                f"No demonstration found under {root} for datasets={datasets} "
                f"and task_ids={task_ids}. Run 'python scripts/resample_data.py' first."
            )

        # (demo index, timestep) pairs: the flat index space of the dataset.
        self.window_indices: list[tuple[int, int]] = []
        self.loaded_demos: list[dict[str, Any]] = []

        for demo_index, path in enumerate(tqdm(self.file_paths, desc="Indexing dataset")):
            demo = torch.load(path, map_location="cpu", weights_only=False)
            if self.full_load_ram:
                self.loaded_demos.append(demo)
            self.window_indices.extend((demo_index, step) for step in range(demo["frames"].shape[0]))

    def __len__(self) -> int:
        """Return the number of windows, i.e. the number of training samples."""
        return len(self.window_indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Build the sample at ``index``.

        Args:
            index: Flat window index.

        Returns:
            Dictionary with:

            * ``vision_input`` — ``uint8`` frames ``(num_frames, H, W, 3)``
            * ``text_input`` — the task instruction
            * ``joint_input`` — joint positions ``(joint_dim,)``
            * ``action_seq_target`` — actions ``(action_chunk_size, action_dim)``
            * ``vision_target`` — next frame ``(1, H, W, 3)``, the target of the
              world-model consistency loss
        """
        demo_index, step = self.window_indices[index]
        demo = self.loaded_demos[demo_index] if self.full_load_ram else self._load(demo_index)

        frames = demo["frames"]
        actions = demo["actions"].float()
        joint_states = demo["joint_states"].float()

        vision_input = _frame_window(frames, step, self.num_frames)
        # Clamped at the last frame: the final step has no successor.
        next_step = min(step + 1, frames.shape[0] - 1)
        vision_target = frames[next_step : next_step + 1]

        return {
            "vision_input": torch.from_numpy(vision_input).byte().clone(),
            "text_input": demo["text_instruction"],
            "joint_input": joint_states[step],
            "action_seq_target": _action_chunk(actions, step, self.action_chunk_size),
            "vision_target": torch.from_numpy(vision_target).byte().clone(),
        }

    def _load(self, demo_index: int) -> dict[str, Any]:
        """Read one demonstration from disk.

        Args:
            demo_index: Index into :attr:`file_paths`.

        Returns:
            The demonstration dictionary.
        """
        return torch.load(self.file_paths[demo_index], map_location="cpu", weights_only=False)


def _frame_window(frames: np.ndarray, step: int, num_frames: int) -> np.ndarray:
    """Take the ``num_frames`` frames ending at ``step``, padding at the start.

    Near the beginning of a demonstration there is not enough history, so the
    first frame is repeated to keep the window size constant.

    Args:
        frames: All frames of the demonstration, shape ``(T, H, W, 3)``.
        step: Index of the last frame of the window.
        num_frames: Desired window size.

    Returns:
        Array of shape ``(num_frames, H, W, 3)``.
    """
    start = step - num_frames + 1
    if start >= 0:
        return frames[start : step + 1]

    available = frames[: step + 1]
    padding = np.repeat(frames[0:1], num_frames - available.shape[0], axis=0)
    return np.concatenate([padding, available], axis=0)


def _action_chunk(actions: torch.Tensor, step: int, chunk_size: int) -> torch.Tensor:
    """Take ``chunk_size`` actions from ``step``, padding at the end.

    Near the end of a demonstration the chunk would run out of actions, so the
    last available action is repeated — a "hold still" target.

    Args:
        actions: All actions of the demonstration, shape ``(T, action_dim)``.
        step: Index of the first action of the chunk.
        chunk_size: Desired chunk length.

    Returns:
        Tensor of shape ``(chunk_size, action_dim)``.
    """
    chunk = actions[step : step + chunk_size]
    if chunk.shape[0] == chunk_size:
        return chunk

    # ``chunk`` is empty when ``step`` is past the last action, which happens
    # because frames outnumber actions by one; fall back to the last action.
    last = chunk[-1:] if chunk.shape[0] > 0 else actions[-1:]
    padding = last.repeat(chunk_size - chunk.shape[0], 1)
    return torch.cat([chunk, padding], dim=0)
