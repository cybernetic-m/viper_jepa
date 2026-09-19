"""Dataset for the standalone pre-training of the world model.

Each sample is a ``(current tubelet, next tubelet, action)`` triple: the
predictor learns to map the latent state of two frames plus the action taken
to the latent state of the following two frames.
"""

from __future__ import annotations

import glob
import os
from collections.abc import Callable
from typing import Any

import torch
from torch.utils.data import Dataset
from tqdm import tqdm

#: Frames consumed per V-JEPA 2 tubelet.
FRAMES_PER_TUBELET = 2


class PredictorDataset(Dataset):
    """Consecutive tubelet pairs taken from resampled demonstrations.

    Every demonstration is held in RAM: the predictor is trained on a handful
    of tasks, and reloading tubelets from disk dominates the step time.

    Args:
        root: Directory produced by ``scripts/resample_data.py``.
        datasets: LIBERO suites to include.
        task_ids: Task indices to include inside each suite.
        preprocess_fn: Optional frame preprocessor, typically
            :meth:`~viper_jepa.models.encoders.vjepa.VJEPAEncoder.preprocess_frames`.
            Applying it here moves normalisation into the DataLoader workers.

    Raises:
        FileNotFoundError: If the selection matches no demonstration file.
    """

    def __init__(
        self,
        root: str,
        datasets: list[str],
        task_ids: list[int],
        preprocess_fn: Callable[..., torch.Tensor] | None = None,
    ) -> None:
        super().__init__()

        self.preprocess_fn = preprocess_fn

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

        self.demos: list[dict[str, Any]] = []
        self.window_indices: list[tuple[int, int]] = []

        # A window needs two tubelets, hence 2 * FRAMES_PER_TUBELET frames.
        window = 2 * FRAMES_PER_TUBELET
        for demo_index, path in enumerate(tqdm(self.file_paths, desc="Indexing dataset")):
            demo = torch.load(path, map_location="cpu", weights_only=False)
            self.demos.append(demo)
            steps = demo["frames"].shape[0]
            self.window_indices.extend((demo_index, start) for start in range(steps - window))

    def __len__(self) -> int:
        """Return the number of tubelet pairs."""
        return len(self.window_indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Build the sample at ``index``.

        Args:
            index: Flat window index.

        Returns:
            Dictionary with ``frames_current``, ``frames_next`` and ``action``.
        """
        demo_index, start = self.window_indices[index]
        demo = self.demos[demo_index]

        frames = demo["frames"]
        frames_current = frames[start : start + FRAMES_PER_TUBELET]
        frames_next = frames[start + FRAMES_PER_TUBELET : start + 2 * FRAMES_PER_TUBELET]

        if self.preprocess_fn is not None:
            frames_current = self.preprocess_fn(frames_current, device="cpu").squeeze(0)
            frames_next = self.preprocess_fn(frames_next, device="cpu").squeeze(0)

        return {
            "frames_current": frames_current,
            "frames_next": frames_next,
            "action": demo["actions"].float()[start],
        }
