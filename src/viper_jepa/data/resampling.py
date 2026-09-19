"""Turn LIBERO's raw HDF5 demonstrations into ready-to-train tensors.

LIBERO ships demonstrations as simulator states and actions, not as images.
To obtain the frames the policy trains on, every demonstration is *replayed*
in the simulator: the recorded initial state is restored, the recorded actions
are stepped one by one, and the rendered camera image is captured at each step.

This is why the step is called resampling rather than conversion — the frames
are produced here, they do not exist in the source files.

Output layout::

    <output_dir>/<suite>/<task_id>/
    ├── data/task_<id>_demo_<n>.pt   # frames, instruction, joints, actions
    ├── gifs/task_<id>_demo_<n>.gif  # captioned preview, for visual review
    └── info.json                    # task name and instruction
"""

from __future__ import annotations

import json
import os

import h5py
import numpy as np
import torch
from tqdm import tqdm

from viper_jepa.third_party import ensure_libero
from viper_jepa.utils.video import save_gif

ensure_libero()

from libero.libero import benchmark  # noqa: E402
from libero.libero.envs.env_wrapper import ControlEnv  # noqa: E402
from libero.libero.utils import get_libero_path  # noqa: E402

#: Rendering resolution; must match the 256x256 input of the V-JEPA 2 encoder.
IMAGE_SIZE = 256

#: Action that holds the robot still, used to capture the initial frame.
ZERO_ACTION = [0.0] * 7


def build_env(task, camera_size: int = IMAGE_SIZE, render_camera: str = "agentview") -> ControlEnv:
    """Create an offscreen LIBERO environment for a task.

    Args:
        task: Task object obtained from a LIBERO benchmark suite.
        camera_size: Width and height of the rendered frames.
        render_camera: Camera the frames are rendered from.

    Returns:
        A seeded, offscreen-rendering control environment.
    """
    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = ControlEnv(
        bddl_file_name=bddl_file,
        camera_heights=camera_size,
        camera_widths=camera_size,
        camera_names=[render_camera],
        render_camera=render_camera,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        controller="OSC_POSE",
        control_freq=20,
    )
    env.seed(0)
    return env


def capture_frame(obs: dict) -> np.ndarray:
    """Extract the agent-view image from an observation.

    MuJoCo renders with the origin at the bottom-left, so the image is flipped
    vertically to obtain the usual top-left convention.

    Args:
        obs: Observation dictionary returned by the environment.

    Returns:
        A ``uint8`` RGB frame.
    """
    return np.flip(obs["agentview_image"], axis=0).copy()


def resample_task(
    hdf5_path: str,
    output_dir: str,
    task_id: int,
    suite_name: str,
    save_gifs: bool = True,
) -> str:
    """Replay every demonstration of one task and save frames, joints and actions.

    Args:
        hdf5_path: Raw LIBERO demonstration file for the task.
        output_dir: Root of the resampled dataset.
        task_id: Index of the task inside its suite.
        suite_name: LIBERO suite, e.g. ``"libero_object"``.
        save_gifs: Also write a captioned GIF per demonstration, useful for the
            manual cleaning pass.

    Returns:
        Path of the task directory that was written.

    Raises:
        FileNotFoundError: If ``hdf5_path`` does not exist.
    """
    if not os.path.exists(hdf5_path):
        raise FileNotFoundError(
            f"Demonstration file {hdf5_path} not found. Download the LIBERO datasets with "
            "'python benchmark_scripts/download_libero_datasets.py' inside the LIBERO clone."
        )

    task = benchmark.get_benchmark_dict()[suite_name]().get_task(task_id)

    task_dir = os.path.join(output_dir, suite_name, str(task_id))
    data_dir = os.path.join(task_dir, "data")
    gif_dir = os.path.join(task_dir, "gifs")
    os.makedirs(data_dir, exist_ok=True)
    if save_gifs:
        os.makedirs(gif_dir, exist_ok=True)

    env = build_env(task)
    try:
        with h5py.File(hdf5_path, "r") as handle:
            problem_info = json.loads(handle["data"].attrs["problem_info"])
            instruction = problem_info["language_instruction"]
            demos = handle["data"]

            for demo_id in tqdm(sorted(demos.keys()), desc=f"Task {task_id}: {task.name}"):
                demo = demos[demo_id]
                frames, joint_states, executed_actions = _replay(
                    env, demo["states"][:], demo["actions"][:].tolist()
                )

                torch.save(
                    {
                        "frames": np.array(frames, dtype=np.uint8),
                        "text_instruction": instruction,
                        "joint_states": torch.from_numpy(np.array(joint_states)).float(),
                        "actions": torch.tensor(executed_actions, dtype=torch.float32),
                    },
                    os.path.join(data_dir, f"task_{task_id}_{demo_id}.pt"),
                )

                if save_gifs:
                    save_gif(
                        frames,
                        os.path.join(gif_dir, f"task_{task_id}_{demo_id}.gif"),
                        caption=instruction,
                    )
    finally:
        env.close()

    with open(os.path.join(task_dir, "info.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {str(task_id): task.name, "text_instruction": instruction},
            handle,
            indent=4,
        )

    return task_dir


def _replay(
    env: ControlEnv,
    states: np.ndarray,
    actions: list[list[float]],
) -> tuple[list[np.ndarray], list[np.ndarray], list[list[float]]]:
    """Replay one demonstration and record what the robot saw and did.

    Args:
        env: Environment to replay in.
        states: Recorded simulator states; only the first one is used, as the
            rest is reproduced by stepping the actions.
        actions: Recorded actions.

    Returns:
        Tuple ``(frames, joint_states, executed_actions)``. There is one more
        frame and joint state than action, because the initial observation is
        captured before any action is applied.
    """
    env.reset()
    env.set_init_state(states[0])

    obs, _, _, _ = env.step(ZERO_ACTION)
    frames = [capture_frame(obs)]
    joint_states = [obs["robot0_joint_pos"]]
    executed_actions: list[list[float]] = []

    for action in actions:
        obs, _, done, _ = env.step(action)
        frames.append(capture_frame(obs))
        joint_states.append(obs["robot0_joint_pos"])
        executed_actions.append(action)
        if done:
            break

    return frames, joint_states, executed_actions
