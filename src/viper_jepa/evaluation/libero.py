"""Closed-loop evaluation of the policy in the LIBERO simulator.

Validation loss measures how well the policy imitates a demonstration; it says
little about whether the robot actually completes the task. This module runs
the policy in the loop — its own actions determine what it sees next — and
reports the only metric that matters: the success rate.

Three action sources can be compared on identical initial states:

* ``actor`` — the raw proposal, i.e. the baseline without the world model;
* ``refiner`` — the proposal corrected in light of the imagined future;
* ``average`` — the mean of the two, which trades the refiner's accuracy
  against the actor's stability.
"""

from __future__ import annotations

import os
from collections import deque
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from viper_jepa.data.resampling import ZERO_ACTION, build_env, capture_frame
from viper_jepa.third_party import ensure_libero
from viper_jepa.utils.video import save_video

ensure_libero()

from libero.libero import benchmark  # noqa: E402

#: Action sources that can be evaluated.
POLICY_HEADS = ("actor", "refiner", "average")


def select_action(
    actor_action: torch.Tensor,
    refiner_action: torch.Tensor,
    head: str,
) -> torch.Tensor:
    """Pick the action chunk produced by the requested head.

    Args:
        actor_action: Actor chunk, shape ``(B, chunk, action_dim)``.
        refiner_action: Refiner chunk, same shape.
        head: One of :data:`POLICY_HEADS`.

    Returns:
        Action chunk of the first batch element, shape ``(chunk, action_dim)``.

    Raises:
        ValueError: If ``head`` is unknown.
    """
    if head == "actor":
        return actor_action[0]
    if head == "refiner":
        return refiner_action[0]
    if head == "average":
        return (actor_action[0] + refiner_action[0]) / 2
    raise ValueError(f"unknown policy head {head!r}; expected one of {POLICY_HEADS}")


def rollout_episode(
    model: nn.Module,
    env,
    instruction: str,
    head: str,
    device: str,
    max_steps: int = 250,
    progress_desc: str | None = None,
) -> tuple[bool, list[np.ndarray]]:
    """Run one episode and report whether the task was completed.

    The policy emits a chunk of actions per inference; the whole chunk is
    executed open-loop before the next observation is encoded. This amortises
    the cost of the V-JEPA 2 backbone over several simulator steps.

    Args:
        model: The policy, already in eval mode on ``device``.
        env: A reset LIBERO environment with its initial state set.
        instruction: Natural-language task description.
        head: Action source, one of :data:`POLICY_HEADS`.
        device: Device the tensors are built on.
        max_steps: Step budget before the episode is declared a failure.
        progress_desc: Label for the progress bar; ``None`` hides it.

    Returns:
        Tuple ``(success, frames)`` where ``frames`` is the rendered episode.
    """
    frame_buffer: deque[np.ndarray] = deque(maxlen=model.num_frames)
    video_frames: list[np.ndarray] = []

    # Step the zero action to obtain a valid first observation, then fill the
    # visual context with copies of the initial scene.
    obs, _, _, _ = env.step(ZERO_ACTION)
    for _ in range(model.num_frames):
        obs, _, _, _ = env.step(ZERO_ACTION)
        frame_buffer.append(capture_frame(obs))

    progress = tqdm(total=max_steps, desc=progress_desc, leave=False, disable=progress_desc is None)
    step = 0
    success = False

    with torch.no_grad():
        while step < max_steps and not success:
            joint_input = torch.tensor(obs["robot0_joint_pos"]).unsqueeze(0).float().to(device)
            vision_input = (
                torch.from_numpy(np.stack(list(frame_buffer), axis=0)).byte().unsqueeze(0).to(device)
            )

            actor_action, refiner_action, _ = model(instruction, vision_input, joint_input)
            chunk = select_action(actor_action, refiner_action, head).cpu().numpy()

            for action in chunk:
                if step >= max_steps:
                    break
                obs, _, done, info = env.step(action)
                frame = capture_frame(obs)
                video_frames.append(frame)
                frame_buffer.append(frame)
                step += 1
                progress.update(1)
                if done or info.get("success", False):
                    success = True
                    break

    progress.close()
    return success, video_frames


def evaluate_suite(
    model: nn.Module,
    suite_name: str,
    head: str,
    device: str,
    output_dir: str,
    num_tasks: int | None = None,
    episodes_per_task: int = 50,
    max_steps: int = 250,
    max_videos_per_task: int = 4,
) -> dict[str, Any]:
    """Evaluate the policy on every task of a LIBERO suite.

    Episodes use LIBERO's stored initial states, so different heads and
    different checkpoints are compared on exactly the same starting conditions.

    Args:
        model: The policy, already in eval mode on ``device``.
        suite_name: LIBERO suite, e.g. ``"libero_goal"``.
        head: Action source, one of :data:`POLICY_HEADS`.
        device: Device to run inference on.
        output_dir: Directory for the videos of successful episodes.
        num_tasks: Tasks to evaluate; ``None`` means the whole suite.
        episodes_per_task: Episodes per task.
        max_steps: Step budget per episode.
        max_videos_per_task: Successful episodes recorded per task.

    Returns:
        Report with the overall success rate and a per-task breakdown.
    """
    task_suite = benchmark.get_benchmark_dict()[suite_name]()
    num_tasks = min(num_tasks or task_suite.get_num_tasks(), task_suite.get_num_tasks())

    report: dict[str, Any] = {
        "benchmark_name": suite_name,
        "policy_head": head,
        "episodes_per_task": episodes_per_task,
        "max_steps": max_steps,
        "tasks": {},
    }
    total_successes = 0

    for task_id in range(num_tasks):
        task = task_suite.get_task(task_id)
        print(f"\n{'=' * 70}\n[{head}] Task {task_id}: {task.language}\n{'=' * 70}")

        env = build_env(task)
        initial_states = task_suite.get_task_init_states(task_id)
        video_dir = os.path.join(output_dir, f"task_{task_id}", f"{head}_videos")

        successes = 0
        videos_saved = 0
        try:
            for episode in range(episodes_per_task):
                env.reset()
                env.set_init_state(initial_states[episode])

                success, frames = rollout_episode(
                    model=model,
                    env=env,
                    instruction=task.language,
                    head=head,
                    device=device,
                    max_steps=max_steps,
                    progress_desc=f"Ep {episode + 1}/{episodes_per_task}",
                )

                if success:
                    successes += 1
                    print(f"  episode {episode + 1:02d}: success")
                    if videos_saved < max_videos_per_task and frames:
                        save_video(
                            frames,
                            os.path.join(video_dir, f"{head}_success_ep{episode + 1:02d}.mp4"),
                        )
                        videos_saved += 1
                else:
                    print(f"  episode {episode + 1:02d}: failure")
        finally:
            env.close()

        success_rate = 100.0 * successes / episodes_per_task
        total_successes += successes
        report["tasks"][str(task_id)] = {
            "task_id": task_id,
            "name": task.name,
            "description": task.language,
            "success_count": successes,
            "total_episodes": episodes_per_task,
            "success_rate_percentage": success_rate,
        }
        print(f"\n[{head}] Task {task_id}: {successes}/{episodes_per_task} ({success_rate:.1f}%)")

    total_episodes = num_tasks * episodes_per_task
    report["global_success_count"] = total_successes
    report["total_episodes"] = total_episodes
    report["overall_success_rate"] = 100.0 * total_successes / total_episodes
    return report
