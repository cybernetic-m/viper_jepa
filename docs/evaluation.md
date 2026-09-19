# Evaluation

```sh
python scripts/evaluate.py results/policy/2026_06_27__18_08
python scripts/evaluate.py <run_dir> --heads actor refiner --episodes-per-task 20
python scripts/evaluate.py <run_dir> --suite libero_goal --num-tasks 10
```

## Why closed loop

Validation loss measures imitation of a demonstration. It does not measure
whether the robot completes the task, and the two come apart: a policy can
track a demonstration closely and still never close the gripper at the right
moment.

Evaluation therefore runs the policy **in the loop** — its own actions decide
what it sees next, so errors compound the way they do in deployment — and
reports the success rate.

## The three heads

The same checkpoint is rolled out from three different action sources:

| Head | Action | What it tells you |
|---|---|---|
| `actor` | `actor_action` | The baseline: the policy without the world model |
| `refiner` | `refiner_action` | The effect of refining against the imagined future |
| `average` | `(actor + refiner) / 2` | Trades the refiner's accuracy for the actor's stability |

`actor` is the control condition. The gap between `actor` and `refiner` is the
measurement the architecture exists to make, which is why they must be compared
on identical initial states — and they are: LIBERO's stored initial states are
replayed for every head.

## How an episode runs

1. The environment is reset and its initial state restored from LIBERO.
2. Zero actions are stepped to fill the visual buffer with the initial scene.
3. The policy emits a chunk of `action_chunk_size` actions.
4. The **whole chunk is executed open-loop**, then the buffer is re-encoded.
   This amortises the cost of the V-JEPA 2 backbone over several simulator
   steps — it is why action chunking is worth the loss of reactivity.
5. The episode ends on success or after `--max-steps` (250 by default).

## Output

Per head, written into the run directory:

```
<run_dir>/
├── <suite>_<head>_metrics.json   # overall and per-task success rates
├── task_<id>/<head>_videos/*.mp4 # up to 4 successful episodes per task
└── <suite>_success_rates.png     # grouped bar chart comparing the heads
```

The report has this shape:

```json
{
  "benchmark_name": "libero_goal",
  "policy_head": "refiner",
  "episodes_per_task": 50,
  "overall_success_rate": 82.4,
  "global_success_count": 412,
  "total_episodes": 500,
  "tasks": { "0": { "success_rate_percentage": 54.0, "...": "..." } }
}
```

## Cost

A full evaluation is 10 tasks x 50 episodes x up to 250 steps **per head** —
about 125,000 simulator steps with a ViT-G forward every `action_chunk_size`
steps. Use `--num-tasks` and `--episodes-per-task` while iterating, and the
full grid only for final numbers.
