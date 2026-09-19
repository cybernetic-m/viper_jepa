# Data pipeline

```
LIBERO *.hdf5  ──resample──►  resampled_data/  ──clean──►  training set
 (states +                     (frames +                    (failed replays
  actions)                      joints +                     moved aside)
                                actions)
                                    │
                                    └──PolicyDataset──► sliding windows
```

## 1. Resampling

```sh
python scripts/resample_data.py --datasets libero_object libero_goal
```

LIBERO ships demonstrations as **simulator states and actions, not images**. To
obtain the frames the policy trains on, each demonstration is *replayed*: the
recorded initial state is restored, the recorded actions are stepped one by
one, and the agent-view camera is captured at every step.

That is why this step is called resampling rather than conversion — the frames
are produced here.

Output layout:

```
resampled_data/<suite>/<task_id>/
├── data/task_<id>_demo_<n>.pt    # the training tensors
├── gifs/task_<id>_demo_<n>.gif   # captioned preview, used by the cleaning tool
└── info.json                     # task name, instruction, cleaning stats
```

Each `.pt` file holds:

| Key | Type | Shape | Notes |
|---|---|---|---|
| `frames` | `uint8` array | `(T, 256, 256, 3)` | Flipped vertically: MuJoCo renders bottom-up |
| `text_instruction` | `str` | — | Identical for every demo of a task |
| `joint_states` | `float32` tensor | `(T, 7)` | Franka joint positions |
| `actions` | `float32` tensor | `(T-1, 7)` | 3 translation + 3 axis-angle + 1 gripper |

`actions` is one shorter than `frames`: the first frame is captured before any
action is applied. The dataset handles the mismatch at the boundary.

Resampling is idempotent — a task with its full 50 demonstrations is skipped
unless `--force` is passed. Whole suites take hours, so this matters.

## 2. Cleaning

A replay does not always reproduce the original outcome: small numerical
differences accumulate and the robot can miss the object entirely. Training on
those replays teaches the policy to fail.

Apply the labels shipped with the repository:

```sh
python scripts/clean_data.py --labels assets/cleaning_labels/libero_goal.json
```

Or review a new suite yourself — the GIF of each demonstration loops until you
press `s` (keep), `f` (reject) or `q` (quit), and progress is saved after every
verdict so the review can be resumed:

```sh
python scripts/clean_data.py --interactive
```

Rejected demonstrations are **moved** to a sibling `fail/` directory, never
deleted, so a wrong label can be undone.

## 3. Windowing

`PolicyDataset` yields **one sample per timestep** of every demonstration.

| Key | Shape | Meaning |
|---|---|---|
| `vision_input` | `(num_frames, 256, 256, 3)` | Window ending at the current step |
| `text_input` | `str` | Task instruction |
| `joint_input` | `(7,)` | Joint positions at the current step |
| `action_seq_target` | `(action_chunk_size, 7)` | The next actions to imitate |
| `vision_target` | `(1, 256, 256, 3)` | Next frame, target of the world-model loss |

Both ends of a demonstration are padded so that every timestep is usable:

* **Start** — fewer than `num_frames` frames of history exist, so the first
  frame is repeated.
* **End** — the action chunk would run past the last action, so the last
  available action is repeated. This is a "hold still" target, which is the
  right thing to imitate at the end of a successful demonstration.

`full_load_ram=True` (the default) holds every demonstration in memory. It is
much faster, but the whole split must fit — roughly 200 MB per task of
`libero_object`.

## Predictor pre-training data

`PredictorDataset` serves `(current tubelet, next tubelet, action)` triples for
the standalone world-model pre-training described in
[training.md](training.md#pre-training-the-world-model).
