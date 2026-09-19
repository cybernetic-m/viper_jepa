# Training

```sh
python scripts/train_policy.py
python scripts/train_policy.py --datasets libero_goal --num-epochs 50 --batch-size 16
python scripts/train_policy.py --resume-from results/policy/2026_06_26__15_38/best_model.pth
```

Every configuration field has a matching `--flag`; flags win over
`configs/*.json`, and the merged result is saved with the checkpoint. See
[configuration.md](configuration.md).

## The objective

Three terms, all L1:

```
loss = λ_actor     · L1(actor_action,   demonstrated actions)
     + λ_refiner   · L1(refiner_action, demonstrated actions)
     + λ_predictor · L1(z_pred,         V-JEPA 2 latent of the next frame)
```

The third term is what keeps the world model honest. Without it the predictor
would be free to emit whatever latent makes the refiner's job easiest, which is
not the same as predicting the future.

The actor and the refiner are both regressed onto the *same* target. The
refiner is not learning a residual; it is solving the same problem with one
extra piece of evidence.

### Loss-weight schedules

`loss_weight_schedule` selects how `λ_actor` and `λ_refiner` evolve:

| Schedule | Behaviour |
|---|---|
| `constant` (default) | Both stay at 1.0 for the whole run |
| `curriculum` | Refiner ramps 0.5 → 1.0 over the first 10%, then actor decays to 0.5 while the refiner grows to 2.0 by the halfway point, held thereafter |

The curriculum exists because the refiner is learning from a moving target
early on: until the actor stabilises, the proposal it is correcting changes
every step, and its gradient is mostly noise.

`λ_predictor` is a fixed weight, not a schedule.

## Metrics

The loss is one number over a 7-D action that mixes units. Each epoch therefore
also reports, for the actor and the refiner separately:

| Metric | Meaning |
|---|---|
| `mae_xyz` | Mean absolute translation error |
| `mae_gripper` | Mean absolute gripper error, on a `[-1, 1]` command scale |
| `cosim_ori` | Cosine similarity of the axis-angle rotations — direction is what is comparable across magnitudes, so a distance would be misleading |

The best checkpoint is chosen by validation `refiner_mae_xyz`: of the cheap
metrics, translation error is the closest proxy for task success.

## Optimisation

| Setting | Value |
|---|---|
| Optimiser | AdamW |
| LR schedule | `CosineAnnealingLR`, `T_max = num_epochs`, `eta_min = 1e-6` |
| Gradient clipping | Global norm 1.0 — the transformer decoders are unstable without it |
| Mixed precision | `GradScaler` + `autocast` on CUDA; gradients are unscaled before clipping, or the threshold would apply to scaled values |
| Split | 70 / 20 / 10 train / val / test, by window |

## What a run writes

```
results/policy/<YYYY_MM_DD__HH_MM>/
├── config.json      # model + training + paths, exactly as used
├── metrics.csv      # one row per epoch, *_train and *_val columns side by side
└── best_model.pth   # weights, optimiser and scheduler state, embedded config
```

`metrics.csv` is rewritten after every epoch, so an interrupted run still
leaves a complete file. Plot it with:

```sh
python scripts/plot_metrics.py results/policy/<run>
```

## Pre-training the world model

The released predictor was trained on DROID. It can be adapted to LIBERO on its
own objective — predict the next tubelet's latent given the current one and the
action — which is cheaper and better conditioned than letting the policy's
refinement loss drag it there:

```sh
python scripts/train_predictor.py --datasets libero_object --num-epochs 20
```

Load the result by passing `finetuned=True` to `PredictorAC`. Note that this
loop runs **unclipped**, matching how the original predictor was trained.
