# Configuration

Three JSON files under `configs/`, mirrored by three dataclasses in
`src/viper_jepa/config.py`. Every field has a matching command-line flag,
derived from the dataclass — adding a field makes it overridable automatically.

```sh
# JSON only
python scripts/train_policy.py

# JSON with overrides; flags win
python scripts/train_policy.py --num-epochs 50 --datasets libero_goal libero_10 --no-mixed-precision
```

Field names become flags by replacing `_` with `-`. Booleans get a
`--flag / --no-flag` pair; list fields take several values.

## `configs/model.json`

| Key | Default | Meaning |
|---|---|---|
| `num_frames` | `2` | Frames of visual context. V-JEPA 2 works in tubelets of two |
| `action_chunk_size` | `4` | Actions predicted per forward pass, executed open-loop |
| `embed_dim` | `768` | Width of the shared multimodal space. Must divide by `transformer_heads` |
| `vision_dim` | `1408` | V-JEPA 2 ViT-G output width — change only with a different backbone |
| `language_dim` | `768` | CLIP ViT-L text output width |
| `action_dim` | `7` | 3 translation + 3 axis-angle + 1 gripper |
| `joint_dim` | `7` | Franka joint positions |
| `max_length` | `77` | CLIP token budget |
| `frozen_backbone` | `true` | Freeze the vision and language encoders. The predictor is always trained |
| `aggregation_mode_actor` | `"CMA"` | Token pooling for the actor: `CMA`, `GAP` or `MAX` |
| `aggregation_mode_refiner` | `"GAP"` | Token pooling for the imagined future |
| `transformer_layers` | `6` | Decoder depth, shared by actor and refiner |
| `transformer_heads` | `12` | Attention heads per layer |
| `transformer_ff_dim` | `3072` | Feed-forward width |
| `transformer_dropout` | `0.1` | Dropout in the decoders |
| `mlp_hidden_dims` | `[512, 256, 128]` | Regression head widths |
| `mlp_dropout` | `0.1` | Dropout in the regression heads |

Invalid aggregation modes, and an `embed_dim` that is not divisible by
`transformer_heads`, are rejected at construction rather than surfacing as an
obscure error several layers deep.

## `configs/training.json`

| Key | Default | Meaning |
|---|---|---|
| `num_epochs` | `100` | Also the period of the cosine LR decay |
| `batch_size` | `32` | Windows per optimisation step |
| `learning_rate` | `1e-4` | Initial AdamW learning rate |
| `datasets` | `["libero_object"]` | LIBERO suites to train on |
| `task_ids` | `[0..9]` | Task indices within each suite |
| `mixed_precision` | `true` | float16 forward pass on CUDA tensor cores |
| `num_workers` | `8` | DataLoader workers |
| `prefetch_factor` | `4` | Batches pre-loaded per worker |
| `full_load_ram` | `true` | Hold every demonstration in RAM |
| `loss_weight_schedule` | `"constant"` | `constant` or `curriculum` — see [training.md](training.md) |
| `lambda_predictor` | `1.0` | Weight of the world-model consistency loss |
| `train_split` | `0.7` | Training fraction |
| `val_split` | `0.2` | Validation fraction; the rest is the test set |
| `seed` | `46` | Seed for torch, numpy and random; cuDNN is made deterministic |

## `configs/paths.json`

| Key | Default | Meaning |
|---|---|---|
| `checkpoints_dir` | `./checkpoints` | Where the backbones are downloaded |
| `results_dir` | `./results/policy` | Root of the per-run output directories |
| `libero_datasets_dir` | `./LIBERO/libero/datasets` | LIBERO's raw HDF5 files |
| `resampled_data_dir` | `./resampled_data` | Output of the resampling step |
| `libero_dir` | `./LIBERO` | LIBERO clone, used only if it is not pip-installed |
| `jepa_wms_dir` | `./jepa-wms` | `jepa-wms` clone; it is not pip-installable |

The three backbone paths are **derived**, not configured:
`PathsConfig.vjepa_encoder_path`, `.clip_encoder_path` and
`.vjepa_predictor_path` are built from `checkpoints_dir` plus the Hugging Face
identifiers defined once at the top of `config.py`. Point `checkpoints_dir`
somewhere else and all three follow.

## Backward compatibility

`from_dict` ignores unknown keys with a warning instead of raising, so
`config.json` files saved next to older checkpoints — which contain `policy`,
`finetuned_pred` or `aggregation_mode` — still load. Missing keys fall back to
the dataclass defaults, so a fresh clone runs with no configuration at all.
