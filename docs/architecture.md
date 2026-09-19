# Architecture

## The idea

An imitation-learning policy maps what the robot currently sees to the action a
human would take. It has no way of noticing that the action it just chose leads
somewhere useless — it never looks ahead.

VIPER-JEPA adds that look-ahead. A world model predicts the *latent* of the
observation the proposed action would produce, and a second policy head revises
the action in light of it. The prediction happens in V-JEPA 2's representation
space, not in pixel space, so the model never has to render an image to imagine
one.

## Components

| Component | Source | Trained? |
|---|---|---|
| `vision_backbone` | V-JEPA 2 ViT-G, `facebook/vjepa2-vitg-fpc64-256` | Frozen by default |
| `language_backbone` | CLIP ViT-L text tower, `openai/clip-vit-large-patch14` | Frozen by default |
| `predictor` | Action-conditioned V-JEPA 2 predictor, DROID-pre-trained | Always trained |
| `vision_proj`, `language_proj`, `joint_proj` | `nn.Linear` into the shared space | Trained |
| `action_token` | One learnable query per action of the chunk | Trained |
| `actor`, `refiner` | `nn.TransformerDecoder` | Trained |
| `actor_head`, `refiner_head` | MLP regressing 7-D actions | Trained |

With frozen backbones, roughly 99% of the parameters are frozen. Run
`ActionJEPA.summary()` for the exact split of a given configuration.

## Data flow

```
frames (B, num_frames, 256, 256, 3)
    │
    └─ V-JEPA 2 ─────────► z_obs      (B, N, 1408) ──vision_proj──► (B, N, 768)
                                                          │
instruction (B strings)                                   │  pooled by
    └─ CLIP, EOT token ──► z_sentence (B, 768) ───────────┤  aggregation
                                          language_proj   │  mode (actor)
                                                          ▼
joint positions (B, 7) ──joint_proj──►                (B, 1, 768)
                                                          │
                        actor context = [z_obs_ctx, z_text, z_joint]  (B, 3, 768)
                                                          │
                           action_token (B, chunk, 768) ──┴─► ACTOR ─► actor_head
                                                                        │
                                                                        ▼
                                                      actor_action (B, chunk, 7)
                                                                        │
    z_obs[:, -256:, :]  +  actor_action[:, 0]  ──► PREDICTOR ──► z_pred (B, 256, 1408)
                                                                        │
                                              vision_proj + aggregation (refiner)
                                                                        ▼
                    refiner context = [actor context, z_pred_ctx]  (B, 4, 768)
                                                          │
                           action_token (B, chunk, 768) ──┴─► REFINER ─► refiner_head
                                                                        │
                                                                        ▼
                                                    refiner_action (B, chunk, 7)
```

`forward` returns `(actor_action, refiner_action, z_pred)`. All three are used
by the loss; at evaluation time only the actions matter.

### Why these shapes

* **`z_obs` has `num_frames // 2 * 256` tokens.** V-JEPA 2 processes frames in
  tubelets of two and emits a 16x16 patch grid per tubelet.
* **Only the last 256 tokens condition the predictor.** The world model rolls
  the most recent latent time step forward; earlier context is already in the
  actor's decision.
* **Only the first action of the chunk is imagined.** The chunk is executed
  open-loop, so the first action is the one whose consequence is knowable.
* **The sentence embedding is the hidden state at the EOT token**, which is how
  CLIP itself pools a sequence.

## Token pooling

The actor and the refiner each compress a token sequence into a single context
token. Three strategies are selectable independently
(`aggregation_mode_actor`, `aggregation_mode_refiner`):

| Mode | What it does | When it helps |
|---|---|---|
| `CMA` | Cross-modal attention: weight patches by similarity to the instruction | The instruction should decide where to look |
| `GAP` | Global average pooling | A stable, unbiased summary of the scene |
| `MAX` | Global max pooling | The single most salient patch dominates |

All three live in `models/aggregation.py`, so the actor's and the refiner's
pooling cannot drift apart.

## Checkpoint compatibility

Submodule names are the keys of `state_dict`, so they are a published
interface. Renaming `vision_proj` or `actor_head` would silently break every
existing `best_model.pth`. They were deliberately preserved across the
refactoring: 93 keys, byte-identical to the pre-refactor model.

`strict=False` is used when loading, because the frozen backbones are rebuilt
from their own weights and need not appear in the policy checkpoint.
