
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torch.amp import autocast


def one_epoch_actor(
    model,
    dataloader,
    optimizer,
    loss_fn,
    device,
    scaler=None,
    precision="bf16",
    validation=False
):

    use_cuda = torch.device(device).type == "cuda"
    use_amp = use_cuda and precision in ("fp16", "bf16")
    amp_dtype = torch.float16 if precision == "fp16" else torch.bfloat16

    if validation:
        model.eval()
    else:
        model.train()

        # Keep frozen backbones in evaluation mode
        if model.frozen_backbone:
            model.vision_backbone.eval()
            model.language_backbone.eval()

    epoch_loss_actor = 0
    actor_epoch_mae_xyz = 0
    actor_epoch_mae_gripper = 0
    actor_epoch_cosim_ori = 0

    pbar = tqdm(
        dataloader,
        desc="Validation" if validation else "Training"
    )

    with torch.set_grad_enabled(not validation):

        for batch in pbar:

            vision_input = batch["vision_input"].to(device)
            text_input = batch["text_input"]
            joint_input = batch["joint_input"].to(device)
            action_seq_target = batch["action_seq_target"].to(device)

            with autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):

                # Actor-only prediction
                actor_action_seq_pred = model(
                    text_input,
                    vision_input,
                    joint_input
                )

            # Actor action loss
            loss_actor = loss_fn(actor_action_seq_pred.float(), action_seq_target.float())

            if not torch.isfinite(action_seq_target).all().item():
                raise RuntimeError("NaN/Inf detected in action target")

            if not torch.isfinite(actor_action_seq_pred).all().item():
                raise RuntimeError("NaN/Inf detected in Actor prediction")

            if not torch.isfinite(loss_actor).item():
                raise RuntimeError("NaN/Inf detected in Actor loss")

            if not validation:

                optimizer.zero_grad(set_to_none=True)

                if scaler is not None:
                    # FP16
                    scaler.scale(loss_actor).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()

                else:
                    # BF16 or FP32
                    loss_actor.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
                    optimizer.step()

            # Metrics
            with torch.no_grad():

                actor_pred = actor_action_seq_pred.float()
                target = action_seq_target.float()

                # MAE XYZ
                actor_mae_xyz = torch.abs(actor_pred[:, :, :3] - target[:, :, :3]).mean()

                # MAE Gripper
                actor_mae_grip = torch.abs(actor_pred[:, :, -1] - target[:, :, -1]).mean()

                # Cosine Similarity Orientation
                actor_pred_ori = actor_pred[:, :, 3:6].reshape(-1, 3)
                target_ori = target[:, :, 3:6].reshape(-1, 3)
                actor_cosim_ori = F.cosine_similarity(actor_pred_ori, target_ori, dim=-1).mean()

            epoch_loss_actor += loss_actor.item()
            actor_epoch_mae_xyz += actor_mae_xyz.item()
            actor_epoch_mae_gripper += actor_mae_grip.item()
            actor_epoch_cosim_ori += actor_cosim_ori.item()

            pbar.set_postfix({
                "actor loss": f"{loss_actor.item():.4f}"
            })

    n_batches = len(dataloader)

    metrics = {
        "loss_actor": epoch_loss_actor / n_batches,
        "actor_mae_xyz": actor_epoch_mae_xyz / n_batches,
        "actor_mae_gripper": actor_epoch_mae_gripper / n_batches,
        "actor_cosim_ori": actor_epoch_cosim_ori / n_batches
    }

    return metrics
