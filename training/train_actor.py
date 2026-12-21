
import os
import json
import torch
import pandas as pd
import torch.optim.lr_scheduler as opti

from datetime import datetime
from training.one_epoch_actor import one_epoch_actor


def train_actor(
    model,
    train_loader,
    val_loader,
    optimizer,
    loss_fn,
    num_epochs,
    device,
    training_config,
    model_config,
    results_dir_path,
    scaler,
    precision,
):

    print(f"Precision: {precision.upper()} | GradScaler: {'ACTIVE' if scaler is not None else 'INACTIVE'}")

    # Create directory for the training results
    timestamp = datetime.now().strftime("%Y_%m_%d__%H_%M")

    training_dir_path = os.path.join(
        results_dir_path,
        timestamp
    )

    os.makedirs(training_dir_path, exist_ok=True)

    # Best model tracking
    best_mae_xyz = float("inf")
    best_epoch = 0

    # Save training and model configurations
    config_dict = {
        "training": training_config,
        "model": model_config
    }

    json_save_path = os.path.join(
        training_dir_path,
        "config.json"
    )

    with open(json_save_path, "w") as f:
        json.dump(config_dict, f, indent=4)

    # Training history
    train_history = []
    val_history = []

    # Learning rate scheduler
    scheduler = opti.CosineAnnealingLR(
        optimizer,
        T_max=num_epochs,
        eta_min=1e-6
    )

    # Epoch loop
    for epoch in range(num_epochs):

        current_lr = optimizer.param_groups[0]["lr"]

        print("\n" + "=" * 50)
        print(
            f"EPOCH: {epoch + 1}/{num_epochs} "
            f"- LR: {current_lr:.7f}"
        )
        print("=" * 50)

        # -----------------------
        # TRAINING
        # -----------------------

        train_metrics = one_epoch_actor(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            scaler=scaler,
            precision=precision,
            validation=False
        )

        train_metrics["lr"] = current_lr

        # -----------------------
        # VALIDATION
        # -----------------------

        val_metrics = one_epoch_actor(
            model=model,
            dataloader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            scaler=scaler,
            precision=precision,
            validation=True
        )

        # Store metrics
        train_history.append(train_metrics)
        val_history.append(val_metrics)

        # Update learning rate
        scheduler.step()

        # -----------------------
        # PRINT METRICS
        # -----------------------

        print("-" * 80)

        print(
            f"TRAIN      | "
            f"Actor Loss: {train_metrics['loss_actor']:.4f}"
        )

        print(
            f"VALIDATION | "
            f"Actor Loss: {val_metrics['loss_actor']:.4f}"
        )

        print(
            f"METRICS ACTOR (Validation) | "
            f"XYZ Err: {val_metrics['actor_mae_xyz']:.4f} | "
            f"Gripper Err: {val_metrics['actor_mae_gripper']:.4f} | "
            f"Cosine Sim Orientation: {val_metrics['actor_cosim_ori']:.4f}"
        )

        print("-" * 80)

        # -----------------------
        # SAVE BEST MODEL
        # -----------------------

        current_mae_xyz = val_metrics["actor_mae_xyz"]

        if current_mae_xyz < best_mae_xyz:

            best_mae_xyz = current_mae_xyz
            best_epoch = epoch + 1

            model_save_path = os.path.join(
                training_dir_path,
                "best_model.pth"
            )

            checkpoint = {
                "epoch": best_epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "training_config": training_config,
                "model_config": model_config
            }

            torch.save(checkpoint, model_save_path)

            print(
                f"BEST ACTOR MODEL SAVED! "
                f"XYZ Err: {current_mae_xyz:.4f} "
                f"(Epoch {best_epoch})"
            )

        # -----------------------
        # SAVE TRAINING HISTORY
        # -----------------------

        df_train = pd.DataFrame(
            train_history
        ).add_suffix("_train")

        df_val = pd.DataFrame(
            val_history
        ).add_suffix("_val")

        df_history = pd.concat(
            [df_train, df_val],
            axis=1
        )

        df_history.index = range(
            1, len(df_history) + 1
        )

        df_history.index.name = "Epoch"

        csv_save_path = os.path.join(
            training_dir_path,
            "metrics.csv"
        )

        df_history.to_csv(csv_save_path)

    # -----------------------
    # TRAINING COMPLETED
    # -----------------------

    print("\n" + "=" * 50)
    print("ACTOR-ONLY TRAINING COMPLETED")
    print(f"Best Epoch: {best_epoch}")
    print(f"Best Validation XYZ MAE: {best_mae_xyz:.4f}")
    print(f"Results saved in: {training_dir_path}")
    print("=" * 50)

    return training_dir_path
