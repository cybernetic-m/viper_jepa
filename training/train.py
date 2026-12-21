import torch
import torch.optim.lr_scheduler as opti
import json
from training.one_epoch import one_epoch, one_epoch_pred
from training.get_loss_weights import get_loss_weights
import os
from datetime import datetime
import pandas as pd

def train_policy(model, train_loader, val_loader, optimizer, loss_fn, num_epochs, device, training_config, model_config, results_dir_path, scaler, precision, resume_path=None, resume_lr=None):
    
    print(f"Precision: {precision.upper()} | GradScaler: {'ACTIVE' if scaler is not None else 'INACTIVE'}")
    
    start_epoch = 0
    previous_history = None
    # if we want to continue a previous training:
    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True) # Load the checkpoint
        start_epoch = checkpoint["epoch"] # The start epoch is the epoch of the best_model.pth saved

        # Check if the start_epoch is feasible (if it is less than the num_epoch in the config.json of the new training)
        if not 0 <= start_epoch < num_epochs:
            raise ValueError(
                f"Checkpoint epoch {start_epoch} must be below the total target of {num_epochs} epochs"
            )

        # Read the previous metrics.csv file, 
        previous_csv = os.path.join(os.path.dirname(resume_path), "metrics.csv")
        previous_history = pd.read_csv(previous_csv, index_col="Epoch")
        
        # Keeps only the rows until the start_epoch. In particular 
        # previous_history.index gives you the actual epoch numbers [1,2, ..., 300].
        # previous_history.index <= start_epoch create a list of [True, True, ... , False] for all epochs until the save_epoch
        # .loc retain only the True epochs
        # .sort_index() order the data in ascending order from the 1, ... , save_epoch
        previous_history = previous_history.loc[
            previous_history.index <= start_epoch
        ].sort_index()

        # Resume the model state dict and the optimizer
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        # Resume the scaler state
        scaler_state = checkpoint.get('scaler_state_dict')
        if scaler is not None and scaler_state:
            scaler.load_state_dict(scaler_state)

        # Set the starting learning rate for the extension.
        extension_lr = (
            training_config["learning_rate"] if resume_lr is None else resume_lr
        )
        for group in optimizer.param_groups:
            group["lr"] = extension_lr
            group["initial_lr"] = extension_lr

        del checkpoint
        print(f"Loaded {resume_path}. Starting at epoch {start_epoch + 1}.")

    scheduler = opti.CosineAnnealingLR(
        optimizer,
        T_max=num_epochs - start_epoch,
        eta_min=1e-6,
    )

    # time stamp for creating a directory of the type ./results/2026_04_16__15_45
    timestamp = datetime.now().strftime("%Y_%m_%d__%H_%M")
    training_dir_path = os.path.join(results_dir_path, timestamp)
    os.makedirs(training_dir_path, exist_ok = True)

    # Initializing loss value (the best_vloss is very high at start to save surely the first model epoch)
    best_mae_xyz = 100000000 
    best_epoch = 1

    config_dict = {
        'training': training_config,
        'model': model_config
    }

    json_save_path = os.path.join(training_dir_path, "config.json")
    with open(json_save_path, "w") as f:
        json.dump(config_dict, f, indent=4)


    train_history = []
    val_history = []

    # if the policy are transformers, we use a Linear warmup phase for warmup_epochs and after a cosine decreasing on the remaining epochs until reaching eta_min
    # Example: if we start with 1e-4, the linear warmup start from [start_factor*lr] => 0.1*1e-4 = 1e-5 and linearly arrive to [end_factor*lr] 2*1e-4 = 1e-4
    # While in the cosine decay starting from 1e-4 it decrase for T_max epochs until reaching eta_min
    # The SequentialLR after milestones epochs change the scheduler between the two schedulers
    


    current_lr = optimizer.param_groups[0]['lr']
    
    for epoch in range(start_epoch, num_epochs):

        #lambda_actor, lambda_refiner = get_loss_weights(epoch=epoch, total_epoch=num_epochs)
        lambda_actor = 1.0
        lambda_refiner = 1.0

        print(f"\n" + "="*30)
        print(f"EPOCH: {epoch+1}/{num_epochs} - LR: {current_lr:.7f} - LAMBDA ACTOR: {lambda_actor:.7f} - LAMBDA REFINER: {lambda_refiner:.7f}")
        print("="*30)

        # One epoch of training 
        train_metrics = one_epoch(model=model, 
                                  dataloader=train_loader, 
                                  optimizer=optimizer, 
                                  loss_fn=loss_fn, 
                                  device = device,
                                  scaler=scaler,
                                  lambda_actor=lambda_actor, 
                                  lambda_refiner = lambda_refiner,
                                  precision=precision
                                  )
        train_metrics['lr'] = current_lr    # saving also the current value of LR
        train_metrics['lambda_actor'] = lambda_actor
        train_metrics['lambda_refiner'] = lambda_refiner

        # One epoch of validation 
        val_metrics = one_epoch(model=model, 
                                dataloader=val_loader, 
                                optimizer=optimizer, 
                                loss_fn=loss_fn, 
                                device = device,
                                scaler=scaler,
                                precision=precision,
                                lambda_actor=lambda_actor, 
                                lambda_refiner = lambda_refiner,
                                validation=True
                                )
        
        train_history.append(train_metrics)
        val_history.append(val_metrics)

        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        print("-" * 80)

        print(f"TRAIN      | Tot Loss: {train_metrics['loss']:.4f} | "
              f"Actor: {train_metrics['loss_actor']:.4f} | "
              f"Refiner: {train_metrics['loss_refiner']:.4f}")

        print(f"VALIDATION | Tot Loss: {val_metrics['loss']:.4f} | "
              f"Actor: {val_metrics['loss_actor']:.4f} | "
              f"Refiner: {val_metrics['loss_refiner']:.4f}")
        
        print(f"METRICS ACTOR  (Validation)  | XYZ Err: {val_metrics['actor_mae_xyz']:.4f} | Gripper Err: {val_metrics['actor_mae_gripper']:.4f} | "
              f"Cosine Sim Orientation: {val_metrics['actor_cosim_ori']:.4f}")
        
        print(f"METRICS REFINER (Validation)  | XYZ Err: {val_metrics['refiner_mae_xyz']:.4f} | Gripper Err: {val_metrics['refiner_mae_gripper']:.4f} | "
              f"Cosine Sim Orientation: {val_metrics['refiner_cosim_ori']:.4f}")
        
        print("-" * 80) 

        current_mae_xyz = val_metrics['refiner_mae_xyz']

        if current_mae_xyz < best_mae_xyz:
            best_mae_xyz = current_mae_xyz
            best_epoch = epoch+1
            model_save_path = os.path.join(training_dir_path, f"best_model.pth")
            checkpoint = {
                'epoch': best_epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
                'scheduler_state_dict': scheduler.state_dict(),
                'training_config': training_config,
                'model_config': model_config
            }
            torch.save(checkpoint, model_save_path)
            print(f"🔥 BEST MODEL SAVED! XYZ Err: {current_mae_xyz:.4f} (Epoch {best_epoch})")
        

        df_train = pd.DataFrame(train_history).add_suffix("_train")
        df_val = pd.DataFrame(val_history).add_suffix("_val")

        new_history = pd.concat([df_train, df_val], axis=1)
        new_history.index = pd.RangeIndex(
            start_epoch + 1,
            start_epoch + 1 + len(new_history),
            name="Epoch",
        )

        df_history = new_history
        if previous_history is not None:
            df_history = pd.concat([previous_history, new_history], axis=0)

        csv_save_path = os.path.join(training_dir_path, "metrics.csv")
        df_history.to_csv(csv_save_path)

    return training_dir_path


def train_predictor(predictor, vjepa_encoder, train_loader, val_loader, loss_fn, num_epochs, config, results_dir_path, optimizer, device, scaler):


    print(f"Scaler status -> {'ACTIVE (Mixed Precision)' if scaler is not None else 'INACTIVE (FP32)'}")

    # time stamp for creating a directory of the type ./results/predictor/2026_04_16__15_45
    timestamp = datetime.now().strftime("%Y_%m_%d__%H_%M")
    training_dir_path = os.path.join(results_dir_path, timestamp)
    os.makedirs(training_dir_path, exist_ok = True)

    predictor.train()
    vjepa_encoder.eval()

    config_dict = {
        'hyperparameters': config,
    }

    json_save_path = os.path.join(training_dir_path, "config.json")
    with open(json_save_path, "w") as f:
        json.dump(config_dict, f, indent=4)

    best_vloss = 100000000 
    best_epoch = 1

    train_history = []
    val_history = []

    for epoch in range(num_epochs):
        
        print(f"\n" + "="*30)
        print(f"EPOCH: {epoch+1}/{num_epochs}")
        print("="*30)

        # One epoch of training 
        train_metrics = one_epoch_pred(predictor=predictor, 
                                       vjepa_encoder = vjepa_encoder,
                                       dataloader=train_loader, 
                                       optimizer=optimizer, 
                                       loss_fn=loss_fn, 
                                       device = device,
                                       scaler=scaler,
                                  )
    
        # One epoch of validation 
        val_metrics = one_epoch_pred(predictor=predictor, 
                                     vjepa_encoder = vjepa_encoder,
                                     dataloader=val_loader, 
                                     optimizer=optimizer, 
                                     loss_fn=loss_fn, 
                                     device = device,
                                     scaler=scaler,
                                     validation=True
                                )
        
        train_history.append(train_metrics)
        val_history.append(val_metrics)

        print("-" * 80)

        print(f"TRAIN      | Tot Loss: {train_metrics['loss']:.4f} | ")
        print(f"VALIDATION | Tot Loss: {val_metrics['loss']:.4f} | ")
        
        print("-" * 80) 

        current_vloss = val_metrics['loss']

        if current_vloss < best_vloss:
            best_vloss = current_vloss
            best_epoch = epoch+1
            model_save_path = os.path.join(training_dir_path, f"best_model.pth")
            checkpoint = {
                'epoch': best_epoch,
                'model_state_dict': predictor.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }
            torch.save(checkpoint, model_save_path)
            print(f"Best model! Saving in: {model_save_path}")

        df_train = pd.DataFrame(train_history).add_suffix('_train')
        df_val = pd.DataFrame(val_history).add_suffix('_val')

        df_history = pd.concat([df_train, df_val], axis=1)
        df_history.index = range(1, len(df_history) + 1)
        df_history.index.name = 'Epoch'

        csv_save_path = os.path.join(training_dir_path, "metrics.csv")
        df_history.to_csv(csv_save_path)
       
        
        