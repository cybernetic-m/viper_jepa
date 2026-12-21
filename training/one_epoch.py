from tqdm import tqdm
import torch
import torch.nn.functional as F
from torch.amp import autocast

def one_epoch(model, dataloader, optimizer, loss_fn, device, scaler=None, lambda_actor = 1.0, lambda_refiner = 1.0, lambda_predictor=1.0, validation = False, precision="bf16"):

    use_cuda = torch.device(device).type == "cuda"
    use_amp = use_cuda and precision in ("fp16", "bf16")
    amp_dtype = torch.float16 if precision == "fp16" else torch.bfloat16

    # Set the model in validation or training mode
    # Compute the gradient only if we are in training mode, 
    # in validation mode no gradient computation
    if validation:
        model.eval()
        grad_modality = torch.no_grad()
    else:
        model.train()

        if model.frozen_backbone:
            model.vision_backbone.eval()
            model.language_backbone.eval()

        grad_modality = torch.enable_grad()

    # Loss for this epoch reset to zero
    epoch_loss = 0 
    epoch_loss_actor = 0
    epoch_loss_refiner = 0
    epoch_loss_predictor = 0
    refiner_epoch_mae_xyz = 0   # it's the mean absolute error for the position xyz of the gripper
    refiner_epoch_mae_gripper = 0 # it's the mean absolute error for the gripper [0;2] (gripper are in range -1,1)
    refiner_epoch_cosim_ori = 0 # it's the cosine similarity between the orientation vectors target and predicted
    actor_epoch_mae_xyz = 0   # it's the mean absolute error for the position xyz of the gripper
    actor_epoch_mae_gripper = 0 # it's the mean absolute error for the gripper [0;2] (gripper are in range -1,1)
    actor_epoch_cosim_ori = 0 # it's the cosine similarity between the orientation vectors target and predicted

    pbar = tqdm(dataloader, desc=f"Validation" if validation else "Training")  

    # Iterating in batches
    with grad_modality:
        for batch in pbar:
            
            # Taking the data from the batch
            vision_input = batch['vision_input'].to(device)
            text_input = batch['text_input'].to(device) if torch.is_tensor(batch['text_input']) else batch['text_input']
            joint_input = batch['joint_input'].to(device)
            action_seq_target = batch['action_seq_target'].to(device)
            vision_target = batch['vision_target'].to(device)
            
            with torch.no_grad():
                z_target = model.preprocess_frames(vision_target)

            with autocast(device_type='cuda', dtype=amp_dtype, enabled=use_amp):
                # Making the predictions
                actor_action_seq_pred, refiner_action_seq_pred, z_pred = model(text_input, vision_input, joint_input)

            # Calculate the loss (the loss is a weighted sum of the actor loss and refiner loss)
            loss_actor = loss_fn(actor_action_seq_pred.float(), action_seq_target.float())
            loss_refiner = loss_fn(refiner_action_seq_pred.float(), action_seq_target.float())
            loss_predictor = loss_fn(z_pred.float(), z_target.float())
            loss = (lambda_actor*loss_actor) + (lambda_refiner*loss_refiner) + (lambda_predictor*loss_predictor)

            # Checks for NaN values, if it is, stop the training
            checks = {
                "joint_input": joint_input,
                "action_seq_target": action_seq_target,
                "z_target": z_target,
                "actor_action": actor_action_seq_pred,
                "refiner_action": refiner_action_seq_pred,
                "z_pred": z_pred,
                "loss_actor": loss_actor,
                "loss_refiner": loss_refiner,
                "loss_predictor": loss_predictor,
                "total_loss": loss,
            }

            for name, tensor in checks.items():
                if not torch.isfinite(tensor).all().item():
                    raise RuntimeError(
                        f"NaN/Inf detected in {name}"
                    )

            with torch.no_grad():

                actor_pred = actor_action_seq_pred.float()
                refiner_pred = refiner_action_seq_pred.float()
                target = action_seq_target.float()

                # MAE XYZ
                actor_mae_xyz = torch.abs(actor_pred[:, :, :3] - target[:, :, :3]).mean()
                refiner_mae_xyz = torch.abs(refiner_pred[:, :, :3] - target[:, :, :3]).mean()

                # MAE Gripper
                actor_mae_grip = torch.abs(actor_pred[:, :, -1] - target[:, :, -1]).mean()
                refiner_mae_grip = torch.abs(refiner_pred[:, :, -1] - target[:, :, -1]).mean()

                # Cosine Similarity Orientation
                actor_pred_ori = actor_pred[:, :, 3:6].reshape(-1, 3)
                refiner_pred_ori = refiner_pred[:, :, 3:6].reshape(-1, 3)
                target_ori = target[:, :, 3:6].reshape(-1, 3)

                actor_cosim_ori = F.cosine_similarity(actor_pred_ori, target_ori, dim=-1).mean()
                refiner_cosim_ori = F.cosine_similarity(refiner_pred_ori, target_ori, dim=-1).mean()
                        
            if not validation:
                
                optimizer.zero_grad()

                # Use the scaler if FP16 option is been selected
                if scaler is not None:
                    
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update() 

                #BF16 or FP32 section
                else:
                    
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
                    optimizer.step()
            
            # Incrementing the loss of the epoch
            epoch_loss += loss.item()
            epoch_loss_actor += loss_actor.item()
            epoch_loss_refiner += loss_refiner.item()
            epoch_loss_predictor += loss_predictor.item()
            refiner_epoch_mae_xyz += refiner_mae_xyz.item()
            refiner_epoch_mae_gripper += refiner_mae_grip.item()
            refiner_epoch_cosim_ori += refiner_cosim_ori.item()
            actor_epoch_mae_xyz += actor_mae_xyz.item()
            actor_epoch_mae_gripper += actor_mae_grip.item()
            actor_epoch_cosim_ori += actor_cosim_ori.item()

            # Updating values in the bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'actor loss': f"{loss_actor.item():.4f}",
                'refiner loss': f"{loss_refiner.item():.4f}",
                'pred loss': f"{loss_predictor.item():.4f}"
            })
        
        loss_epoch_avg = epoch_loss / len(dataloader)
        loss_epoch_actor_avg = epoch_loss_actor / len(dataloader)
        loss_epoch_refiner_avg = epoch_loss_refiner / len(dataloader)
        loss_epoch_predictor_avg = epoch_loss_predictor / len(dataloader)
        refiner_epoch_mae_xyz = refiner_epoch_mae_xyz / len(dataloader)
        refiner_epoch_mae_gripper = refiner_epoch_mae_gripper / len(dataloader)
        refiner_epoch_cosim_ori = refiner_epoch_cosim_ori / len(dataloader)
        actor_epoch_mae_xyz = actor_epoch_mae_xyz / len(dataloader)
        actor_epoch_mae_gripper = actor_epoch_mae_gripper / len(dataloader)
        actor_epoch_cosim_ori = actor_epoch_cosim_ori / len(dataloader)

        metrics = {
            'loss': loss_epoch_avg,
            'loss_actor': loss_epoch_actor_avg,
            'loss_refiner': loss_epoch_refiner_avg,
            'loss_predictor': loss_epoch_predictor_avg,
            'refiner_mae_xyz': refiner_epoch_mae_xyz,
            'refiner_mae_gripper': refiner_epoch_mae_gripper,
            'refiner_cosim_ori': refiner_epoch_cosim_ori,
            'actor_mae_xyz': actor_epoch_mae_xyz,
            'actor_mae_gripper': actor_epoch_mae_gripper,
            'actor_cosim_ori': actor_epoch_cosim_ori

        }
    
    return metrics


def one_epoch_pred(predictor, vjepa_encoder, dataloader, optimizer, loss_fn, device, scaler, validation = False):
    
    # Set the model in validation or training mode
    # Compute the gradient only if we are in training mode, 
    # in validation mode no gradient computation
    if validation:
        predictor.eval()
        grad_modality = torch.no_grad()
    else:
        predictor.train()
        grad_modality = torch.enable_grad()

    # Loss for this epoch reset to zero
    epoch_loss = 0 
    
    pbar = tqdm(dataloader, desc=f"Validation" if validation else "Training")  

    # Iterating in batches
    with grad_modality:
        for batch in pbar:
            
            # Taking the data from the batch
            frames_current = batch['frames_current'].to(device)
            frames_next = batch['frames_next'].to(device)
            action = batch['action'].to(device).unsqueeze(1)

            with autocast(device_type='cuda', enabled=(device == 'cuda')):

                with torch.no_grad():
                    z_obs_current = vjepa_encoder(frames_current)
                    z_obs_next = vjepa_encoder(frames_next)

                # Making the predictions
                z_pred, _, _ = predictor(z_obs_current, action)

                # Calculate the loss (the loss is a weighted sum of the actor loss and refiner loss)
                loss = loss_fn(z_pred, z_obs_next)
                        
            if not validation:
                
                optimizer.zero_grad()
                
                if scaler is not None:
                    
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    #torch.nn.utils.clip_grad_norm_(predictor.parameters(), max_norm=10.0)
                    scaler.step(optimizer)
                    scaler.update() 

                else:
                    
                    loss.backward()
                    #torch.nn.utils.clip_grad_norm_(predictor.parameters(), max_norm=10.0)
                    optimizer.step()
            
            # Incrementing the loss of the epoch
            epoch_loss += loss.item()
            
            # Updating values in the bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
            })
        
        loss_epoch_avg = epoch_loss / len(dataloader)
        
        metrics = {
            'loss': loss_epoch_avg,
        }
    
    return metrics
            
