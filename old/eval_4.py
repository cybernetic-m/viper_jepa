import sys
import os
import time
import csv
import json
import torch
import numpy as np
import imageio
from collections import deque

# --- FIX PER IL PATH ---
current_dir = os.getcwd()
libero_root = os.path.join(current_dir, "LIBERO")
sys.path.insert(0, libero_root)
sys.path.insert(0, current_dir)

from libero.libero import benchmark
from libero.libero.envs.env_wrapper import ControlEnv
from libero.libero.utils import get_libero_path
from model.TransformerActionJEPA3 import TransformerActionJEPA

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy_dir_path = './results/results_cnr_4/2026_06_10__11_10'
    checkpoints_path = './checkpoints'

    # Setup cartella qualitativa singola prova
    qualitative_root = os.path.join(policy_dir_path, "qualitative_single_run")
    os.makedirs(qualitative_root, exist_ok=True)
    
    # Setup CSV per questa singola prova
    csv_file_path = os.path.join(qualitative_root, "single_run_freq.csv")
    with open(csv_file_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["task_id", "policy_type", "avg_freq_hz"])

    # Caricamento Modello
    config_path = os.path.join(policy_dir_path, 'config.json')
    with open(config_path, 'r') as f: config = json.load(f)
    
    model = TransformerActionJEPA(
        vjepa_encoder_path=os.path.join(checkpoints_path,"facebook/vjepa2-vitg-fpc64-256"),
        vjepa_predictor_path=os.path.join(checkpoints_path,"facebook/jepa-wms/vjepa2_ac_droid.pth.tar/vjepa2_ac_droid.pth.tar"),
        clip_model_path=os.path.join(checkpoints_path,"openai/clip-vit-large-patch14"),
        num_frames=config['model']['num_frames'],
        action_chunk_size=config['model']['action_chunk_size'],
        embed_dim=config['model']['embed_dim'],
        transformer_layers=config['model']['transformer_layers'],
        transformer_heads=config['model']['transformer_heads'],
        transformer_ff_dim=config['model']['transformer_ff_dim'],
        transformer_dropout=config['model']['transformer_dropout'],
        mlp_hidden_dims=config['model']['mlp_hidden_dims'],
        mlp_dropout=config['model']['mlp_dropout'],
        frozen_backbone=config['model']['frozen_backbone'],
        device=device,
    ).to(device)

    model.load_state_dict(torch.load(os.path.join(policy_dir_path, 'best_model.pth'), map_location='cpu')['model_state_dict'], strict=False)
    model.eval()

    # Setup specifico Task 0
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[config['training']['datasets'][0]]()
    task_id = 0
    task = task_suite.get_task(task_id)
    
    print(f">>> Esecuzione singola prova Refiner per Task {task_id}: {task.language}")

    env = ControlEnv(
        bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
        camera_heights=256, camera_widths=256, camera_names=["agentview"],
        has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
        render_camera="agentview", controller="OSC_POSE", control_freq=20
    )
    
    env.reset()
    # Usa il primo stato di inizializzazione
    env.set_init_state(task_suite.get_task_init_states(task_id)[0])
    
    obs, _, _, _ = env.step([0.] * 7)
    frame_buffer = deque([np.flip(obs['agentview_image'], axis=0).copy() for _ in range(model.num_frames)], maxlen=model.num_frames)
    
    video_frames = []
    total_steps = 0
    total_time = 0
    
    with torch.no_grad():
        for _ in range(250): # Limite step
            vision_input = torch.from_numpy(np.stack(list(frame_buffer), axis=0)).byte().unsqueeze(0).to(device)
            joint_input = torch.tensor(obs['robot0_joint_pos']).unsqueeze(0).float().to(device)
            
            start_loop = time.perf_counter()
            _, r_act, _ = model(task.language, vision_input, joint_input)
            end_loop = time.perf_counter()
            
            total_time += (end_loop - start_loop)
            chunk = r_act[0].cpu().numpy()
            
            for act in chunk:
                obs, _, done, info = env.step(act)
                frame = np.flip(obs['agentview_image'], axis=0).copy()
                video_frames.append(frame)
                frame_buffer.append(frame)
                total_steps += 1
                if done or info.get("success", False): break
            if done or info.get("success", False): break

    # Salva video e dati
    imageio.mimsave(os.path.join(qualitative_root, "single_run_refiner.mp4"), video_frames, fps=60)
    
    # Salva frequenza
    avg_freq = total_steps / total_time
    with open(csv_file_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([task_id, "refiner", avg_freq])
        
    print(f"Prova completata. Video salvato. Frequenza media: {avg_freq:.2f} Hz")
    env.close()