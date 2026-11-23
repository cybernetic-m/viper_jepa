import sys
import os

# --- FIX PER IL PATH ---
# Assicurati che 'LIBERO' sia esattamente la cartella che contiene la sottocartella 'libero'
current_dir = os.getcwd()
libero_root = os.path.join(current_dir, "LIBERO")
sys.path.insert(0, libero_root)
sys.path.insert(0, current_dir)

# Ora l'import dovrebbe funzionare
from libero.libero import benchmark
from libero.libero.envs.env_wrapper import ControlEnv
from libero.libero.utils import get_libero_path

import json
import torch
import numpy as np
import imageio
from collections import deque
from tqdm import tqdm
from model.TransformerActionJEPA6 import TransformerActionJEPA

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy_dir_path = './results/results_alcor_9/2026_06_27__18_08'
    checkpoints_path = './checkpoints'

    # Setup cartella qualitativa
    qualitative_root = os.path.join(policy_dir_path, "qualitative_eval")
    os.makedirs(qualitative_root, exist_ok=True)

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
        aggregation_mode_actor=config['model']['aggregation_mode_actor'],
        aggregation_mode_refiner=config['model']['aggregation_mode_refiner'],
        device=device,
    ).to(device)

    model.load_state_dict(torch.load(os.path.join(policy_dir_path, 'best_model.pth'), map_location='cpu')['model_state_dict'], strict=False)
    model.eval()

    # Benchmark setup
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[config['training']['datasets'][0]]()
    
    tasks_to_test = [0, 9]
    TARGET_SUCCESSES = 10
    MAX_ATTEMPTS = 50 

    for task_id in tasks_to_test:
        task = task_suite.get_task(task_id)
        task_desc = task.language.replace(" ", "_")
        print(f"\n>>> Evaluating Task {task_id}: {task.language}")

        env = ControlEnv(
            bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
            camera_heights=256, camera_widths=256, camera_names=["agentview"],
            has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
            render_camera="agentview", controller="OSC_POSE", control_freq=20
        )
        init_states = task_suite.get_task_init_states(task_id)

        for policy_type in ["actor", "refiner"]:
            save_dir = os.path.join(qualitative_root, f"task{task_id}_{task_desc}", policy_type)
            os.makedirs(save_dir, exist_ok=True)
            
            successes = 0
            attempts = 0
            
            while successes < TARGET_SUCCESSES and attempts < MAX_ATTEMPTS:
                env.reset()
                env.set_init_state(init_states[attempts % len(init_states)])
                
                obs, _, _, _ = env.step([0.] * 7)
                frame_buffer = deque([np.flip(obs['agentview_image'], axis=0).copy() for _ in range(model.num_frames)], maxlen=model.num_frames)
                
                trajectory_coords = []
                video_frames = []
                step = 0
                is_success = False
                
                with torch.no_grad():
                    while step < 250:
                        vision_input = torch.from_numpy(np.stack(list(frame_buffer), axis=0)).byte().unsqueeze(0).to(device)
                        joint_input = torch.tensor(obs['robot0_joint_pos']).unsqueeze(0).float().to(device)
                        
                        a_act, r_act, _ = model(task.language, vision_input, joint_input)
                        chunk = (a_act if policy_type == "actor" else r_act)[0].cpu().numpy()
                        
                        for act in chunk:
                            obs, _, done, info = env.step(act)
                            trajectory_coords.append(obs['robot0_eef_pos'].copy())
                            
                            frame = np.flip(obs['agentview_image'], axis=0).copy()
                            video_frames.append(frame)
                            frame_buffer.append(frame)
                            
                            step += 1
                            if done or info.get("success", False):
                                is_success = True; break
                        if is_success: break
                
                if is_success:
                    successes += 1
                    np.save(os.path.join(save_dir, f"traj_{successes:02d}.npy"), np.array(trajectory_coords))
                    imageio.mimsave(os.path.join(save_dir, f"video_{successes:02d}.mp4"), video_frames, fps=60)
                    print(f"  {policy_type.upper()} Success {successes:02d}/10")
                attempts += 1

        env.close()