import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.lines import Line2D

def plot_trajectories(task_id, task_name, root_dir):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Ricerca automatica cartella
    all_folders = os.listdir(root_dir)
    target_folder = next((f for f in all_folders if f"task{task_id}_" in f), None)
    if not target_folder:
        print(f"Cartella per task {task_id} non trovata!")
        return

    base_path = os.path.join(root_dir, target_folder)
    strategies = [("actor", "black", "Actor (Baseline)"),
                  ("refiner", "red", "Refiner")]
    
    # Strumenti per la legenda personalizzata
    legend_elements = [
        Line2D([0], [0], color='black', lw=2, label='Actor Trajectories (Indiv.)', linestyle='--'),
        Line2D([0], [0], color='red', lw=2, label='Refiner Trajectories (Indiv.)', linestyle='--'),
        Line2D([0], [0], color='black', lw=4, label='Actor Mean Path'),
        Line2D([0], [0], color='red', lw=4, label='Refiner Mean Path'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=10, label='Start Point'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=10, label='End Point')
    ]
    
    for folder, color, label in strategies:
        strategy_path = os.path.join(base_path, folder)
        files = [f for f in os.listdir(strategy_path) if f.endswith(".npy")][:2]
        if not files: continue

        # Caricamento e Resampling
        all_trajs = [np.load(os.path.join(strategy_path, f)) for f in files]
        target_len = 100
        resampled = []
        for traj in all_trajs:
            indices = np.linspace(0, len(traj)-1, target_len).astype(int)
            resampled.append(traj[indices])
            # Plot singole (Tratteggiate)
            ax.plot(traj[:, 0], traj[:, 1], traj[:, 2],
                    color=color, alpha=0.6, linewidth=1.2, linestyle='--')
        
        # Plot Media (Solida)
        mean_traj = np.mean(np.array(resampled), axis=0)
        ax.plot(mean_traj[:, 0], mean_traj[:, 1], mean_traj[:, 2],
                color=color, linewidth=4, linestyle='-', alpha=1.0)

        # Plot punti Start (Green) ed End (Blue) sulla traiettoria media
        ax.scatter(mean_traj[0, 0], mean_traj[0, 1], mean_traj[0, 2],
                   color='green', s=100, edgecolors='k', zorder=5)
        ax.scatter(mean_traj[-1, 0], mean_traj[-1, 1], mean_traj[-1, 2],
                   color='blue', s=100, edgecolors='k', zorder=5)

    # Titolo e Legenda ingranditi
    ax.set_title(f"Task {task_id}: {task_name}", fontweight='bold', fontsize=20)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.legend(handles=legend_elements, loc='upper right', fontsize=15)
    
    output_name = f"plot_3d_task{task_id}_final_legend.png"
    plt.tight_layout()
    plt.savefig(output_name, dpi=300)
    print(f"Plot salvato: {output_name}")
    plt.show()

if __name__ == "__main__":
    # Aggiorna il percorso con la tua directory corretta
    qualitative_root = "./results/results_alcor_9/2026_06_27__18_08/qualitative_eval"
    
    for tid in [0, 9]:
        if tid == 0:
            task_name = "Open the middle drawer of the cabinet"
        else:
            task_name = "Put the wine bottle on the rack"
        
        plot_trajectories(tid, task_name, qualitative_root)