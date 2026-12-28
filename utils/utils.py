import sys
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
root_path = os.path.abspath(os.path.join(script_dir, "../"))

libero_path = os.path.join(root_path, "LIBERO")
model_path = os.path.join(root_path, "model")

if libero_path not in sys.path:
    sys.path.insert(0, libero_path)
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)
if model_path not in sys.path:
    sys.path.insert(0, model_path)


import numpy as np
import torch
import cv2
import h5py
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
import glob
import imageio
from matplotlib.animation import FuncAnimation
import matplotlib as mpl
from scipy.spatial.transform import Rotation as R
import textwrap
from libero.libero import benchmark
from libero.libero.envs.env_wrapper import ControlEnv
from libero.libero.utils import get_libero_path

mpl.rcParams['animation.embed_limit'] = 500.0


def draw_text(img, text, position, font, font_scale, color, color_border, thickness, max_width):

  # Take the words
  words = text.split(" ")
  lines = []
  current_line = ""

  # Iterating over the words, we add to a line only if the line width is not exceeding the max_width
  for word in words:
     line = current_line + word + " "
     (line_width, _), _ = cv2.getTextSize(line, font, font_scale, thickness) # Taking the width

     if line_width < max_width:
        current_line = line
     else:
        lines.append(line)
        current_line = word + " "

  lines.append(current_line) # for the last line is needed

  x, y = position
  
  for line in lines:
    
    cv2.putText(img, line, (x,y), font, font_scale, color_border, thickness+2) # Border
    cv2.putText(img, line, (x,y), font, font_scale, color, thickness)
    y += int(20 * font_scale + 5) # y spaces between lines

def resample_data(hdf5_path, output_dir, task_id, task_suite_name):

  benchmark_dict = benchmark.get_benchmark_dict() # dictionary of the type {"<task_suite_name>": <task_suite_class>} (Ex. "libero_spatial": <class 'libero.libero.benchmark.LIBERO_SPATIAL'>)
  task_suite = benchmark_dict[task_suite_name]() # task suite is a class that represents a set of different tasks, we'll retrieve a specific task with the task_id
  
  # From the entire path name ./path_to_file1/file1.hdf5 take only the final part file1.hdf5 eliminating .hdf5 
  task_name = os.path.basename(hdf5_path).replace("_demo.hdf5","")
  task = task_suite.get_task(task_id)
  task_name = task.name # the name of the task as "KITCHEN_SCENE_1_put_the_black_bowl_at_the_front_on_the_coffee_table"  
  task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
  

  # Args for environment initialization
  env_args = {
      "bddl_file_name": task_bddl_file, # path of the BDDL file
      "camera_heights": 256,
      "camera_widths": 256,
      "camera_names": ["agentview", "robot0_eye_in_hand"],
      "has_renderer": False, # If True, open the MuJoCo screen to render the env
      "has_offscreen_renderer": True, # If True, save images rendered to create a video
      "use_camera_obs": True, # If True, the "obs" will include camera observations (e.g., RGB images) that can be used to create a video.
      "controller": "OSC_POSE",
      "control_freq": 20
  }

  env = ControlEnv(**env_args) # create the env class
  env.seed(0) # set a seed for reproducibility

  try:
    parent_directory = os.path.dirname(hdf5_path)
    dataset_name = os.path.basename(parent_directory)

    dataset_dir = os.path.join(output_dir, dataset_name)
    os.makedirs(dataset_dir, exist_ok=True)
    
    task_output_dir = os.path.join(output_dir, dataset_name, str(task_id))
    os.makedirs(task_output_dir, exist_ok=True)
    
    # Create a dir for gifs
    gif_output_dir = os.path.join(task_output_dir, 'gifs')
    os.makedirs(gif_output_dir, exist_ok=True)

    # Create a data dir to save .pt file 
    data_output_dir = os.path.join(task_output_dir, 'data')
    os.makedirs(data_output_dir, exist_ok=True)

    if not hdf5_path:
      raise FileNotFoundError(f"No file founded in {hdf5_path}. Please download the LIBERO Dataset through the command 'python benchmark_scripts/download_libero_datasets.py'")
    
    # Dictionary we will save in json to remember correspondances between tasks and name id that we save
    preprocessing_info = {}
    
    preprocessing_info[task_id] = task_name # saving the correspondances (ex. '0': 'KITCHEN_SCENE3_turn...')

    with h5py.File(hdf5_path, 'r') as f:
        
        # problem_info is a dict of the type .. that contain 'language_instruction'
        problem_info = json.loads(f['data'].attrs['problem_info'])
        text_instruction = problem_info['language_instruction'] 
        preprocessing_info['text_instruction'] = text_instruction 
        
        demo_data = f['data']
        demo_keys = sorted(list(demo_data.keys()))

        # These counters are used to count how much demos we save and how much we discard after the resampling procedure
        saved_demos = 0
        discarded_demos = 0
        discard_reasons = {}
        
        for demo_id in tqdm(demo_keys, desc=f"Task {task_id}: {task_name}"):
          
          env.reset()
          
          demo = demo_data[demo_id]

          actions = demo['actions'][:].tolist()
          states = demo['states'][:]

          obs = env.set_init_state(states[0]) # set the init_state from the demo

          #frames = [] 
          #joint_states = []
          #zero_action = [0.0]*7
          frames = [np.flip(obs["agentview_image"], axis=0).copy()]
          frames_eye_in_hand = [np.flip(obs["robot0_eye_in_hand_image"], axis=0).copy()]
          joint_states = [obs["robot0_joint_pos"].copy()]
          executed_actions = []
          
          #obs, _, _, _ = env.step(zero_action)
          #frame = np.flip(obs["agentview_image"], axis=0)
          #frames.append(frame)
          #joint_states.append(obs["robot0_joint_pos"])

          # Trajectory execution
          for i, action in enumerate(actions):
              
              obs, _, done, _ = env.step(action)
                          
              frames.append(np.flip(obs["agentview_image"], axis=0).copy())
              frames_eye_in_hand.append(np.flip(obs["robot0_eye_in_hand_image"], axis=0).copy())
              joint_states.append(obs["robot0_joint_pos"].copy())
              executed_actions.append(action)

              if done: 
                break

          try:
            n_actions = len(executed_actions)
            assert np.asarray(frames).shape == (n_actions + 1, 256, 256, 3), "Invalid agentview shape"
            assert np.asarray(frames_eye_in_hand).shape == (n_actions + 1, 256, 256, 3), "Invalid eye-in-hand shape"
            assert np.asarray(joint_states).shape == (n_actions + 1, 7), "Invalid joint states shape"
            assert np.asarray(executed_actions).shape == (n_actions, 7), "Invalid actions shape"

            assert np.isfinite(joint_states).all(), "NaN/Inf in joint states"
            assert np.isfinite(executed_actions).all(), "NaN/Inf in actions"
            assert env.check_success(), "Replay unsuccessful"

          except AssertionError as e:
            discarded_demos += 1
            reason = str(e)
            discard_reasons[reason] = discard_reasons.get(reason, 0) + 1
            tqdm.write(f"[DISCARDED] Task {task_id} | Demo {demo_id}: {reason}")
            continue
          #actions.append(zero_action)

          data = {
              "frames": np.stack(frames).astype(np.uint8),
              "frames_eye_in_hand": np.stack(frames_eye_in_hand).astype(np.uint8),
              'text_instruction': text_instruction,
              'joint_states': torch.from_numpy(np.array(joint_states)).float(),
              'actions': torch.tensor(executed_actions, dtype=torch.float32)
          }

          save_name = f"task_{task_id}_{demo_id}.pt"
          torch.save(data, os.path.join(data_output_dir, save_name))
          saved_demos += 1
          
          # Saving a GIF 
          gif_frames = []

          for frame_to_gif in frames:
              # Copying the image
              img = frame_to_gif.copy()

              # Drawing the text into the image 
              draw_text(
                img = img,
                text = text_instruction,
                position = (10,240),
                font = cv2.FONT_HERSHEY_SIMPLEX,
                font_scale = 0.25,
                color = (255,255,255),
                color_border = (0,0,0),
                thickness = 1,
                max_width = 200
              )

              gif_frames.append(img)
          
          gif_path = os.path.join(gif_output_dir, f"task_{task_id}_{demo_id}.gif")
          imageio.mimsave(gif_path, gif_frames, duration=50, loop=0)

    print(f"Task {task_id} | Saved: {saved_demos} | Discarded: {discarded_demos}")
    print(f"Discard reasons: {discard_reasons}") 
    preprocessing_info["total_demos"] = len(demo_keys)
    preprocessing_info["successful_demos"] = saved_demos
    preprocessing_info["failed_demos"] = discarded_demos
    preprocessing_info["failure_reasons"] = discard_reasons   
    # Saving the correspondance map in json file
    with open(os.path.join(task_output_dir, f'info.json'), 'w') as f:
      json.dump(preprocessing_info, f, indent=4)

  finally:
     env.close()
     del env

'''
def preprocess_data(data_dir, output_dir, vision_backbone, language_backbone):
   
  # Create the output directory if it does not exist where to save the .pt file
  # The data_dir is a path of the type ../resampled_data/libero_goal/1 where we extract "libero_goal" as dataset_name and '1' as task_id
  dataset_name = data_dir.split('/')[-2] 
  task_id = data_dir.split('/')[-1] 
  os.makedirs(os.path.join(output_dir, dataset_name, task_id), exist_ok=True) # create the directory of the type ./processed_data/libero_goal/2

  # List of all the path files .pt resampled (Ex. task_2_demo_2.pt) 
  files = sorted(glob.glob(os.path.join(data_dir, 'data', '*.pt')))

  # Dictionary we will save in json to remember correspondances between tasks and name id that we save
  preprocessing_info = {}
   
  # We'll preprocess the dataset using the model backbones to speed up the training (because model backbones are frozen during training)
  device = vision_backbone.device
  
  # Reading the old file to store the correspondance between task_id and task instruction
  with open(os.path.join(data_dir, 'info.json'), encoding='utf-8') as f:
     info = json.load(f)

  sample_data = torch.load(files[0], weights_only=False)
  text_instruction = sample_data.get('text_instruction', "")

  preprocessing_info = {
        "task_id": task_id,
        "task_name": info.get(task_id, "unknown_task"),
        "text_instruction": text_instruction,
    }

  # Saving the correspondance map in json file
  with open(os.path.join(output_dir, dataset_name, task_id, 'preprocessing_info.json'), 'w') as f:
    json.dump(preprocessing_info, f)

  # Preprocessing using the CLIP ENCODER backbone if needed
  with torch.no_grad():
    z_tokens = language_backbone.tokenization(text_instruction)
    z_text = language_backbone(z_tokens).cpu()

  # Iterating in all the file paths: each file is formed by different "demo" with a demo_id: 'demo_1', 'demo_2' ...
  for file_path in tqdm(files, desc=f"Task ID: {task_id}"):
    
    # From the entire path name ./path_to_file1/file1.pt take only the final part file1.pt eliminating .pt
    demo_name = os.path.basename(file_path).replace(".pt","")
    save_path = os.path.join(output_dir, dataset_name, task_id, f'{demo_name}.pt')

    # Check if some files exist yet for previous run of preprocess. If it exist, try to load and continue the loop to other demo
    # Otherwise remove it and recompute the preprocessing for it
    if os.path.exists(save_path):
       try:
            torch.load(save_path, weights_only=True)
            print(f"File {demo_name} just exist! Continue")
            continue 
       except (EOFError, RuntimeError, Exception):
            print(f"File {demo_name} corrupted, computing feature again...")
            os.remove(save_path) 
       continue
    
    # Loading all the important informations
    resampled_data = torch.load(file_path, weights_only=False)
    frames = resampled_data['frames']
    text_instruction = resampled_data['text_instruction']
    joint_states = resampled_data['joint_states'].numpy()
    actions = resampled_data['actions'].numpy()

    # From a sequence of frames as (1,2,3,4) I want to create another sequence that contain each pair (1,2,2,3,3,4)
    # because V JEPA takes (1,2) - (2,3) - (3,4) to extract z_obs features!
    frames_repeated = np.repeat(frames, 2, axis=0) # this create (1,1,2,2,3,3,4,4)
    frames_repeated = frames_repeated[1:-1] # eliminate first and last frame (1,2,2,3,3,4)

    # Copying for num_frames the first frame (needed for inference)
    #frames_firstRepeated = np.repeat(frames_repeated[0:1], num_frames, axis = 0)
    #frames_padded = np.concatenate([frames_firstRepeated, frames_repeated], axis = 0)

    # Save the actions that are 7D values of the type (Dx, Dy, Dz, Drx, Dry, Drz, Dgripper)
    # where D means delta values of translations (first three), axis angle orientation (second three)
    # while Dgripper is [-1, 0, 1] discrete values means [open, nochange, close] the gripper
    # We need to put zero actions for the num_frames repeated first frame!
    #action_padding = np.zeros((num_frames // 2, action_dim))
    #actions_padded = np.concatenate([action_padding, actions], axis=0)

    # We do the same padding for joints
    #joint_padding = np.repeat(joint_states[0:1], num_frames // 2, axis = 0)
    #joints_states_padded = np.concatenate([joint_padding, joint_states], axis=0)

    # We return a dictionary with raw data or processed data with feature extraction depending on the modality chosen
    with torch.no_grad():
      # VJEPA takes the frames (Ex. 90), compute the tubelets T = 90/2 = 45 and for each pair of frames return 256 tokens (i.e. 45x256 = 11520 tokens)
      z_frames = vision_backbone.preprocess_frames(frames_repeated)
      z_obs = vision_backbone(z_frames).cpu()
      
      # To avoid saturating the VRAM, we preprocess frames in chunks of 30 frames with the V-JEPA encoder
      #z_obs_chunks = []

      #for i in range(0, z_frames.shape[0], chunk_size):
        
      #  batch_chunk = z_frames[i : i + chunk_size].to(device)
        
      #  z_chunk = vision_backbone(batch_chunk).cpu() 
        #z_obs_chunks.append(z_chunk)
        
    #    del batch_chunk

    #z_obs = torch.cat(z_obs_chunks, dim=1)

    # Cutting actions and states that exceed the dimensione of z_obs steps
    steps = z_obs.shape[1] // 256  

    # Tronchiamo azioni e giunti per farli combaciare al 100%
    
    if actions.shape[0] > steps:
        actions = actions[:steps]
        joint_states = joint_states[:steps]
    
    
    #print(f"frames: {frames.shape}")
    #print(f"frames repeated: {frames_repeated.shape}")
    #print(f"frames padded: {frames_padded.shape}")
    #print(f"z_obs: {z_obs.shape}")
    #print(f"joint_states: {joints_states_padded.shape}")
    #print(f"actions: {actions_padded.shape}")
      
    data = {"z_obs": z_obs.half(), # saving in float16 to save space
            "z_text": z_text.half(), # saving in float16 to save space
            "joint_states": torch.from_numpy(joint_states).float(),
            "actions": torch.from_numpy(actions).float(),
            }
  
    # saving something like task_0_demo_1.pt, you can see from task_map.json file that '0' is 'KITCHEN_SCENE....'ù
    torch.save(data, save_path)
''' 

def demo_animator(demo_pt_path):
  
  # Load the demo from the path as a dictionary
  demo = torch.load(demo_pt_path)

  # Load frames, text and end effector states tensors and transform in numpy
  frames = demo["frames"].numpy() # (steps, 256,256,3)
  text_instruction = demo["text_instruction"] # is text
  ee_states = demo["ee_states"] # (steps, 7)

  # Extract traj (trajectory), ori (axis-angle orientation), gripper (gripper open/close values)
  traj = ee_states[:, :3]
  ori = ee_states[:, 3:6]
  gripper = ee_states[:, 6]

  # Normalize values of gripper between [0,1] only for visualization of a bar plot
  gripper_norm = (gripper - gripper.min())/(gripper.max() - gripper.min()) 

  # Create a plot with 2x2 cells
  fig = plt.figure(figsize=(16,7))
  grid = fig.add_gridspec(2,2, width_ratios=[1,1], height_ratios=[1, 0.1])

  # Create the subplots 
  # upper left: the video gif
  # upper right: a 3D plot of the trajectory and orientation (as a ref frame that rotate) of the end effector
  # lower right: a bar plot to indicate the opening and closing of the end effector
  ax_video = fig.add_subplot(grid[0,0])
  ax_3dplot = fig.add_subplot(grid[0,1], projection='3d') # projection 3d means not a flat plot but 3d plot
  ax_gripper = fig.add_subplot(grid[1,1]) # this is an horizontal bar under the 3d plot to indicate the opening and closing of the gripper

  # Initialization of the ax_video
  ax_video.axis("off") # for the video we do not show axis
  im = ax_video.imshow(frames[0]) # initialization with first frame
  instruction_wrapped = "\n".join(textwrap.wrap(f"Instruction: {text_instruction}", width=50))
  ax_video.set_title(f"{instruction_wrapped}", fontsize=12) # Show as title the text instruction

  # Initialization of the ax_3dplot
  # q_x, q_y, q_z are the three vectors of the reference frame
  ax_3dplot.plot(traj[:,0], traj[:,1], traj[:,2], 'k--', alpha=0.8, zorder=1) # scatter plot of point in the trajectory
  q_x = ax_3dplot.quiver(X=0, Y=0, Z=0, U=0, V=0, W=0, color='r', length=0.05, zorder=5)  # x,y,z are the point of origin of the vector, u,v,w are the components of the vector
  q_y = ax_3dplot.quiver(X=0, Y=0, Z=0, U=0, V=0, W=0, color='g', length=0.05, zorder=5)
  q_z = ax_3dplot.quiver(X=0, Y=0, Z=0, U=0, V=0, W=0, color='b', length=0.05, zorder=5)

  ax_3dplot.view_init(elev=15, azim=45) # orientation of the 3D view
  ax_3dplot.set_xlabel('X [m]') # setting labels X, Y, Z for all axis
  ax_3dplot.set_ylabel('Y [m]')
  ax_3dplot.set_zlabel('Z [m]')

  # Select indices of steps where the gripper change the state (from Open (1) -> Closed (0) or viceversa)
  # change_state is a list formed by 0 where the robot gripper do not change the state or +1 (Open->Closed) and -1 (Closed -> Open)
  is_closed = gripper_norm < 0.7  # List of boolean False,True depending if the value is greater or less of 0.7
  change_state = np.diff(is_closed.int()) # transforming False = 0 and True = 1 and doing differences of element at next position minus element at current position
  indices_open = np.where(change_state == -1)[0] # returning the indices where we have -1 (from Closed -> Open)
  indices_closed = np.where(change_state == 1)[0] # returning the indices where we have +1 (from Open -> Closed)

  # Create four invisible line with color r, g, b and labels for the legend of orientaton axis and orange for the gripper closed legend
  line_x = ax_3dplot.plot([], [], [], color='r', label='X-axis')[0]
  line_y = ax_3dplot.plot([], [], [], color='g', label='Y-axis')[0]
  line_z = ax_3dplot.plot([], [], [], color='b', label='Z-axis')[0]
  line_gripper_closed = ax_3dplot.plot([], [], [], 'o', color='magenta', label='Gripper open Point')[0]
  line_gripper_open = ax_3dplot.plot([], [], [], 'o', color='cyan', label='Gripper closed Point')[0]

  # legend take all elements with label (the three lines) and add to a legend block upper right
  ax_3dplot.legend(loc='upper right', fontsize=10)

  # Imposta il rapporto tra gli assi a 1:1:1
  ax_3dplot.set_box_aspect([1,1,1])

  # Draw in the trajectory all the point in which the gripper is closed
  if len(indices_open) > 0:
      ax_3dplot.scatter(traj[indices_open, 0], 
                        traj[indices_open, 1], 
                        traj[indices_open, 2], 
                        color='magenta', s=50, label='Gripper Open', zorder=5)
      
  if len(indices_closed) > 0:
    ax_3dplot.scatter(traj[indices_closed, 0], 
                      traj[indices_closed, 1], 
                      traj[indices_closed, 2], 
                      color='cyan', s=50, label='Gripper Closed', zorder=5)


  # Initialization of the ax_gripper
  ax_gripper.set_title("Gripper")
  ax_gripper.set_xlim(0,1)  # initialize a bar from 0 to 1
  ax_gripper.set_yticks([]) # no y ticks
  ax_gripper.set_xticks([0,1]) # two ticks for the x axis
  ax_gripper.set_xticklabels(['Closed', 'Open'])
  bar = ax_gripper.barh(y=[0], width=[gripper_norm[0]], color='black', height=0.1) # initialization of the bar

  # define a nested "update" function to update ax_video, ax_3dplot and ax_gripper (t is the step)
  def update(t):

    # Update the ax_video
    im.set_array(frames[t])

    # Update of the ax_3dplot
    nonlocal q_x, q_y, q_z # nonlocal says to update the previous defined variables
    # Firstly remove the previous arrows
    q_x.remove()
    q_y.remove()
    q_z.remove()
    # Extract the pos (x,y,z values where to origin the vectors at frame t)
    pos = traj[t]
    # Extract the ori Axis Angle values and build the corresponding rotation Matrix
    # the columns of the Rotation Matrix are orthonormal vector that compose the U,V,W components in quiver!
    # R_Matrix = [q_x, q_y, q_z], each vector is a column! It means we take U,V,W as the components of that column
    R_Matrix = R.from_rotvec(ori[t]).as_matrix()
    q_x = ax_3dplot.quiver(X=pos[0], Y=pos[1], Z=pos[2], U=R_Matrix[0,0], V=R_Matrix[1,0], W=R_Matrix[2,0], color='r', length=0.05)  # x,y,z are the point of origin of the vector, u,v,w are the components of the vector
    q_y = ax_3dplot.quiver(X=pos[0], Y=pos[1], Z=pos[2], U=R_Matrix[0,1], V=R_Matrix[1,1], W=R_Matrix[2,1], color='g', length=0.05)
    q_z = ax_3dplot.quiver(X=pos[0], Y=pos[1], Z=pos[2], U=R_Matrix[0,2], V=R_Matrix[1,2], W=R_Matrix[2,2], color='b', length=0.05)

    # Update of the ax_gripper
    bar[0].set_width(gripper_norm[t])

    return im, q_x, q_y, q_z, bar
  
  ani = FuncAnimation(fig=fig, func=update, frames=len(frames), interval=50, blit=False)
  plt.tight_layout()
  plt.close(fig)
  return ani


'''
def process_data(episode, num_frames, fps, window_second_size, lang_keys, dataset):
  # Function that having

  # Take the entire episode steps and load the single episode in RAM
  #steps = list(episode['steps'])

  num_steps = 0
  for _ in episode['steps']:
    num_steps += 1

  window_steps = window_second_size * fps # compute how much steps in our window we take

  # If the video is less then tot seconds we skip the video returning None 
  if num_steps < window_steps:
    return None, None, None, None, None, None
  
  # Otherwise we'll take the tot seconds videos in the middle part of the episode to try to catch the most "semantic" important motion
  # Compute the middle part of the episode (Ex. ep of 300 steps => ep_mid_idx = 150)
  ep_mid_idx = num_steps // 2
  # The window is centered at ep_mid_idx, it means we take the half of the window size (window_steps//2) and subtract this to the mid idx
  start_idx = ep_mid_idx - (window_steps//2)
  start_idx = max(0,start_idx) # if start_idx is negative, then take the first frame
  # The end_idx is simply start plus the window_steps size
  end_idx = start_idx + window_steps

  # Check if the end index go outside the total number of steps
  if end_idx > num_steps:
    end_idx = num_steps - 1 # take the last frame
    start_idx = max(0, end_idx - window_steps) # the start is 0 if end_idx - window_steps is negative

  indices = np.linspace(start_idx, end_idx, num_frames).astype(int)
  set_indices = set(indices)
  
  video_extracted_seconds = (indices[-1] - indices[0])/fps

  # Create lists of video_frames and states 
  video_frames = []
  states = []

  lang_dict = {key: "" for key in lang_keys}
  found_instruction = False


  if dataset == 'droid':
    # Take all language instructions and create a list with all the texts
    language_instructions = [steps[0][key].numpy().decode('utf-8') for key in lang_keys]
    print(language_instructions)
  elif dataset == 'bridge':
    language_instructions = [steps[0]['observation'][key].numpy().decode('utf-8') for key in lang_keys]


  
  #num_steps = len(steps) # num of total steps of the episode (we have 1 frame RGB per step)
  

  for i, step in enumerate(episode['steps']):

    for key in lang_keys:
            if lang_dict[key] == "": 
                if dataset == "droid":
                    string = step[key].numpy().decode('utf-8').strip()
                else: # bridge
                    string = step['observation'][key].numpy().decode('utf-8').strip()
                
                if string:
                    lang_dict[key] = string
                    found_instruction = True

    # Extract the image at idx, transform to numpy, resize to 256x256 with opencv library and append to video_frames list
    # 'img' is a 3D NumPy array with shape (256, 256, 3) representing [Height, Width, RGB Channels]:
    # [
    #   [[R, G, B], [R, G, B], ...],  <- Row 1: contains 256 pixels (each pixel is a 3-value vector)
    #   [[R, G, B], [R, G, B], ...],  <- Row 2: contains 256 pixels
    #   ...
    #   [[R, G, B], [R, G, B], ...]   <- Row 256
    # ]
    # Inner values (0-255) define the intensity for Red, Green, and Blue respectively.  
    if i in set_indices:
      if dataset == 'droid':
        img = step['observation']['exterior_image_1_left'].numpy()
      elif dataset == 'bridge':
        img = step['observation']['image'].numpy()

      img = cv2.resize(img, (256,256), interpolation=cv2.INTER_AREA)
      video_frames.append(img) 

      # Extract the state (end effector pos+orientation+gripper => 7D state dim) at idx
      # 'state' is a 1D NumPy array with shape (7,) representing the robot's configuration:
      # [
      #   X, Y, Z,        <- End-Effector (EEF) Cartesian position
      #   Roll, Pitch, Yaw, <- EEF Orientation (Euler angles)
      #   Gripper         <- 1D Gripper state (Open/Close value)
      # ]
      # It is formed by concatenating the 6D 'cartesian_position' and the 1D 'gripper_position'.
      if dataset == 'droid':
        state_pr = step['observation']['cartesian_position'].numpy() # 6D position and orientation of the EEF
        state_gripper = step['observation']['gripper_position'].numpy() # 1D gripper position
        state = np.concatenate([state_pr, state_gripper])
      elif dataset == 'bridge':
        state = step['observation']['state'].numpy()

      states.append(state)

  language_instructions = [lang_dict[key] for key in lang_keys]

  # Save the video frames in torch tensor
  # 1. np.stack: Converts the Python List of sixteen (256, 256, 3) arrays into a 
  #    single 4D NumPy array shaped (16, 256, 256, 3) [Frames, Height, Width, Channels].
  # 2. .permute(0, 3, 1, 2): Rearranges the dimensions to (16, 3, 256, 256) 
  #    [Time, Channels, Height, Width] to match the PyTorch 'Channels-First' standard.
  # 3. .byte(): Saves each pixel value (0-255) as a 1-byte unsigned integer (uint8).
  #    This reduces storage/RAM usage compared to float32 without losing data.
  video_pt = torch.from_numpy(np.stack(video_frames)).permute(0, 3, 1, 2).byte() # [16, 3, 256, 256]
  
  # Save the states in torch tensor 
  # 1. np.stack: Converts the Python List of sixteen (7,) arrays into a 
  #    single 2D NumPy array shaped (16, 7) [Frames, State].
  # Before np.stack: [array(7,), array(7,), ...] -> A list of 16 individual 7D vectors
  # After np.stack:  array(16, 7) -> A single 2D matrix where:
  #                  [ 
  #                    [x,y,z,r,p,y,g], -> 7D State of frame 1
  #                    [x,y,z,r,p,y,g], -> 7D State of frame 2
  #                    ...
  #                    [x,y,z,r,p,y,g]  -> 7D State of frame 16
  #                  ]
  # 2. .float(): Saves each state value as a float32 number.
  states_pt = torch.from_numpy(np.stack(states)).float()
  
  # We compute the actions as state_k+1 - state_k (next state minus the actual state). To do this:
  # 1. Compute states_pt[1:]: take the tensor [s_1, s_2, ..., s_15] where s_i is 7D tensor
  # 2. Compute states_pt[:-1]: take the tensor [s_0, s_1, ..., s_14] where s_i is 7D tensor
  # 3. Do the subtraction tensor by tensor [s_1-s_0, s_2-s_1, ..., s_15-s_14] resulting in a tensor [15,7]
  action_pt = states_pt[1:] - states_pt[:-1]

  # Normalize angle differences between [0,2pi] to [-pi,pi]. 
  # In fact before this if we have r1=3.14 (pi) and r0 = -3.14 (-pi) (the robot really do not move)
  # a = 6.28 means a full rotation of 2_pi, but the robot between frames do not move really
  # With normalization a = atan2(0,1) = 0
  action_pt[:, 3:6] = torch.atan2(torch.sin(action_pt[:, 3:6]), torch.cos(action_pt[:, 3:6]))
  
  return video_pt, states_pt, action_pt, language_instructions, found_instruction, video_extracted_seconds


def dataset2path(dataset_name):
  if dataset_name == 'droid':
    version = '1.0.0'
  elif dataset_name == 'language_table':
    version = '0.0.1'
  else:
    version = '0.1.0'
  return f'gs://gresearch/robotics/{dataset_name}/{version}'
'''

   
   

    
   
      
      
      

    
      


    