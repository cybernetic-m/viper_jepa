import torch
import glob
import os
import numpy as np
from torch.utils.data import Dataset, Subset
from tqdm import tqdm
from collections import defaultdict
from pathlib import Path
import random

class PolicyDataset(Dataset):
    def __init__(self, datasets, task_ids, num_frames, action_chunk_size, full_load_ram=False, single_frame_encoding=False, camera_view="agentview"):

        super(PolicyDataset, self).__init__()

        self.file_paths = []   # a list of all the file paths (Ex. ./resampled_data/libero_10/task_0_demo_0.pt)
        self.datasets = datasets
        self.task_ids = task_ids
        self.full_load_ram = full_load_ram
        self.num_frames = num_frames
        self.action_chunk_size = action_chunk_size
        self.single_frame_encoding = single_frame_encoding # with this option we duplicate each frame to extract 256 features not for pair of frames but for each frame
        if camera_view not in ("agentview", "eye_in_hand", "both"):
            raise ValueError(f"Invalid camera view: {camera_view}")

        self.camera_view = camera_view

        for dataset in self.datasets:
            for task_id in self.task_ids:
                
                task_path = os.path.join('./resampled_data', dataset, str(task_id), 'data', "*.pt") # the generic path of the type "./processed_data/libero_10/*.pt"
                # with glob.glob we create a list of path ['.../task_0_demo_0', '.../task_0_demo_1', ...], one list for all the tasks
                # with extend we do not append list of lists but create a unique list for all the tasks paths
                files_found = sorted(glob.glob(task_path))
                self.file_paths.extend(files_found)
        
        self.file_paths.sort()
        self.all_actions = []
        self.window_indices = []
        
        if self.full_load_ram:
            self.loaded_demos = []

        for data_idx, path in enumerate(tqdm(self.file_paths, desc="Loading Dataset")):
            data = torch.load(path, map_location='cpu', weights_only=False)

            if self.full_load_ram:
                self.loaded_demos.append(data)

            #steps = data['frames'].shape[0]
            
            #for start_idx in range(0, steps):
            #    self.window_indices.append((data_idx,start_idx))
            
            # NEW WINDOW INDICES BASED ON ACTIONS AVAILABLE
            num_actions = data['actions'].shape[0]
            valid_windows = max(0, num_actions - self.action_chunk_size + 1)

            for start_idx in range(valid_windows):
                self.window_indices.append((data_idx, start_idx))

        self.window_indices.sort()
            

    def __len__(self):
        return len(self.window_indices) # the length of the data are all the windows that the model will see in training
    
    def __getitem__(self, index):

        data_idx, current_idx = self.window_indices[index] 

        if self.full_load_ram:
            demo = self.loaded_demos[data_idx]
        else:
            demo_path = self.file_paths[data_idx]
            demo = torch.load(demo_path, map_location='cpu', weights_only=False)
        
        if self.camera_view == "eye_in_hand":
            frames = demo["frames_eye_in_hand"]
        else:
            frames = demo["frames"]

        if self.camera_view == "both":
            frames_eye_in_hand = demo["frames_eye_in_hand"]

        actions = demo['actions'].float()      
        joint_states = demo['joint_states'].float()

        total_steps = frames.shape[0]

        start_frame_idx = current_idx - self.num_frames + 1
        
        if self.single_frame_encoding:
            current_frame = frames[current_idx : current_idx + 1]
            vision_input = np.repeat(current_frame, self.num_frames, axis=0)
            if self.camera_view=="both":
                current_wrist_frame = frames_eye_in_hand[current_idx:current_idx + 1]
                wrist_input = np.repeat(current_wrist_frame, self.num_frames, axis=0)

        elif start_frame_idx >= 0:
            vision_input = frames[start_frame_idx : current_idx + 1]
            if self.camera_view=="both":
                wrist_input = frames_eye_in_hand[start_frame_idx:current_idx + 1]
        else:
            available_frames = frames[0 : current_idx + 1]
            pad_size = self.num_frames - available_frames.shape[0]
            first_frame = frames[0:1] 
            pad_frames = np.repeat(first_frame, pad_size, axis=0)
            vision_input = np.concatenate([pad_frames, available_frames], axis=0)
            if self.camera_view=="both":
                available_wrist = frames_eye_in_hand[0:current_idx + 1]
                first_wrist = frames_eye_in_hand[0:1]
                pad_wrist = np.repeat(first_wrist, pad_size, axis=0)
                wrist_input = np.concatenate([pad_wrist, available_wrist], axis=0)
        if self.camera_view=="both":
            vision_input = np.stack([vision_input, wrist_input], axis=0)

        next_idx = current_idx + 1
        if next_idx < total_steps:
            vision_target = frames[next_idx : next_idx + 1]
        else:
            vision_target = frames[-1:]

        vision_input = torch.from_numpy(vision_input).byte().clone()
        vision_target = torch.from_numpy(vision_target).byte().clone()

        '''
        # OLD
        available_actions = actions[current_idx : current_idx + self.action_chunk_size]
        num_extracted = available_actions.shape[0]

        if num_extracted == self.action_chunk_size:
            action_output = available_actions
        elif num_extracted > 0:
            pad_size = self.action_chunk_size - num_extracted
            last_valid_action = available_actions[-1:] 
            pad_actions = last_valid_action.repeat(pad_size, 1)
            action_output = torch.cat([available_actions, pad_actions], dim=0)
        else:
            last_absolute_action = actions[-1:] 
            action_output = last_absolute_action.repeat(self.action_chunk_size, 1)
        
        action_output = action_output[:self.action_chunk_size]
        '''
        # NEW ACTION OUTPUT BASED ON WINDOW INDICES ON ACTIONS AVAILABLE
        action_output = actions[current_idx:current_idx + self.action_chunk_size] 
        joint_input = joint_states[current_idx]
        text_instruction = demo['text_instruction']
 
        return {
            'vision_input': vision_input,     
            'text_input': text_instruction,   
            'joint_input': joint_input,       
            'action_seq_target': action_output,
            'vision_target': vision_target
        }

    def split(self, train_ratio=0.7, test_ratio=0.1, val_ratio=0.2, seed=42):
        # Instantiate a dictionary to store the demos 
        # for each task in which the key is the task_id and the value 
        # is a list of demo indices for that task
        demos_by_task = defaultdict(list) 

        for demo_idx, demo_path in enumerate(self.file_paths):
            path = Path(demo_path) # The path is something like "./resampled_data/libero_goal/task_0_demo_0.pt"
            task_id = int(path.parent.parent.name) # Ex. 0, 1, ..., 9 
            suite_name = path.parent.parent.parent.name # Ex. libero_10, libero_goal, ...
            demos_by_task[(suite_name, task_id)].append(demo_idx) # We obtain something like demos_by_task = {('libero_10', 0): [0, 1, 2], ('libero_10', 1): [3, 4, 5], ...}

        rng = random.Random(seed) # Initialize the random number generator with the provided seed for reproducibility

        train_demo_ids = set()
        val_demo_ids = set()
        test_demo_ids = set()

        # task_key is a tuple (suite_name, task_id) and demo_ids is a list of indices for that task
        for task_key, demo_ids in demos_by_task.items():
            shuffled_demo_ids = demo_ids.copy() # Create a copy of the demo_ids list to shuffle without affecting the original
            rng.shuffle(shuffled_demo_ids) # Shuffle the demo indices for this task

            # Compute the number of demos for each split based on the provided ratios
            n = len(shuffled_demo_ids)
            n_train = min(max(1, int(n * train_ratio)), n - 2)
            n_val = min(max(1, int(n * val_ratio)), n - n_train - 1)
            n_test = n - n_train - n_val

            # Assign the shuffled demo indices to the respective splits
            train_demo_ids.update(shuffled_demo_ids[:n_train])
            val_demo_ids.update(shuffled_demo_ids[n_train:n_train + n_val])
            test_demo_ids.update(shuffled_demo_ids[n_train + n_val:])

        # Create lists of indices for train, test and validation windows 
        train_indices = []
        val_indices = []
        test_indices = []

        # window_indices is of the form [(demo_idx, start_idx), ...] where demo_idx is the index of the demo in self.file_paths and start_idx is the starting index of the window in that demo
        # we iterate over self.window_indices = [
        # (0, 0),  # window_idx 0
        # (0, 1),  # window_idx 1
        # (0, 2),  # window_idx 2

        #(1, 0),  # window_idx 3
        #(1, 1),  # window_idx 4

        for window_idx, (demo_idx, _) in enumerate(self.window_indices):
            if demo_idx in train_demo_ids:
                train_indices.append(window_idx)
            elif demo_idx in val_demo_ids:
                val_indices.append(window_idx)
            elif demo_idx in test_demo_ids:
                test_indices.append(window_idx)

        train_subset = Subset(self, train_indices)
        val_subset = Subset(self, val_indices)
        test_subset = Subset(self, test_indices)

        print(f"TRAIN: {len(train_demo_ids)} demos, {len(train_subset)} windows")
        print(f"TEST:  {len(test_demo_ids)} demos, {len(test_subset)} windows")
        print(f"VAL:   {len(val_demo_ids)} demos, {len(val_subset)} windows")

        return train_subset, val_subset, test_subset
