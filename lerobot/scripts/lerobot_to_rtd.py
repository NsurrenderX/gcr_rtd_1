import os
import cv2
import torch
import json
import h5py

import numpy as np
import pyarrow.dataset as ds

from scipy.spatial.transform import Rotation as R
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from typing import List
from pathlib import Path
from torchcodec.decoders import VideoDecoder
from tqdm import tqdm

if __name__ == "__main__":
    dataset_root = "/data_16T/lerobot_openx/simpler_bridge_v4"
    data_dir = os.path.join(dataset_root, "data")
    
    print("Scanning dataset...")
    episodes_dict = {}
    chunk_list = os.listdir(data_dir)
    parquet_list = []
    for chunk in chunk_list:
        chunk_path = os.path.join(data_dir, chunk)
        episode_list = os.listdir(chunk_path)
        for episode in episode_list:
            episode_id = episode.split(".")[0]
            episodes_dict[episode_id] = {}
            episode_path = os.path.join(chunk_path, episode)
            episodes_dict[episode_id]["data_path"] = episode_path
            episodes_dict[episode_id]['video_path'] = {}
            
    for episode in tqdm(episodes_dict.keys()):
        data_path = episodes_dict[episode]['data_path']
        dataset = ds.dataset(data_path, format="parquet")
        
        for batch in dataset.to_batches(batch_size=1):
            data_dict = batch.to_pydict()
            # print(data_dict.keys())
            # print(data_dict['task_index'])
            quat_dims = range(6, 10)
            quat_length = 0
            for idx in quat_dims:
                quat_length += data_dict['observation.state'][0][idx]*data_dict['observation.state'][0][idx]
            if np.abs(quat_length - 1) > 1e-3:
                print("Quat length is not 1")
                print(data_dict['observation.state'][0][idx])
                print(quat_length)
                break