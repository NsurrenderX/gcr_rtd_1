import os
import cv2
import torch
import json
import h5py
import time
import gc

import numpy as np
import pyarrow.dataset as ds

from scipy.spatial.transform import Rotation as R
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed, Future
from typing import List, Dict, Any
from pathlib import Path
from torchcodec.decoders import VideoDecoder
from tqdm import tqdm

OUTPUT_ROOT = "/data_16T/rtd_dataset/"
MAX_SHARD_SIZE = 2 * 1024 * 1024 * 1024  # 2GB
JPEG_QUALITY = 95
DEFAULT_RES = 256
VIDEO_DECODE_THREADS = 8
NUM_EPISODE_THREADS = 16

def create_new_shard(output_dir, split, shard_idx):
    os.makedirs(os.path.join(output_dir, split), exist_ok=True)
    filename = os.path.join(output_dir, split, f"shard_{shard_idx:04d}.hdf5")
    f = h5py.File(filename, "w")
    grp = f.create_group("data")
    return f, grp, filename

class WelfordStatistics:
    """用于流式计算 Mean 和 Std"""
    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.M2 = 0.0

    def update(self, x):
        x = np.array(x, dtype=np.float64)
        if x.ndim == 1: x = x[None, :]
        batch_n = x.shape[0]
        if batch_n == 0: return
        new_n = self.n + batch_n
        batch_mean = np.mean(x, axis=0)
        delta = batch_mean - self.mean
        self.mean += delta * batch_n / new_n
        batch_M2 = np.sum((x - batch_mean) ** 2, axis=0)
        self.M2 += batch_M2 + delta**2 * self.n * batch_n / new_n
        self.n = new_n

    @property
    def std(self):
        if self.n < 2: return np.zeros_like(self.mean)
        return np.sqrt(self.M2 / (self.n - 1))
    
def normalize_angle(x):
    """
    将角度归一化到 [-pi, pi] 之间。
    支持标量和 numpy 数组。
    """
    return (x + np.pi) % (2 * np.pi) - np.pi

def matrix_to_ortho6d(matrix: np.ndarray) -> np.ndarray:
    """
    将旋转矩阵转换为 6D 旋转表示 (Ortho6D)。
    
    Ortho6D 是旋转矩阵的前两列向量。
    如果 R = [c1, c2, c3]，则 Ortho6D = [c1, c2] (Flattened)。
    
    Args:
        matrix (np.ndarray): 形状为 (N, 3, 3) 或 (3, 3) 的旋转矩阵数组。
        
    Returns:
        np.ndarray: 形状为 (N, 6) 的 Ortho6D 数组。
                    格式为 [c1_x, c1_y, c1_z, c2_x, c2_y, c2_z]。
    """
    # 确保输入是三维数组 (N, 3, 3)
    if matrix.ndim == 2:
        matrix = matrix[np.newaxis, ...]
    
    # 1. 提取前两列
    # matrices[:, :, 0] 是第一列 (x轴方向向量 c1)
    # matrices[:, :, 1] 是第二列 (y轴方向向量 c2)
    # 切片操作: 取所有样本，所有行，前两列 -> (N, 3, 2)
    ortho6d_matrix = matrix[..., :, :2]
    
    # 2. 调整维度并展平
    # 我们希望的格式是先放 c1 向量，再放 c2 向量
    # 目前形状是 (N, 3, 2)，即 [[x1, x2], [y1, y2], [z1, z2]]
    # 转置为 (N, 2, 3)，即 [[x1, y1, z1], [x2, y2, z2]]
    ortho6d_matrix = ortho6d_matrix.transpose(0, 2, 1)
    
    # 展平最后两个维度 -> (N, 6)
    # 结果顺序: x1, y1, z1, x2, y2, z2
    ortho6d = ortho6d_matrix.reshape(ortho6d_matrix.shape[0], -1)
    
    return ortho6d

def split_indices(indices: List[int], num_chunks: int) -> List[List[int]]:
    """Split a list of indices into approximately equal chunks."""
    chunk_size = len(indices) // num_chunks
    chunks = []

    for i in range(num_chunks - 1):
        chunks.append(indices[i * chunk_size:(i + 1) * chunk_size])

    # Last chunk may be slightly larger
    chunks.append(indices[(num_chunks - 1) * chunk_size:])
    return chunks

def decode_frame_torchcodec(
    raw_bytes: bytes,
    indices: List[int],
): 
    decoder = VideoDecoder(raw_bytes, seek_mode="approximate")
    frames = decoder.get_frames_at(indices)
    return frames

def convert_to_giventype(data: torch.Tensor, type: int = 1):
    npimg = data.cpu().numpy()
    if npimg.shape[0] in (1, 3, 4):
        npimg = np.transpose(npimg, (1, 2, 0))
    return Image.fromarray(npimg) if type else npimg

def decode_video_frames_torchcodec(
    video_path: Path | str,
    return_type: str = "tensor",
    worker_count: int = 1,
):
    
    video_path = str(video_path)
    with open(video_path, "rb") as f:
        raw_bytes = f.read()
    decoder = VideoDecoder(raw_bytes, seek_mode="approximate")
    total_frames = decoder.metadata.num_frames
    frame_duration = 1 / decoder.metadata.average_fps
    
    frame_list = np.arange(0, total_frames, 1).tolist()
    
    if worker_count == 1:
        frames = decoder.get_frames_at(frame_list)
        frames = frames.data
    else:
        chunks = split_indices(frame_list, num_chunks=worker_count)
        results = []
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [
               executor.submit(decode_frame_torchcodec, raw_bytes, chunk) 
               for chunk in chunks
            ]
            for f in futures:
               results.append(f.result())
        frames = torch.cat([frame_batch.data for frame_batch in results], dim=0)
        
        
    if return_type == "tensor":
        return frames
    elif return_type == "image" or return_type == "numpy":
        actual_type = 1 if return_type == "image" else 0
        to_convert = [(frames[idx], actual_type) for idx in range(frames.shape[0])]
        image_list = []
        with ThreadPoolExecutor(max_workers=worker_count) as conv_exe:
            futures = [conv_exe.submit(convert_to_giventype, data, actual_type) for data, actual_type in to_convert]
            for fut in futures:
                image_list.append(fut.result())
        return image_list
    else:
        raise ValueError(f"Unknown return_type: {return_type}")

def encode_jpg_bytes(img_array):
    """将 numpy 图片编码为 JPEG 字节流"""
    # img_array: (H, W, C) BGR (OpenCV default) or RGB
    # 假设传入的是 RGB (因为 LeRobotDataset 通常处理成 RGB，但如果直接读 cv2 是 BGR)
    # 这里我们直接用 cv2 读取视频，所以是 BGR，cv2.imencode 默认也是处理 BGR
    retval, buffer = cv2.imencode('.jpg', img_array, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    return np.array(buffer).tobytes()

def process_video(video_path):
    """读取整个视频文件并返回 JPEG 字节流列表"""
    frames = []
    frames_list = decode_video_frames_torchcodec(video_path, return_type="numpy", worker_count=8)
    # frame 是 BGR，直接编码为 JPG 即可 (解码时 cv2.imdecode 也是 BGR，再转 RGB)
    # 这样保持了颜色空间的一致性，且写入速度最快
    for frame in frames_list:
        frames.append(encode_jpg_bytes(frame))

    return frames

def process_single_episode(episode_id, rot_fmt, episode_info, tasks_map, source_id):
    """
    单个 Episode 的处理逻辑 (运行在子线程中)。
    读取 Parquet -> 计算 State -> 读取并解码 Video -> 返回结果字典
    """
    try:
        data_path = episode_info['data_path']
        video_paths = episode_info['video_path']
        
        # 1. 读取 Parquet
        dataset = ds.dataset(data_path, format="parquet")
        # 简单检查 schema，防止空文件报错
        if "observation.state" not in dataset.schema.names:
            return None

        # 2. 计算 State
        table = dataset.to_table()
        raw_state_col = table["observation.state"].to_numpy()
        
        if len(raw_state_col) > 0:
            if raw_state_col.dtype == 'O' or isinstance(raw_state_col[0], (np.ndarray, list)):
                raw_state = np.stack(raw_state_col) 
            else:
                raw_state = raw_state_col
        else:
            return None # 空数据

        xyz = raw_state[:, 0:3].astype(np.float32)
        if rot_fmt == "rpy":
            rpy = raw_state[:, 3:6].astype(np.float32)
            rpy = normalize_angle(rpy)
            rot = R.from_euler('xyz', rpy, degrees=False)
            matrices = rot.as_matrix()
            quats = rot.as_quat()
            orthos = matrix_to_ortho6d(matrices)
            gripper = raw_state[:, 7:8].astype(np.float32)
        elif rot_fmt == "quat":
            quats = raw_state[:, 3:7].astype(np.float32)
            rot = R.from_quat(quats)
            matrices = rot.as_matrix()
            orthos = matrix_to_ortho6d(matrices)
            rpy = rot.as_euler('xyz', degrees=False)
            rpy = normalize_angle(rpy)
            gripper = raw_state[:, 7:8].astype(np.float32)
        elif rot_fmt == "full":
            quats = raw_state[:, 6:10].astype(np.float32)
            gripper = raw_state[:, 16:17].astype(np.float32)
            rot = R.from_quat(quats)
            matrices = rot.as_matrix()
            orthos = matrix_to_ortho6d(matrices)
            rpy = rot.as_euler('xyz', degrees=False)
            rpy = normalize_angle(rpy)

        state_data = {
            "eef_trans": xyz,
            "eef_euler": rpy,
            "eef_quat": quats,
            "eef_orth6D": orthos,
            "gripper": gripper
        }
        
        seq_len = len(xyz)

        # 3. 处理 Task Instruction
        task_str = ""
        if "task_index" in table.column_names:
            t_idx = table["task_index"][0].as_py()
            task_str = tasks_map.get(t_idx, "")

        # 4. 处理 Videos (解码 + 编码)
        obs_data = {}
        processed_video_size = 0
        
        for single_obs_key, vid_path in video_paths.items():
            if not os.path.exists(vid_path):
                continue
            
            # 使用较少的线程进行内部解码，因为外部已经并发了
            frames_bgr = decode_video_frames_torchcodec(vid_path, return_type="numpy", worker_count=VIDEO_DECODE_THREADS)
            
            # 长度对齐
            if len(frames_bgr) != seq_len:
                if len(frames_bgr) > seq_len:
                    frames_bgr = frames_bgr[:seq_len]
                else:
                    last_frame = frames_bgr[-1] if len(frames_bgr) > 0 else np.zeros((DEFAULT_RES, DEFAULT_RES, 3), dtype=np.uint8)
                    while len(frames_bgr) < seq_len:
                        frames_bgr.append(last_frame)

            jpg_bytes_list = []
            for frame in frames_bgr:
                encoded = encode_jpg_bytes(frame)
                jpg_bytes_list.append(encoded)
                processed_video_size += len(encoded)
            
            target_key = single_obs_key.split('.')[-1]
            obs_data[target_key] = jpg_bytes_list

        return {
            "episode_id": episode_id,
            "frame_count": seq_len,
            "state_data": state_data,
            "obs_data": obs_data,
            "task_str": task_str,
            "video_size_bytes": processed_video_size
        }

    except Exception as e:
        print(f"[Error] Processing episode {episode_id}: {e}")
        return None

if __name__ == "__main__":
    SOURCE_ID = "simpler"
    LANGUAGE_KEY = "task"
    ORIGINAL_ROTATION = "full"
    stats_calculators = {} 
    current_shard_idx = 0
    actual_root = os.path.join(OUTPUT_ROOT, SOURCE_ID)
    f_h5, grp_data, current_filename = create_new_shard(actual_root, "train", current_shard_idx)
    current_file_size = 0
    

    # 读取单个 Parquet 文件
    dataset_root = "/data_16T/lerobot_openx/simpler_bridge_v4"
    data_dir = os.path.join(dataset_root, "data")
    video_dir = os.path.join(dataset_root, "videos")

    print("Scanning dataset...")
    
    # 1. 读取 tasks.jsonl 获取索引到文本的映射
    tasks = {}
    tasks_path = os.path.join(dataset_root, 'meta', "tasks.jsonl") # [Fix] Removed extra spaces in 'meta'
    if os.path.exists(tasks_path):
        with open(tasks_path, "r") as f:
            lines = f.readlines()
            for line in lines:
                if len(line) <= 4: continue
                task_dict = json.loads(line.strip())
                task_index = task_dict.get("task_index", -1)
                # LeRobot 标准字段通常是 "task"，但也兼容 "task_str"
                task_str = task_dict.get("task", task_dict.get("task_str", ""))
                if task_index >= 0:
                    tasks[task_index] = task_str
    else:
        print(f"Warning: tasks.jsonl not found at {tasks_path}")
                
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

    obs_chunk_list = os.listdir(video_dir)
    obs_key = []
    episode_video_list = []
    for obs_chunk in obs_chunk_list:
        obs_chunk_path = os.path.join(video_dir, obs_chunk)
        obs_key_list = os.listdir(obs_chunk_path)
        for key in obs_key_list:
            if key not in obs_key:
                obs_key.append(key)

    for key in obs_key:
        for chunk in obs_chunk_list:
            chunk_path = os.path.join(video_dir, chunk)
            key_in_chunk = os.path.join(chunk_path, key)
            episodes_obs_in_chunk = os.listdir(key_in_chunk)
            
            for episode in episodes_obs_in_chunk:
                episode_id = episode.split(".")[0]
                assert episode_id in episodes_dict.keys()
                episodes_dict[episode_id]['video_path'][key] = os.path.join(key_in_chunk, episode)

    print(f"Scan complete, found {len(episodes_dict)} episodes, with video key: {obs_key}.")

    episode_ids_list = list(episodes_dict.keys())
    total_episodes = len(episode_ids_list)
    
    # 限制待处理任务队列的大小，防止内存积压
    MAX_PENDING_FUTURES = NUM_EPISODE_THREADS * 3
    
    with ThreadPoolExecutor(max_workers=NUM_EPISODE_THREADS) as executor:
        futures: Dict[Future, str] = {}
        # 初始提交第一批任务
        submit_index = 0
        while submit_index < min(total_episodes, MAX_PENDING_FUTURES):
            ep_id = episode_ids_list[submit_index]
            ep_info = episodes_dict[ep_id]
            fut = executor.submit(process_single_episode, ep_id, ORIGINAL_ROTATION, ep_info, tasks, SOURCE_ID)
            futures[fut] = ep_id
            submit_index += 1
        pbar = tqdm(total=total_episodes, desc="Processing")
        # 循环处理：每完成一个，就提交一个新的，保持内存池稳定
        while futures:
            done_futures = []
            for fut in as_completed(futures):
                done_futures.append(fut)
                break # 只处理一个
            for fut in done_futures:
                ep_id_done = futures.pop(fut)
                try:
                    result = fut.result()
                    if result is not None:
                        # --- 3. 主线程写入 ---
                        if current_file_size > MAX_SHARD_SIZE:
                            f_h5.close()
                            current_shard_idx += 1
                            f_h5, grp_data, current_filename = create_new_shard(actual_root, "train", current_shard_idx)
                            current_file_size = 0
                        episode_id = result['episode_id']
                        demo_grp = grp_data.create_group(episode_id)
                        demo_grp.attrs["frame_count"] = result['frame_count']
                        demo_grp.attrs["source_origin"] = SOURCE_ID
                        
                        # Language
                        dt_str = h5py.special_dtype(vlen=str)
                        lang_ds = demo_grp.create_dataset(LANGUAGE_KEY, (1,), dtype=dt_str)
                        lang_ds[0] = result['task_str']
                        
                        # State & Stats
                        comp_grp = demo_grp.create_group("component")
                        arm_grp = comp_grp.create_group("ARM_0")
                        
                        if "ARM_0" not in stats_calculators:
                            stats_calculators["ARM_0"] = {}

                        for field, data in result['state_data'].items():
                            if data.ndim == 1: data = data[:, None]
                            arm_grp.create_dataset(field, data=data, compression="gzip")
                            
                            if field not in stats_calculators["ARM_0"]:
                                stats_calculators["ARM_0"][field] = WelfordStatistics()
                            stats_calculators["ARM_0"][field].update(data)
                        # Obs
                        obs_grp = demo_grp.create_group("obs")
                        dt_uint8 = h5py.vlen_dtype(np.dtype('uint8'))
                        
                        for key, jpg_list in result['obs_data'].items():
                            img_ds = obs_grp.create_dataset(key, (len(jpg_list),), dtype=dt_uint8)
                            for i, b in enumerate(jpg_list):
                                img_ds[i] = np.frombuffer(b, dtype='uint8')
                        
                        current_file_size += result['video_size_bytes'] + (result['frame_count'] * 128)
                        
                        # [关键] 显式释放大对象
                        del result
                except Exception as e:
                    print(f"Error processing {ep_id_done}: {e}")
                pbar.update(1)
                
                # 周期性 GC，防止碎片
                if pbar.n % 100 == 0:
                    gc.collect()
                if submit_index < total_episodes:
                    new_ep_id = episode_ids_list[submit_index]
                    new_ep_info = episodes_dict[new_ep_id]
                    new_fut = executor.submit(process_single_episode, new_ep_id, ORIGINAL_ROTATION, new_ep_info, tasks, SOURCE_ID)
                    futures[new_fut] = new_ep_id
                    submit_index += 1
        pbar.close()
        
    f_h5.close()
    print("Data conversion finished.")
    # 6. 生成 Meta.json
    print("Generating meta.json...")
    new_obs_key = [o_k.split('.')[-1] for o_k in obs_key]
    meta_stats = {
        "camera_keys": new_obs_key, # 自动记录扫描到的所有相机 key
        "statistics": {
            SOURCE_ID: {
                "components": {}
            }
        },
        'language_key': LANGUAGE_KEY,
        "total_trajectories": len(episodes_dict)
    }
    for comp_name, fields in stats_calculators.items():
        meta_stats["statistics"][SOURCE_ID]["components"][comp_name] = {}
        for field_name, calculator in fields.items():
            mean_val = calculator.mean
            std_val = calculator.std
            # 防止除零
            std_val[std_val < 1e-6] = 1.0
            
            meta_stats["statistics"][SOURCE_ID]["components"][comp_name][field_name] = {
                "mean": mean_val.tolist(),
                "std": std_val.tolist()
            }
    with open(os.path.join(actual_root, "meta.json"), "w") as f:
        json.dump(meta_stats, f, indent=2)
        
    print(f"Meta saved to {os.path.join(actual_root, 'meta.json')}")
