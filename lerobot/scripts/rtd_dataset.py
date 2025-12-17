import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import IterableDataset, DataLoader
from tqdm import tqdm
from scipy.spatial.transform import Rotation as R
import h5py
import numpy as np
import time
import cv2
import glob
import os
import math
import random
import json

# State Format: Currently three formats are supported
# quaterion: [x, y, z, w]
# euler: [roll, pitch, yaw]
# 0--lola: for each arm [eef_trans, eef_quat, gripper]
# 1--pi0: for each arm [eef_trans, eef_euler, gripper]
# 2--xvla: for each arm [eef_trans, eef_orth6D, gripper]
# 3--joint: for each arm [joint_pos, gripper]
STATE_FORMAT = {'lola': 0, 'pi0': 1,'xvla': 2, 'joint': 4, "debug": 3}
NORM_STYLE = {'lola': 1, 'default': 0}
COMPONENT_KEYS = ["ARM_0", "ARM_1", "ARM_2", "ARM_3"]
SKIP_NORMALIZATION_KEYS = {
    "eef_quat", 
    "eef_orth6D", 
    "gripper", 
    "eef_euler" # Euler [-PI, PI] 范围可控，通常也可跳过，避免破坏周期性假设
}

DEFAULT_DIMS = {
    "eef_trans": 3,
    "eef_quat": 4,
    "eef_orth6D": 6,
    "eef_euler": 3,
    "gripper": 1,
    "joint_pos": 7  # 假设 standard arm, 或者根据实际情况调整
}

def check_state_keys(demo_group, state_format):
    if "gripper" not in demo_group:
        return 0
    if state_format < 4:
        if "eef_trans" not in demo_group:
            return 0
    if state_format == 0:
        if "eef_quat" not in demo_group:
            return 0
    elif state_format == 1:
        if "eef_euler" not in demo_group:
            return 0
    elif state_format == 2:
        if "eef_orth6D" not in demo_group:
            return 0
    elif state_format == 4:
        if "joint_pos" not in demo_group:
            return 0
    elif state_format == 3:
        if "eef_quat" not in demo_group or "eef_euler" not in demo_group or "eef_orth6D" not in demo_group:
            return 0
    return 1

def ortho6d_to_matrix(ortho6d: torch.Tensor) -> torch.Tensor:
    """
    将 6D 旋转表示 (Ortho6D) 转换为 3x3 旋转矩阵。
    通常用于神经网络输出层，将预测的 6D 向量恢复为旋转矩阵。
    
    Args:
        ortho6d: 形状为 (..., 6) 的 Tensor。
                 前3维为第一列向量(x_raw)，后3维为第二列向量(y_raw)。
    
    Returns:
        matrix: 形状为 (..., 3, 3) 的旋转矩阵 Tensor。
    """
    # 1. 拆分向量
    transfer = False
    if isinstance(ortho6d, np.ndarray):
        transfer = True
        ortho6d = torch.from_numpy(ortho6d)
    
    x_raw = ortho6d[..., 0:3]
    y_raw = ortho6d[..., 3:6]
    
    # 2. 归一化第一个向量得到 x 轴
    # F.normalize 默认处理了分母为0的情况 (eps=1e-12)
    x = F.normalize(x_raw, p=2, dim=-1)
    
    # 3. Gram-Schmidt 正交化得到 y 轴
    # y = y_raw - (x · y_raw) * x
    # 减去 y_raw 在 x 方向上的投影分量，使其垂直于 x
    dot = torch.sum(x * y_raw, dim=-1, keepdim=True)
    y = y_raw - dot * x
    
    # 4. 归一化 y 轴
    y = F.normalize(y, p=2, dim=-1)
    
    # 5. 叉乘得到 z 轴 (遵循右手定则)
    z = torch.cross(x, y, dim=-1)
    
    # 6. 堆叠为矩阵 (作为列向量堆叠)
    # 结果形状 (..., 3, 3)
    matrix = torch.stack((x, y, z), dim=-1)
    if transfer:
        matrix = matrix.numpy()
    return matrix

def safe_read(dataset):
    """
    安全读取 HDF5 数据：
    1. 加上 [:] 确保真正读取到内存
    2. 如果是 1D 数据 (T,)，转换为 (T, 1) 以便 concatenate
    """
    data = dataset[:] # Critical: Read from disk to memory
    if data.ndim == 1:
        data = data[:, np.newaxis]
    return data

def assemble_stats_vector(comp_stats_dict, state_format, norm_style):
    """
    根据 state_format 从单个源的 stats 配置中动态组装 mean/std 向量。
    """
    max_state_idx = max(STATE_FORMAT.values())
    if state_format in STATE_FORMAT:
        state_format = STATE_FORMAT[state_format]
    elif isinstance(state_format, int):
        if state_format not in range(max_state_idx + 1):
             state_format = STATE_FORMAT['lola']
    else:
        state_format = STATE_FORMAT['lola']

    if 'components' not in comp_stats_dict:
        return None

    component_count = 0
    key_to_concat = []

    # 1. 确定有哪些组件 (ARM_0, ARM_1...)
    for component_key in COMPONENT_KEYS:
        if component_key in comp_stats_dict['components']:
            component_count += 1
            key_to_concat.append(component_key)
    
    if component_count == 0:
        return None

    all_stats = []
    for key in key_to_concat:
        # 这里获取的是具体组件的 dict，例如 ARM_0 的 dict
        comp_stats = comp_stats_dict['components'][key]
        
        # Helper to get array from list safely
        def get_arr(field, style=1):
            default_dim = DEFAULT_DIMS.get(field, 1)
            zeros = np.zeros(default_dim, dtype=np.float32)
            ones = np.ones(default_dim, dtype=np.float32)
            
            # 1. 如果处于 Skip 模式，直接返回 0/1
            if style and field in SKIP_NORMALIZATION_KEYS:
                # 无论 meta.json 有没有，都强行不归一化
                return zeros, ones
            # 2. 如果 meta.json 缺失该字段，返回 0/1 (fallback)
            if field not in comp_stats:
                # print(f"Warning: Stats for {field} missing, skipping normalization.")
                return zeros, ones
            # 3. 正常读取
            return np.array(comp_stats[field]['mean'], dtype=np.float32), \
                   np.array(comp_stats[field]['std'], dtype=np.float32)

        g_m, g_s = get_arr('gripper', style=norm_style)
        # Ensure dimensions match convention
        g_m = np.atleast_1d(g_m)
        g_s = np.atleast_1d(g_s)

        if state_format == 0: # lola
            t_m, t_s = get_arr('eef_trans', style=norm_style)
            q_m, q_s = get_arr('eef_quat', style=norm_style)
            arm_mean = np.concatenate([t_m, q_m, g_m])
            arm_std = np.concatenate([t_s, q_s, g_s])
            
        elif state_format == 1: # pi0
            t_m, t_s = get_arr('eef_trans', style=norm_style)
            e_m, e_s = get_arr('eef_euler', style=norm_style)
            arm_mean = np.concatenate([t_m, e_m, g_m])
            arm_std = np.concatenate([t_s, e_s, g_s])
            
        elif state_format == 2: # xvla
            t_m, t_s = get_arr('eef_trans', style=norm_style)
            o_m, o_s = get_arr('eef_orth6D', style=norm_style)
            arm_mean = np.concatenate([t_m, o_m, g_m])
            arm_std = np.concatenate([t_s, o_s, g_s])
            
        elif state_format == 3: # debug
            t_m, t_s = get_arr('eef_trans', style=norm_style)
            o_m, o_s = get_arr('eef_orth6D', style=norm_style)
            e_m, e_s = get_arr('eef_euler', style=norm_style)
            q_m, q_s = get_arr('eef_quat', style=norm_style)
            arm_mean = np.concatenate([t_m, o_m, e_m, q_m, g_m])
            arm_std = np.concatenate([t_s, o_s, e_s, q_s, g_s])
            
        elif state_format == 4: # joint
            j_m, j_s = get_arr('joint_pos', style=norm_style)
            arm_mean = np.concatenate([j_m, g_m])
            arm_std = np.concatenate([j_s, g_s])
            
        all_stats.append((arm_mean, arm_std))
    
    if not all_stats:
        return None

    # Flatten all arms
    total_mean = np.concatenate([x[0] for x in all_stats])
    total_std = np.concatenate([x[1] for x in all_stats])
    
    return total_mean, total_std

def concat_state(demo_group, state_format):
    max_state_idx = max(STATE_FORMAT.values())
    if state_format in STATE_FORMAT:
        state_format = STATE_FORMAT[state_format]
    elif isinstance(state_format, int):
        if state_format in range(max_state_idx):
            state_format = state_format
        else:
            print(f"Invalid state format: {state_format}, using default format: lola")
            state_format = STATE_FORMAT['lola']
    else:
        print(f"Invalid state format: {state_format}, using default format: lola")
        state_format = STATE_FORMAT['lola']
    
    component_count = 0
    key_to_concat = []
    for component_key in COMPONENT_KEYS:
        if component_key in demo_group['component']:
            if check_state_keys(demo_group['component'][component_key], state_format):
                component_count += 1
                key_to_concat.append(component_key)
                
    if component_count == 0:
        print(f"Warning! No valid component found in demo {demo_group.name}")
        return np.zeros((0, 0), dtype=np.float32)
    
    all_state = []
    for key in key_to_concat:
        comp_grp = demo_group['component'][key]
        # 使用 safe_read 读取并修复维度，防止 (T,) 和 (T, 3) 拼接报错
        gripper = safe_read(comp_grp['gripper'])

        if state_format == 0:
            eef_trans = safe_read(comp_grp['eef_trans'])
            eef_quat = safe_read(comp_grp['eef_quat'])
            state = np.concatenate([eef_trans, eef_quat, gripper], axis=1)
        elif state_format == 1:
            eef_trans = safe_read(comp_grp['eef_trans'])
            eef_euler = safe_read(comp_grp['eef_euler'])
            state = np.concatenate([eef_trans, eef_euler, gripper], axis=1)
        elif state_format == 2:
            eef_trans = safe_read(comp_grp['eef_trans'])
            eef_orth6D = safe_read(comp_grp['eef_orth6D'])
            state = np.concatenate([eef_trans, eef_orth6D, gripper], axis=1)
        elif state_format == 3:
            eef_trans = safe_read(comp_grp['eef_trans'])
            eef_orth6D = safe_read(comp_grp['eef_orth6D'])
            eef_euler = safe_read(comp_grp['eef_euler'])
            eef_quat = safe_read(comp_grp['eef_quat'])
            state = np.concatenate([eef_trans, eef_orth6D, eef_euler, eef_quat, gripper], axis=1)
        elif state_format == 4:
            joint_pos = safe_read(comp_grp['joint_pos'])
            state = np.concatenate([joint_pos, gripper], axis=1)
            
        all_state.append(state)
    return np.concatenate(all_state, axis=1)

class RobotTrajectoryDataset(IterableDataset):
    def __init__(self, 
                 data_root, 
                 split='train', 
                 img_size=(256, 256), 
                 cache_size_mb=4,
                 min_seq_len=10,
                 # === 配置参数 (默认值为 None 以支持自动从 meta.json 读取) ===
                 state_format=None,
                 camera_keys=None,       
                 state_keys=None,               
                 action_key=None,                
                 language_key=None,
                 normalize_state=True,
                 norm_style='lola'):            
        """
        Args:
            data_root (str): 数据集根目录，目录下应包含 meta.json
            split (str): 'train' 或 'val'
            img_size (tuple): 图像 resize 目标尺寸 (H, W)
            cache_size_mb (int): HDF5 缓存大小 (MB)
            min_seq_len (int): 采样的最小序列长度
            camera_keys (list, optional): 覆盖 meta.json 中的 camera_keys
            state_keys (list, optional): 覆盖 meta.json 中的 state_keys
            action_key (str, optional): 覆盖 meta.json 中的 action_key
            language_key (str, optional): 覆盖 meta.json 中的 language_key
        """
        super().__init__()
        self.data_root = data_root
        self.img_size = img_size
        self.cache_size = cache_size_mb * 1024 * 1024
        self.min_seq_len = min_seq_len
        self.normalize_state = normalize_state
        self.norm_style = NORM_STYLE[norm_style] if norm_style in NORM_STYLE else NORM_STYLE['default']
        
        # === 1. 尝试加载 meta.json ===
        meta_path = os.path.join(data_root, "meta.json")
        meta_config = {}
        if os.path.exists(meta_path):
            try:
                with open(meta_path, 'r') as f:
                    meta_config = json.load(f)
                print(f"[{split}] Loaded dataset config from {meta_path}")
            except Exception as e:
                print(f"[Warning] Failed to load meta.json: {e}")
        else:
            print(f"[{split}] Warning: meta.json not found in {data_root}, using defaults or args.")

        # === 2. 配置优先级: 显式传入参数 > meta.json > 硬编码默认值 ===
        # 这种设计允许你在代码中临时覆盖 meta.json 的配置
        self.camera_keys = camera_keys if camera_keys is not None else meta_config.get('camera_keys', ['main_view_rgb'])
        self.state_keys = state_keys if state_keys is not None else meta_config.get('state_keys', ['state'])
        self.action_key = action_key if action_key is not None else meta_config.get('action_key', 'actions')
        self.language_key = language_key if language_key is not None else meta_config.get('language_key', 'task')
        self.state_format = state_format if state_format is not None else meta_config.get('state_format', 'lola')
        
        # === 3. 加载并组装所有 Source 的统计信息 ===
        # 结构: self.stats_map = { 'source_name': (mean_tensor, std_tensor) }
        self.stats_map = {}
        raw_stats = meta_config.get('statistics', {})
        
        # 直接假设 meta.json 使用了多源格式: {source_id: {components: ...}}
        print(f"[{split}] Loading multi-source statistics format.")
        for source_id, source_conf in raw_stats.items():
            # source_conf 应包含 'components' 字段
            stats = assemble_stats_vector(source_conf, self.state_format, self.norm_style)
            if stats:
                m, s = stats
                # 处理 std 中的 0，防止除零错误
                s = torch.from_numpy(s).float()
                s[s < 1e-6] = 1.0 
                self.stats_map[source_id] = (torch.from_numpy(m).float(), s)
            
        print(f"[{split}] Loaded stats for {len(self.stats_map)} sources: {list(self.stats_map.keys())}")
        
        # 获取所有分片文件列表
        pattern = os.path.join(data_root, split, "*.hdf5")
        self.all_shards = sorted(glob.glob(pattern))
        
        if len(self.all_shards) == 0:
            raise ValueError(f"No HDF5 shards found in {pattern}")
            
        print(f"[{split}] Found {len(self.all_shards)} shards.")
        print(f"[{split}] Active Config - Cameras: {self.camera_keys}, States: {self.state_keys}")
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _get_shards_for_worker(self):
        """决定当前 Worker 读取哪些文件 (含 DDP 和 Worker 切分)"""
        shards = self.all_shards.copy()
        
        # 1. Epoch-level Shuffle
        g = torch.Generator()
        g.manual_seed(self.epoch)
        indices = torch.randperm(len(shards), generator=g).tolist()
        shards = [shards[i] for i in indices]
        
        # 2. DDP Split
        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
            num_shards_per_rank = int(math.ceil(len(shards) * 1.0 / world_size))
            start = rank * num_shards_per_rank
            end = (rank + 1) * num_shards_per_rank
            shards = shards[start:end]
        
        # 3. Worker Split 
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            num_workers = worker_info.num_workers
            wid = worker_info.id
            shards = np.array_split(shards, num_workers)[wid].tolist()
            
        return shards

    def _decode_jpg(self, byte_data):
        """解码单张图片"""
        if isinstance(byte_data, bytes):
            nparr = np.frombuffer(byte_data, np.uint8)
        else:
            nparr = byte_data
        
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None: 
            # 容错：返回全黑图
            return np.zeros((3, self.img_size[0], self.img_size[1]), dtype=np.float32)
            
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.img_size:
            img = cv2.resize(img, (self.img_size[1], self.img_size[0]))
            
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1)) # (C, H, W)
        return img

    def _parse_trajectory(self, demo_group, split_idx):
        """
        解析单个 Trajectory，支持多视角和多状态字段的动态拼接。
        """
        # === 1. 动态读取图像 (Multi-Camera Support) ===
        # 输出形状: (T, N_cameras, 3, H, W)
        all_cam_imgs = []
        
        for cam_key in self.camera_keys:
            if cam_key in demo_group['obs']:
                # 仅读取 split_idx 之前的数据
                cam_bytes = demo_group['obs'][cam_key][:split_idx+1]
                # 解码该视角的所有帧
                decoded_frames = [self._decode_jpg(b) for b in cam_bytes]
                # Stack Time: (T, 3, H, W)
                all_cam_imgs.append(np.stack(decoded_frames))
            else:
                # 容错：如果某个key不存在，生成全黑数据，保持 batch 形状一致
                # 警告：这里假设 num_samples 属性存在
                T_curr = split_idx + 1
                empty_cam = np.zeros((T_curr, 3, self.img_size[0], self.img_size[1]), dtype=np.float32)
                all_cam_imgs.append(empty_cam)
                # print(f"Warning: Camera key {cam_key} not found in trajectory.")

        # Stack Cameras: (T, N_cam, 3, H, W)
        if len(all_cam_imgs) > 0:
            visual_tensor = np.stack(all_cam_imgs, axis=1) 
        else:
            # 极端情况：无图像输入
            visual_tensor = np.zeros((split_idx+1, 0, 3, self.img_size[0], self.img_size[1]), dtype=np.float32)

        # === 2. 动态读取状态 (Multi-State Concatenation) ===
        # 将 qpos, qvel, eef_pos 等拼接成一个大的 Proprioception 向量
        state_data = concat_state(demo_group, self.state_format)
        
        # Concatenate features: (T, D_total)
        if state_data is not None and len(state_data) > 0:
            state_data = state_data.astype(np.float32)
        else:
            state_data = np.zeros((0, 0), dtype=np.float32)
            
        # === [NEW] 按 Source 归一化 ===
        if self.normalize_state and len(state_data) > 0:
            # 尝试获取 source_origin
            source_id = 'default'
            if 'source_origin' in demo_group.attrs:
                source_id = demo_group.attrs['source_origin']
                # h5py 读取 string 有时是 bytes
                if isinstance(source_id, bytes):
                    source_id = source_id.decode('utf-8')

            # 查找对应的 stats
            if source_id in self.stats_map:
                mean, std = self.stats_map[source_id]
            else:
                # 如果没有找到对应 source 的 stats，也不要盲目 fallback 到 default，
                # 除非我们显式在 meta.json 里定义了一个叫 "default" 的 source。
                # 否则，数据分布不一致比不归一化更危险。
                mean, std = None, None
            
            # 执行归一化
            if mean is not None and std is not None:
                # 检查维度匹配
                if mean.shape[0] == state_data.shape[1]:
                    state_tensor = torch.from_numpy(state_data)
                    state_tensor = (state_tensor - mean) / std
                    state_data = state_tensor.numpy()
                else:
                    # 维度不匹配通常发生在使用错误 state_format 时
                    pass
            
        all_state = state_data[:split_idx+1]
        all_actions = state_data[split_idx+1:]

        # === 3. 读取语言 ===
        # 语言
        lang_data = ""
        if self.language_key in demo_group:
            val = demo_group[self.language_key][0]
            if isinstance(val, bytes):
                lang_data = val.decode('utf-8')
            else:
                lang_data = str(val)
        
        
        return {
            "pixel_values": torch.from_numpy(visual_tensor),        # (T, N_cam, 3, H, W)
            "proprio": torch.from_numpy(all_state).float(), # (T, D_total_state)
            "target_actions": torch.from_numpy(all_actions).float(),
            "instruction": lang_data,
            "current_idx": split_idx
        }

    def __iter__(self):
        my_shards = self._get_shards_for_worker()
        worker_seed = self.epoch + (torch.utils.data.get_worker_info().id if torch.utils.data.get_worker_info() else 0)
        rng = random.Random(worker_seed)
        
        for shard_path in my_shards:
            try:
                with h5py.File(shard_path, 'r', swmr=True, libver='latest', rdcc_nbytes=self.cache_size) as f:
                    demo_keys = list(f['data'].keys())
                    rng.shuffle(demo_keys)
                    
                    for key in demo_keys:
                        demo_grp = f['data'][key]
                        total_len = demo_grp.attrs['frame_count']
                        
                        max_idx = total_len - 1
                        min_idx = min(self.min_seq_len, max_idx)
                        
                        if max_idx <= min_idx:
                            split_idx = max_idx
                        else:
                            split_idx = rng.randint(min_idx, max_idx)
                        
                        yield self._parse_trajectory(demo_grp, split_idx)
                        
            except Exception as e:
                print(f"[Error] Reading {shard_path}: {e}")
                continue

def custom_collate_fn(batch):
    """
    Collate Function 
    自动适配 4D (单相机) 或 5D (多相机) 的图像 Tensor Padding。
    """
    max_hist_len = max([item['pixel_values'].shape[0] for item in batch])
    max_fut_len = max([item['target_actions'].shape[0] for item in batch])
    
    batch_pixel = []
    batch_state = []
    batch_fut_act = []
    batch_mask = [] 
    batch_instr = [] 
    
    for item in batch:
        # --- Handle History ---
        T_hist = item['pixel_values'].shape[0]
        pad_hist = max_hist_len - T_hist
        
        # 1. Pixel Padding
        pixel = item['pixel_values'] # (T, N_cam, 3, H, W)
        if pad_hist > 0:
            extra_dims = pixel.shape[1:] 
            pad_tensor = torch.zeros((pad_hist, *extra_dims), dtype=pixel.dtype)
            pixel = torch.cat([pixel, pad_tensor], dim=0)
        batch_pixel.append(pixel)
        
        # 2. State Padding
        state = item['proprio']
        if pad_hist > 0:
            pad_tensor = torch.zeros((pad_hist, *state.shape[1:]), dtype=state.dtype)
            state = torch.cat([state, pad_tensor], dim=0)
        batch_state.append(state)
        
        # 4. Mask
        mask = torch.cat([torch.ones(T_hist), torch.zeros(pad_hist)])
        batch_mask.append(mask)

        # 5. Instructions
        batch_instr.append(item['instruction'])

        # --- Handle Future ---
        f_act = item['target_actions']
        T_fut = f_act.shape[0]
        pad_fut = max_fut_len - T_fut
        
        if max_fut_len > 0:
            if T_fut == 0:
                # 若未来无动作，使用 proprios 维度填充零
                f_act = torch.zeros((max_fut_len, item['proprio'].shape[1]))
            elif pad_fut > 0:
                pad_tensor = torch.zeros((pad_fut, *f_act.shape[1:]), dtype=f_act.dtype)
                f_act = torch.cat([f_act, pad_tensor], dim=0)
            batch_fut_act.append(f_act)

    if len(batch_fut_act) == 0:
        stacked_fut_act = torch.empty(0) 
    else:
        stacked_fut_act = torch.stack(batch_fut_act)

    return {
        "pixel_values": torch.stack(batch_pixel),       # (B, T, N_cam, 3, H, W)
        "proprio": torch.stack(batch_state),    # (B, T, D_state_total)
        "future_actions": stacked_fut_act,              # (B, T_fut, D_act)
        "attention_mask": torch.stack(batch_mask).bool(), 
        "instructions": batch_instr
    }
    
if __name__ == "__main__":
    dataset = RobotTrajectoryDataset(data_root="/data_16T/rtd_dataset/simpler/",
                                     cache_size_mb=1024,
                                     state_format="debug")
    
    data_iter = iter(dataset)
    
    print(f"Dataset initialized. Found {len(dataset.all_shards)} shards.")
    quat_diff_max = 0
    euler_diff_max = 0
    time_start = time.perf_counter()
    for i in tqdm(range(10)):
        try:
            sample = next(data_iter)
        except StopIteration:
            print("Dataset is empty or all shards finished.")
        except Exception as e:
            print(f"Error reading sample: {e}")

        all_state = np.concatenate((sample["proprio"].numpy(), sample["target_actions"].numpy()), axis=0)
        orth6D = all_state[:, 3:9]
        euler = all_state[:, 9:12]
        quat = all_state[:, 12:16]
        rot_mat = ortho6d_to_matrix(orth6D)
        rot_mat = rot_mat
        rotation = R.from_matrix(rot_mat)
        euler_from_6d = rotation.as_euler('xyz', degrees=False)
        quat_from_6d = rotation.as_quat()
        # print(f"euler_from_6d: {euler_from_6d}, euler in dataset: {euler}")
        # print(f"quat_from_6d: {quat_from_6d}, quat in dataset: {quat}")
        euler_from_6d = (euler_from_6d + np.pi) % (2 * np.pi) - np.pi
        euler = (euler + np.pi) % (2 * np.pi) - np.pi
        
        euler_diff = euler_from_6d - euler
        euler_diff = (euler_diff + np.pi) % (2 * np.pi) - np.pi
        traj_len = len(orth6D)
        for i in range(traj_len):
            if quat[i][0] < 0 :
                quat[i] = -quat[i]
            if quat_from_6d[i][0] < 0:
                quat_from_6d[i] = -quat_from_6d[i]
                
        quat_diff = np.abs(quat - quat_from_6d).max()
        euler_diff = np.abs(euler_diff).max()
        if quat_diff > quat_diff_max:
            quat_diff_max = quat_diff
        if euler_diff > euler_diff_max:
            if euler_diff % np.pi < 1e-5 or np.abs(euler_diff % np.pi - np.pi) < 1e-5:
                euler_diff = 0
            else:
                euler_diff_max = euler_diff
    time_end = time.perf_counter()
    
    print(f"Max Quat Diff: {quat_diff_max}")
    print(f"Max Euler Diff: {euler_diff_max}")
    
    print(f"Average Time: {((time_end - time_start) / 10) * 1000} ms")
    print(f"sample video shape: {sample['pixel_values'].shape}")