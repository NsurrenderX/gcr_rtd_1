import os
from typing import Dict, Any, Optional, Tuple, List
from transformers import PretrainedConfig

class PI0Config(PretrainedConfig):
    model_type = "pi0"

    def __init__(
        self,
        # === 模型架构参数 ===
        n_obs_steps: int = 1,
        chunk_size: int = 30,
        n_action_steps: int = 12,
        max_state_dim: int = 32,
        max_action_dim: int = 32,
        resize_imgs_with_padding: Tuple[int, int] = (224, 224),
        proj_width: int = 1024,
        tokenizer_max_length: int = 48,
        
        # === 归一化与数据处理 ===
        normalization_mapping: Optional[Dict[str, str]] = None,
        
        # === Pi0 特有逻辑 ===
        empty_cameras: int = 0,
        adapt_to_pi_aloha: bool = False,
        use_delta_joint_actions_aloha: bool = False,
        
        # === 推理/Attention 设置 ===
        num_steps: int = 10,
        use_cache: bool = True,
        attention_implementation: str = "eager", # 或 "fa2", "flex"
        
        # === 训练/微调参数 (保留以兼容原有逻辑) ===
        freeze_vision_encoder: bool = False,
        train_expert_only: bool = True,
        train_state_proj: bool = True,
        
        # === 优化器预设 (可选保留，方便传递给 Trainer) ===
        optimizer_lr: float = 2e-5,
        optimizer_betas: Tuple[float, float] = (0.9, 0.95),
        optimizer_eps: float = 1e-8,
        optimizer_weight_decay: float = 1e-10,
        scheduler_warmup_steps: int = 3_000,
        scheduler_decay_steps: int = -1,
        scheduler_decay_lr: float = 2.5e-6,

        # === 接收其他额外参数 ===
        input_features: Optional[Dict[str, Any]] = None,
        **kwargs
    ):
        # 1. 设置默认归一化映射 (使用字符串替代 NormalizationMode 枚举)
        if normalization_mapping is None:
            normalization_mapping = {
                "VISUAL": "IDENTITY",
                "STATE": "MEAN_STD",
                "ACTION": "MEAN_STD",
            }
        
        self.n_obs_steps = n_obs_steps
        self.chunk_size = chunk_size
        self.n_action_steps = n_action_steps
        self.max_state_dim = max_state_dim
        self.max_action_dim = max_action_dim
        self.resize_imgs_with_padding = resize_imgs_with_padding
        self.proj_width = proj_width
        self.tokenizer_max_length = tokenizer_max_length
        self.normalization_mapping = normalization_mapping
        
        self.empty_cameras = empty_cameras
        self.adapt_to_pi_aloha = adapt_to_pi_aloha
        self.use_delta_joint_actions_aloha = use_delta_joint_actions_aloha
        
        self.num_steps = num_steps
        self.use_cache = use_cache
        self.attention_implementation = attention_implementation
        
        self.freeze_vision_encoder = freeze_vision_encoder
        self.train_expert_only = train_expert_only
        self.train_state_proj = train_state_proj
        
        # 优化器参数作为普通属性存储
        self.optimizer_lr = optimizer_lr
        self.optimizer_betas = optimizer_betas
        self.optimizer_eps = optimizer_eps
        self.optimizer_weight_decay = optimizer_weight_decay
        self.scheduler_warmup_steps = scheduler_warmup_steps
        self.scheduler_decay_steps = scheduler_decay_steps
        self.scheduler_decay_lr = scheduler_decay_lr
        
        self.input_features = input_features or {}

        # 2. 执行原有的 __post_init__ 验证逻辑
        self._validate_config()
        
        # 3. 处理 empty_cameras 逻辑 (替代原有的 validate_features)
        self._register_empty_cameras()

        super().__init__(**kwargs)

    def _validate_config(self):
        """移植原有的验证逻辑"""
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"The chunk size is the upper bound for the number of action steps. "
                f"Got {self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
            )
        if self.n_obs_steps != 1:
            raise ValueError(
                f"Multiple observation steps not handled yet. Got `n_obs_steps={self.n_obs_steps}`"
            )
        if self.use_delta_joint_actions_aloha:
            # 你可以选择在独立框架中移除这个限制，或者保留 Warning
            print("Warning: `use_delta_joint_actions_aloha` logic is specific to original PI0 codebase.")

    def _register_empty_cameras(self):
        """
        替代原有的 validate_features 中的逻辑。
        如果你需要保留 input_features 字典来构建模型，可以在这里注入。
        """
        if self.empty_cameras > 0:
            for i in range(self.empty_cameras):
                key = f"observation.images.empty_camera_{i}"
                # 使用简单的 dict 替代 PolicyFeature 对象，或者根据你的新框架定义结构
                self.input_features[key] = {
                    "type": "VISUAL",
                    "shape": (3, 480, 640)
                }

    # === 辅助属性 (如果模型代码中调用了 config.action_delta_indices) ===
    
    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))