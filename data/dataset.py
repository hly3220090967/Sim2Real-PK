import pickle
import pandas as pd
import numpy as np
import torch
import os
from torch.utils.data import Dataset

import importlib

def import_data_utils(drug_name="default"):
    """
    根据任务名称导入对应的data_utils.py
    支持：'dara', 'ibru', 'default'
    """
    # 可自定义不同任务与data_utils路径的映射
    drug_name2module = {
        "dara": "data.dara.data_utils",
        "ibru": "data.ibru.data_utils",
        "default": "data.data_utils",
        "dara_rollout": "data.dara.data_utils_rollout",
        "ibru_rollout": "data.ibru.data_utils_rollout",
    }
    module_name = drug_name2module.get(drug_name, 0)
    data_utils = importlib.import_module(module_name)
    return data_utils

# 默认行为：加载'default'的data_utils（兼容历史代码）
# 支持通过环境变量传参 (如 main.py 运行时 export DRUG_NAME=dara/ibru/default)
import os
drug_name = os.environ.get("DRUG_NAME", "default")  # 默认用"dara"，也可以设置为"ibru"或"default"
task_name = os.environ.get("TASK", "finetune")
if task_name == "rollout":
    drug_name = f"{drug_name}_rollout"
else:
    drug_name = drug_name
data_utils = import_data_utils(drug_name=drug_name)

# 支持全局暴露指定的变量
population_columns    = getattr(data_utils, "population_columns", None)
other_pop             = getattr(data_utils, "other_pop", None)
action_columns        = getattr(data_utils, "action_columns", None)
observation_columns   = getattr(data_utils, "observation_columns", None)

from data.normalizer import *


def convert(value):
    value = np.array(value)
    if np.issubdtype(value.dtype, np.floating):
        return value.astype(np.float32)
    elif np.issubdtype(value.dtype, np.signedinteger):
        return value.astype(np.int32)
    elif np.issubdtype(value.dtype, np.uint8):
        return value.astype(np.uint8)
    return value


class OfflineDataset(Dataset):
    def __init__(
        self,
        episodes,
        normalizer,
        data_path,
        seq_len=64,          # ← 改：窗口长度，-1表示使用完整episode
        stride=32,           # ← 新：滑动步幅，如果seq_len=-1则忽略
        min_obs=5,           # ← 新：窗口内最少观测点
        max_ep_len=145, 
        device="cpu",
        use_full_episodes=False  # ← 新：是否使用完整episode（不进行窗口采样）
    ):
        super().__init__()
        self._data_path = data_path
        self._max_ep_len = max_ep_len
        self._use_full_episodes = use_full_episodes
        
        # 如果seq_len=-1或use_full_episodes=True，使用完整episode
        if seq_len == -1 or use_full_episodes:
            self._seq_len = None  # 表示使用完整episode
            self._stride = None
            self._min_obs = None
        else:
            self._seq_len = seq_len
            self._stride = stride
            self._min_obs = min_obs

        self._normalizer = normalizer

        self.feature_dims = {}
        if len(episodes) > 0:
            for k, v in episodes[0].items():
                self.feature_dims[k + '_dim'] = v.shape[-1] if hasattr(v, 'shape') else 1

        self.episodes = episodes
        if len(episodes) > 0:
            print(f'keys: {self.episodes[0].keys()}')

        # ---------- 采样策略 ----------
        if self._use_full_episodes or self._seq_len is None:
            # 使用完整episode，保持从头到尾的连续性
            indices = []
            for ep_idx, episode in enumerate(self.episodes):
                T = len(episode['action'])
                if T > 0:
                    indices.append((ep_idx, 0, T))  # 完整episode
            
            self.indices = indices
            self._num_episodes = len(self.episodes)
            self._num_steps = sum([len(e['action']) for e in self.episodes])
            
            print(f'[sampler] Using FULL EPISODES (no windowing) | '
                  f'{len(indices)} episodes, total {self._num_steps} steps')
        else:
            # 窗口采样模式
            indices = []
            total_windows, kept_windows = 0, 0
            for ep_idx, episode in enumerate(self.episodes):
                obs = episode['observation']                 # (T, 1) 或 (T,)
                obs_1d = obs[:, 0] if (obs.ndim == 2 and obs.shape[-1] == 1) else obs
                mask = np.isfinite(obs_1d)                   # True=有观测
                T = len(obs_1d)

                ep_kept = 0
                for s in range(0, max(0, T - self._seq_len + 1), self._stride):
                    e = s + self._seq_len
                    total_windows += 1
                    if mask[s:e].sum() >= self._min_obs:
                        indices.append((ep_idx, s, e))
                        kept_windows += 1
                        ep_kept += 1

                # 可选保底：确保前端 / 末端各至少有一个窗口（即使不满足 min_obs）
                if T > 0:
                    # 前端
                    s0, e0 = 0, min(self._seq_len, T)
                    if not any((ep_idx == a and s0 == b and e0 == c) for (a, b, c) in indices[-10:]):
                        indices.append((ep_idx, s0, e0))
                        kept_windows += 1
                        ep_kept += 1
                    # 末端
                    s1, e1 = max(0, T - self._seq_len), T
                    if s1 < e1 and not any((ep_idx == a and s1 == b and e1 == c) for (a, b, c) in indices[-10:]):
                        indices.append((ep_idx, s1, e1))
                        kept_windows += 1
                        ep_kept += 1

            self.indices = indices
            self._num_episodes = len(self.episodes)
            self._num_steps = len(self.indices) * self._seq_len

            kept_ratio = kept_windows / max(1, total_windows)
            print(f'[sampler] seq_len={self._seq_len}, stride={self._stride}, min_obs={self._min_obs} | '
                  f'kept {kept_windows}/{total_windows} windows ({kept_ratio:.1%})')

        self.device = torch.device(device)

    # def __init__(self, episodes, normalizer, data_path, seq_len=20, max_ep_len=145, device="cpu"):
    #     super().__init__()
    #     self._data_path = data_path
        
    #     self._max_ep_len = max_ep_len        
    #     if seq_len == -1:
    #         self._seq_len = self._max_ep_len
    #     else:
    #         self._seq_len = seq_len
        
    #     self._normalizer = normalizer
        
    #     self.feature_dims = {}
    #     for k, v in episodes[0].items():
    #         self.feature_dims[k + '_dim'] = v.shape[-1]
        
    #     self.episodes = episodes
    #     print(f'keys: {self.episodes[0].keys()}')

    #     # create a list of episode indices
    #     indices = []
    #     for ep_idx, episode in enumerate(self.episodes):
    #         ep_len = len(episode['action'])
    #         for i in range(ep_len - self._seq_len + 1):
    #             indices.append((ep_idx, i, i + self._seq_len))
    #     self.indices = indices

    #     self._num_episodes = len(self.episodes)
    #     self._num_steps = sum([len(e['action'])-1 for e in self.episodes])

    #     print(f'num_episodes: {self._num_episodes}, num_steps: {self._num_steps}')

    #     self.device = torch.device(device)
        
    def get_normalizer(self):
        return self._normalizer
    
    def set_normalizer(self, normalizer):
        self._normalizer = normalizer
    
    def save_normalizer(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self._normalizer, f)

    def load_normalizer(self, path):
        with open(path, "rb") as f:
            self._normalizer = pickle.load(f)

    def __len__(self):
        return len(self.indices)
    
    def _generate_train_mask(self):
        """
        生成train_mask，表示数据是否有效（非NaN）
        支持不等长序列：返回list而不是stacked tensor
        """
        mask = []
        for episode in self.episodes:
            obs = episode["observation"]
            # 处理不同形状的observation
            if obs.ndim == 2 and obs.shape[-1] == 1:
                obs_1d = obs[:, 0]
            else:
                obs_1d = obs
            # 检查是否为NaN
            mask_tensor = (~torch.isnan(torch.tensor(obs_1d))).float()
            mask.append(mask_tensor)
        return mask  # 返回list，因为episodes长度不同
    
    def __getitem__(self, idx):
        ep_idx, start, end = self.indices[idx]
        episode = self.episodes[ep_idx]
        sequence = {k: v[start: end] for k, v in episode.items()}
        
        # 归一化
        sequence['observation'] = self._normalizer.normalize(sequence['observation'], 'observation')
        sequence['action'] = self._normalizer.normalize(sequence['action'], 'action').clip(-1, 1)
        sequence['population'] = self._normalizer.normalize(sequence['population'], 'population').clip(-1, 1)
        
        # timestep: 窗口内的相对索引（从0开始）
        sequence['timestep'] = np.arange(end - start)
        
        # mask: 从预生成的mask中提取对应窗口
        mask_list = self._generate_train_mask()
        sequence['mask'] = mask_list[ep_idx][start:end]
        
        # 确保time字段存在（用于时间感知模型）
        # time应该是实际时间点，而不是相对索引
        if 'time' not in sequence:
            # 如果没有time字段，使用timestep作为fallback
            sequence['time'] = sequence['timestep'].astype(np.float32)
        else:
            # 确保time是numpy数组
            if isinstance(sequence['time'], torch.Tensor):
                sequence['time'] = sequence['time'].numpy()
        
        # 转换为tensor
        for k, v in sequence.items():
            if not isinstance(v, torch.Tensor):
                sequence[k] = torch.as_tensor(v, device=self.device)
            else:
                sequence[k] = v.to(self.device)
        
        return (sequence['observation'].float(), 
                sequence['action'].float(), 
                sequence['population'].float(), 
                sequence['timestep'].long(), 
                sequence['time'].float(), 
                sequence['mask'].float())


def load_data(data_path, 
              seq_len=64, 
              mode='ven', 
              device='cpu',
              normalizer_path=None, 
              stride=32, 
              min_obs=5, 
              use_full_episodes=False
              ):
    """
    加载数据并按ID分组，支持不等长序列
    
    参数:
        data_path: 数据文件路径
        seq_len: 窗口长度，-1表示使用完整episode（当use_full_episodes=True时忽略）
        mode: 模式，'ven'或其他
        device: 设备
        stride: 滑动步幅（当use_full_episodes=True时忽略）
        min_obs: 窗口内最少观测点（当use_full_episodes=True时忽略）
        use_full_episodes: 是否使用完整episode（不进行窗口采样），保持从头到尾的连续性
                          这对于学习完整序列的动态转移很重要
    """
    data = pd.read_csv(data_path)
    data = data.sort_values(by=["ID", "time"]).reset_index(drop=True)
    print(population_columns)
    print(action_columns)
    # —— 取列（确保存在并做基础清洗）——
    populations_df  = data[population_columns].copy()
    actions_df      = data.reindex(columns=action_columns).fillna(0.0)   # 剂量/剂量时间缺失→0
    if mode == "ven":
        observations_df = data[observation_columns].copy()
    else:
        observations_df = data[observation_columns].copy()  # 如果将来有多观测列可在此切换

    time_h = data["time"].values
    ids    = data["ID"].values

    # —— 按 ID 聚合到 episodes —— 
    episodes = []
    for id_val, df_id in data.groupby("ID", sort=False):
        ep = {}
        ep["population"]  = df_id[population_columns].values.astype(np.float32)   # (T, P)
        ep["action"]      = df_id[action_columns].fillna(0.0).values.astype(np.float32)  # (T, A)
        ep["observation"] = df_id[observation_columns].values.astype(np.float32) # (T, 1)
        ep["timestep"]    = np.arange(len(df_id), dtype=np.int64)                 # (T,)
        ep["time"]        = df_id["time"].values.astype(np.float32)               # (T,) 实际时间点
        episodes.append(ep)

    # —— Normalizer（基于全量表统计；若要避免信息泄漏，可在 train/val split 后用 train 统计量）——
    normalizer = None
    
    # 情况 A: Finetune 模式 - 加载并扩展
    if normalizer_path is not None and os.path.exists(normalizer_path):
        print(f"Loading normalizer from {normalizer_path}...")
        with open(normalizer_path, "rb") as f:
            normalizer = pickle.load(f)
            
        # 检查 Population 是否需要扩展
        # 获取旧 Normalizer 记录的维度
        old_pop_dim = len(normalizer.normalizers['population'].mins)
        current_pop_dim = populations_df.shape[1]
        
        if current_pop_dim > old_pop_dim:
            print(f"Detected new features! Old dim: {old_pop_dim}, New dim: {current_pop_dim}")
            # 截取新增的列 (假设新特征都在后面)
            # 注意：populations_df 是 DataFrame
            new_features_df = populations_df.iloc[:, old_pop_dim:]
            
            # 扩展 Normalizer
            normalizer.extend_normalizer('population', new_features_df)
        elif current_pop_dim < old_pop_dim:
            raise ValueError("Current data has fewer features than the loaded normalizer!")
        else:
            print("Feature dimensions match. No extension needed.")

    # 情况 B: Pretrain 模式 - 全新创建
    else:
        print("Initializing new normalizers from current data...")
        population_norm  = MinMaxNormalizer(populations_df)
        action_norm      = MinMaxNormalizer(actions_df)
        observation_norm = SimLogNormalizer(observations_df) # 或者 MinMaxSimLogNormalizer

        normalizer = DatasetNormalizer({
            "observation": observation_norm,
            "action": action_norm,
            "population": population_norm
        })
    # population_norm  = MinMaxNormalizer(populations_df)
    # action_norm      = MinMaxNormalizer(actions_df)
    # observation_norm = SimLogNormalizer(observations_df)

    # normalizer = DatasetNormalizer({
    #     "observation": observation_norm,
    #     "action": action_norm,
    #     "population": population_norm
    # })

    # —— 交给 OfflineDataset ——
    # max_ep_len 仅用于元信息；这里取每个 episode 的最大长度
    max_ep_len = max(len(ep["action"]) for ep in episodes) if len(episodes) > 0 else seq_len
    
    dataset = OfflineDataset(
        episodes=episodes,
        normalizer=normalizer,
        data_path=data_path,
        seq_len=seq_len,
        stride=stride,
        min_obs=min_obs,
        max_ep_len=max_ep_len,
        device=device,
        use_full_episodes=use_full_episodes  # 传递完整episode选项
    )
    
    if use_full_episodes:
        print(f"Using FULL EPISODES mode: each episode maintains complete sequence continuity")
        print(f"This preserves end-to-end dynamics transfer for time-aware models")
    
    return dataset


# def load_data(data_path, seq_len, mode='ven', device='cpu'):
#     data = pd.read_csv(data_path)
#     """
#     max_time = max(data['time'].values)
#     max_ep_len = int(max_time // 30 + 1)
#     n_episodes = int((data['time'] == max_time).sum())
#     assert max_ep_len * n_episodes == len(data)
#     """

#     # data = data[(data["R2"] == 1) | (data["T3"] == 1)].reset_index(drop=True)
#     data.sort_values(by=["ID","time"], inplace=True)
#     max_ep_len = seq_len
#     n_episodes = len(data) // max_ep_len

#     episodes = []

#     populations = data[population_columns]
#     # compounds = data[compound_columns]
#     #actions = data[action_columns]
#     actions = data.reindex(columns=action_columns, fill_value=1)
#     if mode == "ven":
#         observations = data[observation_columns]
#     # else:
#     #     observations = data[observation_all_columns]
#     # try:
#     #     organs = data[organ_columns]
#     # except:
#     #     organs = pd.DataFrame(np.zeros((observations.shape[0], len(organ_columns))))
    
#     time_h = data['time']
    
#     for i in range(n_episodes):
#         episode = {}
#         episode["population"] = populations[i * max_ep_len: (i + 1) * max_ep_len].values
#         # episode["compound"] = compounds[i * max_ep_len: (i + 1) * max_ep_len].values
#         episode["action"] = actions[i * max_ep_len: (i + 1) * max_ep_len].values
#         episode["observation"] = observations[i * max_ep_len: (i + 1) * max_ep_len].values
#         # episode["organ"] = organs[i * max_ep_len: (i + 1) * max_ep_len].values
#         episode['timestep'] = np.arange(max_ep_len)
#         episode['time'] = time_h[i * max_ep_len: (i + 1) * max_ep_len].values
#         # Create mask: 1 for valid observations, 0 for NaN (or missing) values
#         mask = (~observations[i * max_ep_len: (i + 1) * max_ep_len].isna()).astype(float)
#         episode['mask'] = mask.values  # Add the mask to each episode
#         episodes.append(episode)
    
#     population_norm = MinMaxNormalizer(populations)
#     # compound_norm = MinMaxNormalizer(compounds)
#     action_norm = MinMaxNormalizer(actions)
#     observation_norm = SimLogNormalizer(observations)
#     #observation_norm = MinMaxNormalizer(observations)
#     # organ_norm = SimLogNormalizer(organs)
    
#     normalizer_dict = {
#         "observation": observation_norm,
#         "action": action_norm,
#         # "compound": compound_norm,
#         "population": population_norm
#         # 'organ': organ_norm
#     }
#     normalizer = DatasetNormalizer(normalizer_dict)
#     dataset = OfflineDataset(episodes, normalizer, data_path, seq_len, max_ep_len, device)
    
#     return dataset
    

def awpl_load_data(data_path, seq_len = 1004):
    data = np.loadtxt(r'input.txt')