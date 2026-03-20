import pickle
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset

from data.data_utils import *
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
    def __init__(self, episodes, normalizer, data_path, seq_len=20, max_ep_len=145, device="cpu"):
        super().__init__()
        self._data_path = data_path
        
        self._max_ep_len = max_ep_len        
        if seq_len == -1:
            self._seq_len = self._max_ep_len
        else:
            self._seq_len = seq_len
        
        self._normalizer = normalizer
        
        self.feature_dims = {}
        for k, v in episodes[0].items():
            self.feature_dims[k + '_dim'] = v.shape[-1]
        
        self.episodes = episodes
        print(f'keys: {self.episodes[0].keys()}')

        # create a list of episode indices
        indices = []
        for ep_idx, episode in enumerate(self.episodes):
            ep_len = len(episode['action'])
            for i in range(ep_len - self._seq_len + 1):
                indices.append((ep_idx, i, i + self._seq_len))
        self.indices = indices

        self._num_episodes = len(self.episodes)
        self._num_steps = sum([len(e['action'])-1 for e in self.episodes])

        print(f'num_episodes: {self._num_episodes}, num_steps: {self._num_steps}')

        self.device = torch.device(device)
        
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
    
    def __getitem__(self, idx):
        ep_idx, start, end = self.indices[idx]
        episode = self.episodes[ep_idx]
        sequence = {k: v[start: end] for k, v in episode.items()}
        sequence['observation'] = self._normalizer.normalize(sequence['observation'], 'observation')
        sequence['action'] = self._normalizer.normalize(sequence['action'], 'action').clip(-1, 1)
        sequence['population'] = self._normalizer.normalize(sequence['population'], 'population').clip(-1, 1)
        sequence['compound'] = self._normalizer.normalize(sequence['compound'], 'compound').clip(-1, 1)
        sequence['organ'] = self._normalizer.normalize(sequence['organ'], 'organ')
        # sequence['timestep'] = np.arange(start, end)
        sequence['timestep'] = np.arange(end-start)
        for k, v in sequence.items():
            sequence[k] = torch.as_tensor(v, device=self.device)
        return (sequence['observation'].float(), sequence['action'].float(), sequence['population'].float(), sequence['compound'].float(), sequence['organ'].float(), sequence['timestep'].long())


def load_data(data_path, seq_len, mode='ven', device='cpu'):
    data = pd.read_csv(data_path)
    
    max_time = max(data['time'].values)
    max_ep_len = int(max_time // 30 + 1)
    n_episodes = int((data['time'] == max_time).sum())
    assert max_ep_len * n_episodes == len(data)

    episodes = []
    populations = data[population_columns]
    compounds = data[compound_columns]
    actions = data[action_columns]
    if mode == "ven":
        observations = data[observation_columns]
    else:
        observations = data[observation_all_columns]
    try:
        organs = data[organ_columns]
    except:
        organs = pd.DataFrame(np.zeros((observations.shape[0], len(organ_columns))))
    for i in range(n_episodes):
        episode = {}
        episode["population"] = populations[i * max_ep_len: (i + 1) * max_ep_len].values
        episode["compound"] = compounds[i * max_ep_len: (i + 1) * max_ep_len].values
        episode["action"] = actions[i * max_ep_len: (i + 1) * max_ep_len].values
        episode["observation"] = observations[i * max_ep_len: (i + 1) * max_ep_len].values
        episode["organ"] = organs[i * max_ep_len: (i + 1) * max_ep_len].values
        episodes.append(episode)
    
    population_norm = MinMaxNormalizer(populations)
    compound_norm = MinMaxNormalizer(compounds)
    action_norm = MinMaxNormalizer(actions)
    observation_norm = SimLogNormalizer(observations)
    organ_norm = SimLogNormalizer(organs)
    
    normalizer_dict = {
        "observation": observation_norm,
        "action": action_norm,
        "compound": compound_norm,
        "population": population_norm,
        'organ': organ_norm
    }
    normalizer = DatasetNormalizer(normalizer_dict)
    dataset = OfflineDataset(episodes, normalizer, data_path, seq_len, max_ep_len, device)
    
    return dataset
    
    