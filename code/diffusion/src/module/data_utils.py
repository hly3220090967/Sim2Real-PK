import torch
from torch.utils.data import Dataset
import numpy as np


class PopulationDataset(Dataset):
    def __init__(self, x, mask=None, batch_size=256, device=torch.device('cuda'), description=None) -> None:
        super().__init__()
        
        if isinstance(x, np.ndarray):
            self.x = torch.from_numpy(x).to(device)
            self.mask = torch.from_numpy(np.ones_like(x) if mask is None else mask).to(device)
        else:
            self.x = x.to(device)
            self.mask = (torch.ones_like(x) if mask is None else mask).to(device)

        self.batch_size = batch_size
        self.descrption = description

        self.device = device

    def __getitem__(self, index):
        return self.x[index], self.mask[index]

    def __len__(self):
        return len(self.x)

