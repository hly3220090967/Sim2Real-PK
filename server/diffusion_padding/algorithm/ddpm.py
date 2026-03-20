import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os

import sys
curPath = os.path.abspath(os.path.dirname(__file__))
sys.path.append(curPath)
from server.diffusion_padding.module import *

from .base import BaseAlgorithm
# from config import GENDER_INDEX


def cosine_beta_schedule(timesteps, s=0.008, dtype=torch.float32):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas_clipped = np.clip(betas, a_min=0, a_max=0.999)
    return torch.tensor(betas_clipped, dtype=dtype)


class DDPM(BaseAlgorithm):
    def __init__(self, 
                 normalizer, 
                 num_layers=5,
                 feature_dim=1,
                 hidden_dim=1024,
                 n_steps=1000,
                 guidance_w=1.,
                 diff_lr=1e-3,
                 save_model_epoch=100,
                 pre_train=1,
                 model_path='model',
                 device=torch.device('cuda:0')) -> None:
        super().__init__(normalizer=normalizer, 
                         device=device)
        self.feature_dim = feature_dim

        self.diffuser = MLPDiffusion(input_dim=self.feature_dim, n_steps=n_steps, num_layers=num_layers, hidden_dim=hidden_dim).to(self.device)
        self.diff_optimizer = torch.optim.Adam(self.diffuser.parameters(), lr=diff_lr)
        # if pre_trnffuser.load_state_dict(torch.load(os.path.join(model_path, 'diffuser.pt')))

        self.n_steps = n_steps
        # self.betas = cosine_beta_schedule(self.n_steps)
        betas = torch.linspace(-6, 6, self.n_steps)
        betas = torch.sigmoid(betas).to(self.device)
        self.betas = betas * (0.5e-2 - 1e-5) + 1e-5  
        
        self.guidance_w = guidance_w
        
        alphas = 1 - self.betas			
        self.alphas_prod = torch.cumprod(alphas, 0).to(self.device)
        self.alphas_prod_p = torch.cat([torch.tensor([1]).float().cuda(), self.alphas_prod[:-1]], 0)  
        self.alphas_bar_sqrt = torch.sqrt(self.alphas_prod)
        self.one_minus_alphas_bar_log = torch.log(1 - self.alphas_prod)
        self.one_minus_alphas_bar_sqrt = torch.sqrt(1 - self.alphas_prod)
        self.save_model_epoch = save_model_epoch
        self.name = 'ddpm'
    
    def update(self, real_data: torch.Tensor, mask: torch.Tensor) -> None:
        batch_size = real_data.size()[0]

        t = torch.randint(0, self.n_steps, size=(batch_size // 2,)).to(self.device)
        t = torch.cat([t, self.n_steps - 1 - t], dim=0)
        if (batch_size % 2) != 0:
            t = torch.randint(0, self.n_steps, size=(batch_size,)).to(self.device)     					 
        t = t.unsqueeze(-1)

        a = self.alphas_bar_sqrt[t]
        aml = self.one_minus_alphas_bar_sqrt[t]
        epsilon = torch.randn_like(real_data).to(self.device)

        x = real_data * a + epsilon * aml
        output = self.diffuser(x, t.squeeze(-1))
        loss = ((epsilon - output) * mask).square().mean()

        self.diff_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.diffuser.parameters(), 1.)		
        self.diff_optimizer.step()
        
        return {'diffusion loss': loss.item()}
    
    def sample_one_step(self, x, t, data, mask):
        coeff = self.betas[t] / self.one_minus_alphas_bar_sqrt[t]
        diffuser_t = torch.LongTensor([t]).to(self.device)
        eps_theta = self.diffuser(x, diffuser_t)
        mean = (1 / (1 - self.betas[t]).sqrt()) * (x - (coeff * eps_theta))
        z = torch.randn_like(x)
        sigma_t = self.betas[t].sqrt()
        sample = mean + sigma_t * z

        condition_epsilon = torch.randn_like(data).to(self.device)
        condition_encoding = self.alphas_bar_sqrt[t] * data + self.one_minus_alphas_bar_sqrt[t] * condition_epsilon
        sample = sample * (1 - mask) + ((1 - self.guidance_w) * sample + self.guidance_w * condition_encoding) * mask
        
        return sample

    def generate(self, data=None, mask=None, batch_num=400, normalize=False, extra_step=100):
        if data is None:
            data = torch.zeros((batch_num, self.feature_dim)).to(self.device)
            mask = 0
        else:
            if normalize:
                data = torch.from_numpy(self.normalizer.normalize(data).values).to(self.device)
            assert mask is not None
            batch_num=len(data)
            
        # x = torch.randn((batch_num, self.feature_dim)).to(self.device)
        x = np.random.randn(batch_num, self.feature_dim)

        for start in range(0, batch_num, batch_num):
            end = min(start+batch_num, batch_num)
            batch_x = torch.tensor(x[start:end], dtype=torch.float32).to(self.device)
            for i in range(self.n_steps-1, -extra_step, -1):
                t = max(i, 0)
                batch_x = self.sample_one_step(batch_x, t, data, mask)
            x[start:end] = batch_x.cpu().detach().numpy()
        
        if normalize:
            x = self.normalizer.unnormalize(x)
        
        return x

