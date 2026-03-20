import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os
import warnings
import time

from tqdm import tqdm
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

import sys
curPath = os.path.abspath(os.path.dirname(__file__))
sys.path.append(curPath)


def linear_beta_schedule(timesteps):
    scale = 1000 / timesteps
    beta_start = scale * 0.00001
    beta_end = scale * 0.005
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)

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

def extract(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


class DDPM(nn.Module):
    def __init__(self, 
                 input_dim=1,
                 hidden_dim=1024,
                 n_steps=1000,
                 extra_steps=0,
                 device=torch.device('cuda:0')) -> None:
        super().__init__()
        self.device=device
        self.input_dim = input_dim
        self.diffuser = MLPDiffusion(d_in=input_dim, dim_t=hidden_dim).to(self.device)
        
        self.n_steps = n_steps
        self.extra_steps = extra_steps
        # betas = torch.linspace(-6, 6, self.n_steps)
        # betas = torch.sigmoid(betas)
        # betas = betas * (0.5e-2 - 1e-5) + 1e-5
        # betas = cosine_beta_schedule(self.n_steps)
        betas = linear_beta_schedule(self.n_steps)

        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])
        self.guidance_w = 0.5

        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        self.register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)

        ## log calculation clipped because the posterior variance
        ## is 0 at the beginning of the diffusion chain
        self.register_buffer('posterior_log_variance_clipped',
            torch.log(torch.clamp(posterior_variance, min=1e-20)))
        self.register_buffer('posterior_mean_coef1',
            betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        self.register_buffer('posterior_mean_coef2',
            (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod))
        
        self.to(device)

    #------------------------------------------ sampling ------------------------------------------#
    
    def predict_start_from_noise(self, x_t, t, noise):
        return (
            extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
            extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
            extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(self, x, t, eps=None):
        if eps is None:
            epsilon = self.diffuser(x, t)
        else:
            epsilon = eps

        t = t.detach().to(torch.int64)
        x_recon = self.predict_start_from_noise(x, t=t, noise=epsilon)

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_start=x_recon, x_t=x, t=t)
        return model_mean, posterior_variance, posterior_log_variance

    @torch.no_grad()
    def p_sample(self, x, t, eps=None):
        b, *_, device = *x.shape, x.device
        model_mean, _, model_log_variance = self.p_mean_variance(x=x, t=t, eps=eps)
        noise = torch.randn_like(x)
        # no noise when t == 0
        nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x.shape) - 1)))
        return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise

    @torch.no_grad()
    def p_sample_loop(self, shape, data=None, mask=None):
        assert data is not None and mask is not None
        
        batch_size = shape[0]
        x = torch.randn(shape, device=self.device)

        for i in reversed(range(-self.extra_steps, self.n_steps)):
            i = max(0, i)
            timesteps = torch.full((batch_size,), i, device=self.device, dtype=torch.long)
            condition_epsilon = torch.randn_like(data).to(self.device)
            alphas_bar_sqrt = extract(self.sqrt_alphas_cumprod, timesteps, x.shape)
            condition_encoding =  alphas_bar_sqrt * data + (1 - alphas_bar_sqrt) * condition_epsilon
            sample = self.p_sample(x, timesteps)
            x = sample * (1 - mask) + ((1 - self.guidance_w) * sample + self.guidance_w * condition_encoding) * mask
            
        return x
    
    #------------------------------------------ interface ------------------------------------------#
    @torch.no_grad()
    def generate(self, batch_size=256, n_samples=0, extra_step=0, mask=None):         
        data = torch.zeros((n_samples, self.input_dim)).to(self.device)
        mask = torch.zeros((n_samples, self.input_dim)).to(self.device)
        x = torch.randn((n_samples, self.input_dim))

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            x[start:end] = self.p_sample_loop(x[start:end].shape, data[start:end], mask=mask[start:end])
        
        return x.detach().cpu().numpy()
    
    def fill(self, data, batch_size=256, extra_step=0, mask=None):       
        assert data is not None
          
        n_samples = data.shape[0]
        if isinstance(data, np.ndarray):
            data = torch.from_numpy(data).to(self.device)
            mask = torch.from_numpy(1 - np.isnan(data) if mask is None else mask).to(self.device)
        else:
            data = data.to(self.device)
            mask = (1 - torch.isnan(data)).to(self.device) if mask is None else mask.to(self.device)
        x = torch.randn((n_samples, self.input_dim)).to(self.device)

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            x[start:end] = self.p_sample_loop(x[start:end].shape, data[start:end], mask=mask[start:end])
        
        x = x * (1 - mask) + data * mask
        
        return x.detach().cpu().numpy() 
 
    #------------------------------------------ training ------------------------------------------#

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        sample = (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
            extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

        return sample

    def p_losses(self, x_start, t, mask):
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        x_recon = self.diffuser(x_noisy, t)
        loss = ((x_recon - noise) * mask).square().sum() / mask.sum() # mean makes loss smaller than real
        return loss

    def forward(self, x, mask):
        batch_size = len(x)
        t = torch.randint(0, self.n_steps, (batch_size,), device=x.device).long()
        return self.p_losses(x, t, mask)
    
    def ddpm_train(self, num_epochs, train_loader, save_path, device, logger, reset_epoch, reset_beta):
        meta = train_loader.dataset
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3, weight_decay=0)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.9, patience=20, verbose=False)

        self.train()

        best_loss = float('inf')
        patience = 0
        start_time = time.time()
        with tqdm(total=num_epochs) as pbar:
            pbar.set_description(f"Training ddpm")

            for epoch in range(num_epochs):

                epoch_loss = 0.0
                len_input = 0
                for data, mask in train_loader:
                    inputs = data.to(device)
                    mask = mask.to(device)
                    loss = self.forward(inputs, mask)
                
                    loss = loss.mean()

                    epoch_loss += loss.item() * len(inputs)
                    len_input += len(inputs)

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                pbar.set_postfix({"Loss": epoch_loss / len_input})

                curr_loss = epoch_loss / len_input
                scheduler.step(curr_loss)
                logger.add_scalar

                if curr_loss < best_loss:
                    best_loss = loss.item()
                    patience = 0
                    torch.save(self.state_dict(), f'{save_path}/model.pt')
                else:
                    patience += 1
                    if patience == 500:
                        print(f'Early stopping with loss {best_loss}')
                        break

                if epoch % 1000 == 0:
                    torch.save(self.state_dict(), f'{save_path}/model_{epoch}.pt')
                    
                if reset_epoch > 0 and (epoch + 1) % reset_epoch == 0:
                    x = np.zeros_like(meta.x.detach().cpu().numpy())
                    for start_idx in range(0, meta.x.shape[0], meta.batch_size):
                        data = meta.x[start_idx:start_idx+meta.batch_size]
                        mask = meta.mask[start_idx:start_idx+meta.batch_size]
                        x[start_idx: start_idx+meta.batch_size] = self.fill(data=data, 
                                                                            mask=mask, 
                                                                            batch_size=meta.batch_size)
                    x = torch.from_numpy(x).to(device)
                    meta.x = meta.x * meta.mask + (x * (1 - reset_beta) + meta.x * reset_beta) * (1 - meta.mask)
                    train_loader = DataLoader(meta, batch_size=meta.batch_size, shuffle=True)
                    

                pbar.update(1)
    
        end_time = time.time()
        print('Time: ', end_time - start_time)
        

class PositionalEmbedding(torch.nn.Module):
    def __init__(self, num_channels, max_positions=1000, endpoint=False):
        super().__init__()
        self.num_channels = num_channels
        self.max_positions = max_positions
        self.endpoint = endpoint

    def forward(self, x):
        freqs = torch.arange(start=0, end=self.num_channels//2, dtype=torch.float32, device=x.device)
        freqs = freqs / (self.num_channels // 2 - (1 if self.endpoint else 0))
        freqs = (1 / self.max_positions) ** freqs
        x = x.ger(freqs.to(x.dtype))
        x = torch.cat([x.cos(), x.sin()], dim=1)
        return x


class MLPDiffusion(nn.Module):
    def __init__(self, d_in, dim_t=1024):
        super().__init__()
        self.dim_t = dim_t

        self.proj = nn.Linear(d_in, dim_t)

        self.mlp = nn.Sequential(
            nn.Linear(dim_t, dim_t * 2),
            nn.SiLU(),
            # nn.Linear(dim_t * 2, dim_t * 2),
            # nn.SiLU(),
            # nn.Linear(dim_t * 2, dim_t * 2),
            # nn.SiLU(),
            nn.Linear(dim_t * 2, dim_t),
            nn.SiLU(),
            nn.Linear(dim_t, d_in),
        )

        self.map_noise = PositionalEmbedding(num_channels=dim_t)
        self.time_embed = nn.Sequential(
            nn.Linear(dim_t, dim_t),
            nn.SiLU(),
            nn.Linear(dim_t, dim_t)
        )
    
    def forward(self, x, t, class_labels=None):
        emb = self.map_noise(t)
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape) # swap sin/cos
        emb = self.time_embed(emb)
    
        x = self.proj(x) + emb
        return self.mlp(x)

