import numpy as np
import torch 
import torch.nn as nn
import os 
from tqdm import tqdm
from typing import Iterable

from models.rnn import RNNModel
from models.dense import DenseModel
from models.utils import get_parameters


def get_parameters(modules: Iterable[nn.Module]):
    """
    Given a list of torch modules, returns a list of their parameters.
    :param modules: iterable of modules
    :returns: a list of parameters
    """
    model_parameters = []
    for module in modules:
        model_parameters += list(module.parameters())
    return model_parameters

def make_obs_mask(x):
    """x: (B, T, C=1)  返回 mask:(B,T,1) 1=有效观测, 0=NaN"""
    return (~torch.isnan(x)).float()

def masked_mse(pred, target, mask, eps=1e-8):
    """只在 mask==1 的位置计算 MSE；若全是0，返回0避免 NaN 扰动"""
    pred   = torch.nan_to_num(pred,   nan=0.0, posinf=0.0, neginf=0.0)
    target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
    mask   = torch.nan_to_num(mask,   nan=0.0, posinf=0.0, neginf=0.0)

    diff2 = (pred - target) ** 2
    num = (diff2 * mask).sum()
    den = mask.sum().clamp_min(eps)
    return num / den

def auc_masked_trapz(obs, t):
    """
    对每个样本，按有效相邻点计算梯形面积。obs:(B,T,1) t:(B,T)
    仅在 obs[:,k], obs[:,k-1] 均非 NaN 才计入。
    返回 batch 平均 AUC（标量）
    """
    obs = obs.squeeze(-1)                      # (B,T)
    valid = ~torch.isnan(obs)                  # (B,T)

    dt = t[:, 1:] - t[:, :-1]                 # (B,T-1)
    avg = (obs[:, 1:] + obs[:, :-1]) / 2      # (B,T-1)
    valid_pair = valid[:, 1:] & valid[:, :-1] # (B,T-1)

    # 屏蔽无效对
    dt = torch.where(valid_pair, dt, torch.zeros_like(dt))
    avg = torch.where(valid_pair, avg, torch.zeros_like(avg))

    auc_per_sample = (avg * dt).sum(dim=1)    # (B,)
    return auc_per_sample.mean()

def tmax_ignore_nan(obs):
    """沿时间维找最大值位置，忽略 NaN（把 NaN -> -inf）"""
    x = torch.nan_to_num(obs, nan=float('-inf'))
    # obs:(B,T,1) or (B,T) 都兼容
    if x.dim() == 3:
        x2 = x.squeeze(-1)
    else:
        x2 = x
    return torch.argmax(x2, dim=1)            # (B,)

def cmax_ignore_nan(obs):
    """忽略 NaN 的 Cmax；用 torch.nanmax"""
    x = obs.squeeze(-1) if obs.dim() == 3 else obs
    # nanmax 返回 (values, indices)
    x = torch.nan_to_num(x, nan=float('-inf'))
    cmax, _ = torch.max(x, dim=1)
    return cmax    

class RNNWorldModel_finetune():
    def __init__(self, args):
        args.embed_size = args.modelstate_size * 3
        
        self.DynamicModel = RNNModel(args.embed_size, args.modelstate_size, **args.dynamic_model).to(args.device)
        
        self.ObsEncoder = DenseModel(args.modelstate_size, args.observation_dim, **args.obs_encoder).to(args.device)
        self.ObsDecoder = DenseModel(args.observation_dim, args.modelstate_size, **args.obs_decoder).to(args.device)
        self.ActionEncoder = DenseModel(args.modelstate_size, args.action_dim, **args.action_encoder).to(args.device)
        self.PopulationEncoder = DenseModel(args.modelstate_size, args.population_dim, **args.population_encoder).to(args.device)
        
        self.world_list = [self.DynamicModel, self.ObsEncoder, self.ObsDecoder, self.ActionEncoder, self.PopulationEncoder]
        self.world_name = ['DynamicModel', 'ObsEncoder', 'ObsDecoder', 'ActionEncoder', 'PopulationEncoder']

        self.device = args.device
        self._loss_scale = args.loss_scale
        self._grad_clip_norm = args.grad_clip_norm
        
        self._loss_scale = args.loss_scale
        self._update_obs = args.update_obs
        
        self.update_list = []
        if args.update_list is not None:
            for k in args.update_list:
                self.update_list.append(self.__dict__[k])
        else:
            if self._update_obs:
                self.update_list.extend([self.DynamicModel, self.ObsEncoder, self.ObsDecoder, self.ActionEncoder, self.PopulationEncoder])
        self.model_optimizer = torch.optim.Adam(get_parameters(self.update_list), lr=args.model_lr)
        
        # self.scheduler = torch.optim.lr_scheduler.StepLR(self.model_optimizer, step_size=100, gamma=0.9)
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(
            self.model_optimizer,
            gamma=0.998
        )
        
        self.model_summary()

    def _torch_train(self, mode=True):
        for model in self.world_list:
            model.train(mode)
    
    def model_summary(self):
        total_param = 0
        print('-' * 50)
        for name, model in zip(self.world_name, self.world_list):
            param_num = sum(p.numel() for p in model.parameters())
            total_param += param_num  # Update total_param by adding param_num
            print("%s Params: %.2f M" % (name, param_num / (1024 * 1024)))
            print("Estimated %s Size: %.2f MB" % (name, param_num * 4 / (1024 * 1024)))
            print('-' * 50)

        model_size = total_param * 4 / (1024 * 1024)
        print("Total Params: %.2f M" % (total_param / (1024 * 1024)))
        print("Estimated Total Size: %.2f MB" % model_size)
        print('-' * 50)
        print('-' * 50)

                            # (B,)

    def train_batch(self, observations, actions, populations, timesteps, time_h, prob=0.):
        assert self._update_obs

        # ====== 观测掩码 & 清洗输入 ======
        obs_mask_full = make_obs_mask(observations)     # (B,T,1)
        observations_in = torch.nan_to_num(observations, nan=0.0)

        # 编码
        obs_embeds = self.ObsEncoder(observations_in)
        action_embeds = self.ActionEncoder(actions)
        population_embeds = self.PopulationEncoder(populations)

        # RNN 预测
        rnn_hidden_state = None
        z_preds = []
        for i in range(1, observations_in.shape[1]):
            stacked_inputs = torch.cat([
                obs_embeds[:, i-1: i] if (i==1) else z_state, 
                action_embeds[:, i-1: i], 
                population_embeds[:, i-1: i]
            ], -1)
            z_state, rnn_hidden_state = self.DynamicModel(stacked_inputs, rnn_hidden_state)
            z_preds.append(z_state)

        z_preds = torch.cat(z_preds, 1)                  # (B,T-1,H)
        obs_preds = self.ObsDecoder(z_preds)             # (B,T-1,1)

        # ====== 重构损失与一致性损失（带掩码）======
        target_obs = observations[:, 1:]                 # (B,T-1,1) 仍保持 NaN
        target_mask = obs_mask_full[:, 1:]               # (B,T-1,1) 1=有效
        reconstruction_loss = masked_mse(obs_preds, target_obs, target_mask) * self._loss_scale["reconstruction"]
        consistency_loss    = masked_mse(z_preds, obs_embeds[:, 1:], torch.ones_like(target_mask)) * self._loss_scale["consistency"]
        obs_loss = reconstruction_loss + consistency_loss

        # ====== 自由 rollout（不 teacher-forcing）======
        z_state_free = obs_embeds[:, :1].detach()
        h_free = None
        z_roll_list = []
        for i in range(1, observations_in.shape[1]):
            inp_free = torch.cat([z_state_free, action_embeds[:, i-1:i], population_embeds[:, i-1:i]], dim=-1)
            z_state_free, h_free = self.DynamicModel(inp_free, h_free)
            z_roll_list.append(z_state_free)
        z_roll = torch.cat(z_roll_list, 1)               # (B,T-1,H)
        obs_pred_roll = self.ObsDecoder(z_roll)          # (B,T-1,1)
        pred_full_roll = torch.cat([observations_in[:, :1], obs_pred_roll], dim=1)  # 用已清洗的 t=0 拼接

        # ====== AUC / Cmax（忽略 NaN）======
        auc_true = auc_masked_trapz(observations, time_h)          # 用原始 obs（含 NaN），内部会忽略 NaN
        auc_pred = auc_masked_trapz(pred_full_roll, time_h)        # 预测也有可能 NaN？这里没有，因为是网络输出
        auc_loss = ((auc_pred - auc_true) ** 2).mean() * self._loss_scale["auc"]

        # Cmax：忽略 NaN
        tmax_true = tmax_ignore_nan(observations)                  # (B,)
        cmax_true = torch.gather(torch.nan_to_num(observations.squeeze(-1), nan=float('-inf')), 1, tmax_true.unsqueeze(1)).squeeze(1)
        tmax_pred = tmax_ignore_nan(pred_full_roll)
        cmax_pred = torch.gather(pred_full_roll.squeeze(-1), 1, tmax_pred.unsqueeze(1)).squeeze(1)
        cmax_loss = nn.functional.mse_loss(cmax_pred, cmax_true) * self._loss_scale["cmax"]

        # ====== 总损失 & 反传 ======
        model_loss = 0
        if self._update_obs:
            model_loss += obs_loss
        model_loss += auc_loss
        model_loss += cmax_loss

        train_metrics = {
            'train/model_loss': model_loss.item(),
            'train/obs_loss': obs_loss.item(),
            'train/reconstruction_loss': reconstruction_loss.item(),
            'train/consistency_loss': consistency_loss.item(),
            'train/auc_loss': auc_loss.item(),
            'train/cmax_loss': cmax_loss.item(),
        }

        # self.model_optimizer.zero_grad()
        # model_loss.backward()
        loss = model_loss
        if not torch.isfinite(loss):
            print("[WARN] non-finite loss; skip step")
            self.model_optimizer.zero_grad(set_to_none=True)
            return train_metrics, obs_preds.detach()

        self.model_optimizer.zero_grad()
        loss.backward()


        # torch.nn.utils.clip_grad_norm_(get_parameters(self.world_list), self._grad_clip_norm)
        # self.model_optimizer.step()
        total_norm = torch.nn.utils.clip_grad_norm_(get_parameters(self.update_list), max_norm=5.0)
        if not torch.isfinite(total_norm):
            print(f"[WARN] grad norm={total_norm}; skip optimizer.step()")
            self.model_optimizer.zero_grad(set_to_none=True)
            return train_metrics, obs_preds.detach()

        self.model_optimizer.step()
        self.scheduler.step()


        return train_metrics, obs_preds.detach()
    
    def train(self):
        for model in self.world_list:
            model.train()
    
    def eval(self):
        for model in self.world_list:
            model.eval()

    @torch.no_grad()
    def eval_batch(self, observations, actions, populations, timesteps):
        obs_mask_full = make_obs_mask(observations)
        observations_in = torch.nan_to_num(observations, nan=0.0)

        obs_preds = self.rollout_batch(observations_in, actions, populations, timesteps)  # 用清洗后的输入生成
        rollout_loss = masked_mse(obs_preds, observations[:, 1:], obs_mask_full[:, 1:])

        pred_full = torch.cat([observations_in[:, :1], obs_preds], dim=1)
        cmax_true = cmax_ignore_nan(observations)      # (B,)
        cmax_pred = cmax_ignore_nan(pred_full)         # (B,)
        cmax_loss = nn.functional.mse_loss(cmax_pred, cmax_true)

        metrics = {"rollout_loss": rollout_loss.item(), "cmax_loss": cmax_loss.item()}
        return metrics

    @torch.no_grad()
    def rollout_batch(self, observations, actions, populations, timesteps, rollout_mode="all"):
        self.eval()
        # 注意：这里的 observations 建议已 nan_to_num 过（调用方刚刚做了）
        obs_embeds = self.ObsEncoder(observations)
        action_embeds = self.ActionEncoder(actions)
        population_embeds = self.PopulationEncoder(populations)

        rnn_hidden_state = None
        z_preds = []
        for i in range(1, observations.shape[1]):
            stacked_inputs = torch.cat([
                obs_embeds[:, i-1: i] if i == 1 else z_state, 
                action_embeds[:, i-1: i], 
                population_embeds[:, i-1: i]
            ], -1)
            z_state, rnn_hidden_state = self.DynamicModel(stacked_inputs, rnn_hidden_state)
            z_preds.append(z_state)

        z_preds = torch.cat(z_preds, 1)
        obs_preds = self.ObsDecoder(z_preds)
        self.train()
        return obs_preds
    
    def save_model(self, iter, save_dir):
        save_dict = {
            'DynamicModel': self.DynamicModel.state_dict(),
            'ObsEncoder': self.ObsEncoder.state_dict(),
            'ObsDecoder': self.ObsDecoder.state_dict(),
            'ActionEncoder': self.ActionEncoder.state_dict(),
            'PopulationEncoder': self.PopulationEncoder.state_dict()
        }
        save_path = os.path.join(save_dir, 'models_%d.pth' % iter)
        torch.save(save_dict, save_path)

    def load_model(self, load_path):
        save_dict = torch.load(load_path, map_location=self.device)
        for k in self.world_name:
            if k in save_dict.keys():
                try:
                    self.__dict__[k].load_state_dict(save_dict[k])
                except:
                    continue
        print('load model from %s' % load_path)
