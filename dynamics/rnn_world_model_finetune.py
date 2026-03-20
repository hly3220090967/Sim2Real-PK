import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Iterable

from models.rnn import RNNModel
from models.dense import DenseModel
from models.utils import get_parameters


# ========== 小工具 ==========
def masked_mse(pred, target, mask, eps=1e-8):
    """只在 mask==1 的位置计算 MSE；若全为0，则返回0避免 NaN 干扰"""
    pred   = torch.nan_to_num(pred,   nan=0.0, posinf=0.0, neginf=0.0)
    target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
    mask   = torch.nan_to_num(mask,   nan=0.0, posinf=0.0, neginf=0.0)
    num = ( (pred - target) ** 2 * mask ).sum()
    den = mask.sum().clamp_min(eps)
    return num / den


# ========== 主模型（精简版）==========
class RNNWorldModel_finetune:
    """
    精简要点：
    1) 训练的重构损失改到“free rollout 段”，与推理一致；
    2) 动态 burn-in：每个样本从其首个观测前 ctx 步作为起点；
    3) 去掉两端加权、AUC/Cmax 和一致性项（需要时再加回）；
    4) 仅保留可选的很小平滑正则（默认0）。
    """
    def __init__(self, args):
        args.embed_size = args.modelstate_size * 3

        self.DynamicModel      = RNNModel(args.embed_size,       args.modelstate_size, **args.dynamic_model).to(args.device)
        self.ObsEncoder        = DenseModel(args.modelstate_size, args.observation_dim, **args.obs_encoder).to(args.device)
        self.ObsDecoder        = DenseModel(args.observation_dim, args.modelstate_size, **args.obs_decoder).to(args.device)
        self.ActionEncoder     = DenseModel(args.modelstate_size, args.action_dim,      **args.action_encoder).to(args.device)
        self.PopulationEncoder = DenseModel(args.modelstate_size, args.population_dim,  **args.population_encoder).to(args.device)

        self.world_list = [self.DynamicModel, self.ObsEncoder, self.ObsDecoder, self.ActionEncoder, self.PopulationEncoder]
        self.world_name = ['DynamicModel', 'ObsEncoder', 'ObsDecoder', 'ActionEncoder', 'PopulationEncoder']

        self.device            = args.device
        self._loss_scale       = args.loss_scale
        self._grad_clip_norm   = args.grad_clip_norm
        self._update_obs       = args.update_obs

        # 可选：很小的状态平滑正则（对 z 的一阶差分），默认 0 不启用
        self._smooth_coef      = getattr(args, "smooth_coef", 0.0)

        # 动态 burn-in 上下文长度
        self._burn_in_ctx      = getattr(args, "burn_in_ctx", 16)

        # TBPTT 截断步（用于 TF 编码部分，不是关键；不想要可设大点或移除）
        self._tbptt_k          = getattr(args, "tbptt_k", 32)

        # 只更新你指定的模块
        self.update_list = []
        if getattr(args, "update_list", None) is not None:
            for k in args.update_list:
                self.update_list.append(self.__dict__[k])
        else:
            if self._update_obs:
                self.update_list.extend(self.world_list)

        self.model_optimizer = torch.optim.Adam(get_parameters(self.update_list), lr=args.model_lr)

        # 简单的指数衰减学习率，也可去掉
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.model_optimizer, gamma=0.998)

        self.model_summary()
        
    def _torch_train(self, mode=True):
        for model in self.world_list:
            model.train(mode)
            
    # --------- 实用方法 ----------
    def model_summary(self):
        total_param = 0
        print('-' * 50)
        for name, model in zip(self.world_name, self.world_list):
            n = sum(p.numel() for p in model.parameters())
            total_param += n
            print(f"{name} Params: {n/1_048_576:.2f} M")
            print(f"Estimated {name} Size: {n*4/1_048_576:.2f} MB")
            print('-' * 50)
        print(f"Total Params: {total_param/1_048_576:.2f} M")
        print(f"Estimated Total Size: {total_param*4/1_048_576:.2f} MB")
        print('-' * 50)

    def train(self):  # 只控制子模块的 mode，不改 requires_grad
        for m in self.world_list:
            m.train()

    def eval(self):
        for m in self.world_list:
            m.eval()

    # --------- 训练核心：在 free rollout 段做重构 ----------
    def train_batch(self, observations, actions, populations, timesteps, time_h, prob=0.):
        """
        取消 burn-in：与 eval 完全一致的前向（纯 teacher forcing），
        仅在有真实观测的位置用 mask 计算 loss。
        """
        assert self._update_obs
        B, T = observations.shape[:2]

        # 1) 基础清洗（不改分布，只去 NaN）
        obs_mask_full = (~torch.isnan(observations)).float()          # (B,T,1)
        observations_in = torch.nan_to_num(observations, 0.0)
        actions_in      = torch.nan_to_num(actions,      0.0)
        populations_in  = torch.nan_to_num(populations,  0.0)

        # 2) 编码
        obs_embeds        = self.ObsEncoder(observations_in)
        action_embeds     = self.ActionEncoder(actions_in)
        population_embeds = self.PopulationEncoder(populations_in)

        # 3) 纯 teacher-forcing 前向（与 eval 对齐）
        rnn_hidden_state = None
        z_preds = []
        for i in range(1, T):
            prev_state = obs_embeds[:, i-1:i]  # 不做 scheduled sampling
            stacked = torch.cat([prev_state,
                                action_embeds[:, i-1:i],
                                population_embeds[:, i-1:i]], dim=-1)
            stacked = torch.nan_to_num(stacked, 0.0)
            z_i, rnn_hidden_state = self.DynamicModel(stacked, rnn_hidden_state)
            z_i = torch.nan_to_num(z_i, 0.0)
            z_preds.append(z_i)

        z_preds   = torch.cat(z_preds, 1)          # (B, T-1, H)
        obs_preds = self.ObsDecoder(z_preds)       # (B, T-1, 1)

        # 4) 仅在有观测的位置回传
        target_obs = observations[:, 1:]           # (B, T-1, 1)
        obs_mask   = obs_mask_full[:, 1:]          # (B, T-1, 1)

        # （可选）样本级反稀释权重，防止可监督点极少的样本梯度过小
        per_sample_eff = obs_mask.view(B, -1).mean(dim=1).clamp(min=1e-6)
        w_per_sample   = (1.0 / per_sample_eff)
        w_per_sample   = (w_per_sample / w_per_sample.mean()).clamp(max=10.0).detach()
        w_broadcast    = w_per_sample.view(B, 1, 1)

        reconstruction_loss = masked_mse(
            obs_preds, target_obs, obs_mask * w_broadcast
        ) * self._loss_scale.get("reconstruction", 1.0)

        # 一致性：让 z 贴近 encoder 的隐表征（只做软约束）

        consistency_loss = masked_mse(
            z_preds, obs_embeds[:, 1:], obs_mask
        ) * 0.1  # 比预训练小一些，避免“拉扁”z

        # （可选）轻微平滑正则
        dz          = z_preds[:, 1:, :] - z_preds[:, :-1, :]
        smooth_loss = (dz ** 2).mean() * 0.01
        
        # baseline: 惩罚预测过小（避免坍塌）
        baseline_loss = ((obs_preds.mean(dim=1) - 1.0).pow(2)).mean() * 0.01
        model_loss = reconstruction_loss + consistency_loss + smooth_loss + baseline_loss


        # 5) 反传与优化
        if not torch.isfinite(model_loss):
            print("[WARN] non-finite loss; skip step")
            self.model_optimizer.zero_grad(set_to_none=True)
            return {}, obs_preds.detach()

        self.model_optimizer.zero_grad()
        model_loss.backward()
        total_norm = torch.nn.utils.clip_grad_norm_(
            get_parameters(self.update_list), max_norm=min(self._grad_clip_norm, 5.0)
        )
        if not torch.isfinite(total_norm):
            print(f"[WARN] grad norm={total_norm}; skip step")
            self.model_optimizer.zero_grad(set_to_none=True)
            return {}, obs_preds.detach()

        self.model_optimizer.step()
        self.scheduler.step()

        train_metrics = {
            'train/model_loss': model_loss.item(),
            'train/obs_loss': reconstruction_loss.item(),
            'train/consistency_loss': consistency_loss.item(),
            'train/smooth_loss': smooth_loss.item(),
            'active_frac': float(obs_mask.mean().item()),
            'grad_norm': float(total_norm) if torch.isfinite(total_norm) else -1,
            'pred_scale': float(torch.nan_to_num(obs_preds).abs().mean().item()),
        }
        return train_metrics, obs_preds.detach()


    # --------- 评估：同样用 free rollout 段 ----------
    @torch.no_grad()
    def eval_batch(self, observations, actions, populations, timesteps):
        """
        与训练完全一致的前向；只是不回传梯度。
        """
        B, T = observations.shape[:2]

        obs_mask_full   = (~torch.isnan(observations)).float()
        observations_in = torch.nan_to_num(observations, 0.0)
        actions_in      = torch.nan_to_num(actions,      0.0)
        populations_in  = torch.nan_to_num(populations,  0.0)

        obs_embeds        = self.ObsEncoder(observations_in)
        action_embeds     = self.ActionEncoder(actions_in)
        population_embeds = self.PopulationEncoder(populations_in)

        rnn_hidden_state = None
        z_preds = []
        for i in range(1, T):
            prev_state = obs_embeds[:, i-1:i]
            stacked    = torch.cat([prev_state,
                                    action_embeds[:, i-1:i],
                                    population_embeds[:, i-1:i]], dim=-1)
            stacked = torch.nan_to_num(stacked, 0.0)
            z_i, rnn_hidden_state = self.DynamicModel(stacked, rnn_hidden_state)
            z_preds.append(z_i)

        z_preds   = torch.cat(z_preds, 1)
        obs_preds = self.ObsDecoder(z_preds)

        target_obs = observations[:, 1:]
        obs_mask   = obs_mask_full[:, 1:]
        rollout_loss = masked_mse(obs_preds, target_obs, obs_mask)

        # 评估 Cmax（忽略 NaN）
        # pred_full = torch.cat([observations_in[:, :1], obs_preds], dim=1)  # (B,T,1)
        # cmax_true = cmax_ignore_nan(observations)
        # cmax_pred = cmax_ignore_nan(pred_full)
        # cmax_loss = nn.functional.mse_loss(cmax_pred, cmax_true)

        metrics = {
            "rollout_loss": rollout_loss.item(),
            # "cmax_loss": cmax_loss.item(),
        }
        return metrics

    # --------- 推理：完整自由 rollout（从 t=0 起）----------
    @torch.no_grad()
    def rollout_batch(self, observations, actions, populations, timesteps, rollout_mode="all"):
        """
        推理/可视化用：与 eval 前向一致（纯 TF，首步拼真值）。
        """
        self.eval()

        obs_embeds        = self.ObsEncoder(observations)
        action_embeds     = self.ActionEncoder(actions)
        population_embeds = self.PopulationEncoder(populations)

        rnn_hidden_state = None
        z_preds = []
        for i in range(1, observations.shape[1]):
            prev_state = obs_embeds[:, i-1:i]
            stacked = torch.cat([prev_state if i == 1 else z_i,
                                action_embeds[:, i-1:i],
                                population_embeds[:, i-1:i]], -1)
            # stacked = torch.nan_to_num(stacked, 0.0)
            z_i, rnn_hidden_state = self.DynamicModel(stacked, rnn_hidden_state)
            z_preds.append(z_i)

        z_preds   = torch.cat(z_preds, 1)
        obs_preds = self.ObsDecoder(z_preds)
        self.train()
        return obs_preds

    # --------- 存取 ----------
    def save_model(self, iter, save_dir):
        save_dict = {
            'DynamicModel':      self.DynamicModel.state_dict(),
            'ObsEncoder':        self.ObsEncoder.state_dict(),
            'ObsDecoder':        self.ObsDecoder.state_dict(),
            'ActionEncoder':     self.ActionEncoder.state_dict(),
            'PopulationEncoder': self.PopulationEncoder.state_dict()
        }
        path = f"{save_dir}/models_{iter}.pth"
        torch.save(save_dict, path)

    def load_model(self, load_path):
        sd = torch.load(load_path, map_location=self.device)
        for k in self.world_name:
            if k in sd:
                try:
                    self.__dict__[k].load_state_dict(sd[k])
                except Exception:
                    continue
        print(f"load model from {load_path}")
