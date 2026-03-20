import numpy as np
import torch 
import torch.nn as nn
import os 
from tqdm import tqdm
from typing import Iterable
import torch.nn.functional as F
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

def dilate_mask(mask, radius=8):
    # mask: (B,T-1,1)，使用一维最大池化做“膨胀”
    m = mask.transpose(1,2)             # (B,1,T-1)
    k = 2*radius+1
    m = F.max_pool1d(m, kernel_size=k, stride=1, padding=radius)
    return m.transpose(1,2)             # (B,T-1,1)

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
        # === 动态 burn 上下文长度（与 train 对齐）===
        self._burn_in_ctx = getattr(args, "burn_in_ctx", 16)

        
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

    def train_batch(self, observations, actions, populations, timesteps, time_h, mask, prob=0.):
        assert self._update_obs
        B, T = observations.shape[0], observations.shape[1]
        device = observations.device

        # === 基础清洗 ===
        obs_mask_full = mask        # (B,T,1)
        observations_in = torch.nan_to_num(observations, 0.0).clamp_(-10, 10)
        actions_in      = torch.nan_to_num(actions,      0.0).clamp_(-10, 10)
        populations_in  = torch.nan_to_num(populations,  0.0).clamp_(-10, 10)

        # === 编码 ===
        obs_embeds        = self.ObsEncoder(observations_in)
        action_embeds     = self.ActionEncoder(actions_in)
        population_embeds = self.PopulationEncoder(populations_in)

        # === 动态 burn-in：按掩码决定每个样本的起算点 b[i] ===
        ctx = self._burn_in_ctx  # 你可以在 __init__ 里设置 self._burn_in_ctx=16/32
        m = obs_mask_full.squeeze(-1)            # (B,T)

        # 是否有任何观测
        has_any = m.any(dim=1)                   # (B,)
        # 首个观测的下标（若没有观测，就先置 0，之后会特殊处理）
        # 用 cummax 找第一个 True 更稳：位置 where (cummax==1 & m==1)
        csum = m.cumsum(dim=1)
        first_mask = (csum == 1) & (m == 1)
        t_first = torch.argmax(first_mask.int(), dim=1)             # (B,)
        # 对于没有观测的样本，把 t_first 置为 T-1，并在后面把训练掩码全置 0
        t_first = torch.where(has_any, t_first, torch.full_like(t_first, T-1))

        b = (t_first - ctx).clamp(min=0, max=T-2)                   # (B,)

        # 构造时间索引 1..T-1（和 z_preds / target 对齐）
        t_idx = torch.arange(1, T, device=device).view(1, T-1, 1)   # (1,T-1,1)
        b_exp = b.view(B, 1, 1)                                     # (B,1,1)

        # train_mask：仅当 t > b[i] 且该时刻有观测时才训练
        target_mask_raw = obs_mask_full[:, 1:]                      # (B,T-1,1)
        burn_ok = (t_idx > b_exp).float()                           # (B,T-1,1)
        train_mask = target_mask_raw * burn_ok                      # (B,T-1,1)

        # 对“没有任何观测”的样本，整段都不训练（mask=0）
        train_mask = torch.where(
            has_any.view(B,1,1).expand_as(train_mask),
            train_mask,
            torch.zeros_like(train_mask)
        )
        
        # # 加强两端监督
        # w = torch.ones_like(train_mask)
        # t = torch.arange(1, T, device=observations.device).view(1, T-1, 1)
        # front = (t <= 20).float()
        # back  = (t >= (T-20)).float()
        # w = w * (1.0 + 1.0*front + 1.0*back)  # 两端加 1 倍权重
        # train_mask = train_mask * w


        # —— 纯 TF 前向 + TBPTT 截断 ——
        rnn_hidden_state = None
        z_preds = []
        z_state = None
        detach_every = getattr(self, "_tbptt_k", 16)
        steps_since_detach = 0

        for i in range(1, T):
            prev_state = obs_embeds[:, i-1:i]  # 先不做 scheduled sampling
            stacked_inputs = torch.cat([prev_state,
                                        action_embeds[:, i-1:i],
                                        population_embeds[:, i-1:i]], dim=-1)
            stacked_inputs = torch.nan_to_num(stacked_inputs, 0.0, 1e6, -1e6).clamp_(-1e6, 1e6)
            z_state, rnn_hidden_state = self.DynamicModel(stacked_inputs, rnn_hidden_state)
            z_state = torch.nan_to_num(z_state, 0.0, 1e6, -1e6)
            z_preds.append(z_state)

            steps_since_detach += 1
            if steps_since_detach >= detach_every:
                steps_since_detach = 0
                if isinstance(rnn_hidden_state, tuple):
                    rnn_hidden_state = tuple(h.detach() for h in rnn_hidden_state)
                elif rnn_hidden_state is not None:
                    rnn_hidden_state = rnn_hidden_state.detach()
                z_state = z_state.detach()

        z_preds = torch.cat(z_preds, 1)      # (B, T-1, H)
        obs_preds = self.ObsDecoder(z_preds) # (B, T-1, 1)

        # —— 动态 burn 掩码（与你之前一致）——
        m = (~torch.isnan(observations)).float().squeeze(-1)   # (B,T)
        has_any = m.any(dim=1)
        csum = m.cumsum(dim=1)
        first_mask = (csum == 1) & (m == 1)
        t_first = torch.argmax(first_mask.int(), dim=1)
        t_first = torch.where(has_any, t_first, torch.full_like(t_first, T-1))

        ctx = getattr(self, "_burn_in_ctx", 16)
        b = (t_first - ctx).clamp(min=0, max=T-2)
        t_idx = torch.arange(1, T, device=observations.device).view(1, T-1, 1)
        b_exp = b.view(B,1,1)
        target_mask_raw = (~torch.isnan(observations)).float()[:, 1:]      # (B,T-1,1)
        burn_ok = (t_idx > b_exp).float()
        train_mask = target_mask_raw * burn_ok
        train_mask = torch.where(has_any.view(B,1,1), train_mask, torch.zeros_like(train_mask))

        # —— 两端加权（可选）——
        t = torch.arange(1, T, device=observations.device).view(1, T-1, 1)
        front = (t <= 20).float()
        back  = (t >= (T-20)).float()
        train_mask = train_mask * (1.0 + 1.0*front + 1.0*back)

        # —— 只用重构 & 一致性（先把 auc/cmax=0）——
        target_obs = observations[:, 1:]


        # train_mask: (B, T-1, 1)
        per_sample_eff = train_mask.view(B, -1).mean(dim=1).clamp(min=1e-6)  # 每个样本的监督占比
        w_per_sample = (1.0 / per_sample_eff)                                # 反稀释
        w_per_sample = w_per_sample / w_per_sample.mean()                     # 归一到均值=1
        w_per_sample = w_per_sample.clamp(max=10.0).detach()                  # 上限，防爆

        # 广播到 (B,T-1,1)
        w_broadcast = w_per_sample.view(B, 1, 1)

        reconstruction_loss = masked_mse(
            obs_preds, target_obs, train_mask * w_broadcast
        ) * self._loss_scale["reconstruction"]
        # reconstruction_loss = masked_mse(obs_preds, target_obs, train_mask) * self._loss_scale["reconstruction"]
        
        local_mask = dilate_mask(train_mask, radius=8)
        w_cons = 0.1                            # 一致性降权（原来 1.0 太猛）
        consistency_loss = masked_mse(z_preds, obs_embeds[:,1:], local_mask) * w_cons
        # consistency_loss    = masked_mse(z_preds,   obs_embeds[:, 1:], torch.ones_like(train_mask)) * self._loss_scale["consistency"]
        
        dz = z_preds[:, 1:, :] - z_preds[:, :-1, :]
        smooth_loss = (dz**2).mean() * 0.01     # 权重 1e-2 或 5e-3 先试

        
        obs_loss = reconstruction_loss + consistency_loss + smooth_loss

        model_loss = obs_loss  # auc/cmax 先设为 0


        # === 自由 rollout：从“动态 burn 起点 b[i]”处的真值嵌入启动 ===
        # 为了向量化，我们把 <=b 的位置置为 NaN，AUC/Cmax 只在其后计算
        # 构造 keep_after_b 掩码，保留 t >= b[i]
        keep_after_b = (torch.arange(T, device=device).view(1,T,1) >= b.view(B,1,1)).float()
        obs_for_auc_true = torch.where(keep_after_b.bool(), observations, torch.full_like(observations, float('nan')))
        # 预测侧：用 roll-out 从各自的 b[i] 起步
        # 这里简单起见，从固定的“b 的最小值”起 roll；也可以逐样本 for 循环更精确
        b_min = int(b.min().item())
        z_free = obs_embeds[:, b_min:b_min+1].detach()
        h_free = None
        z_roll_list = []
        for i in range(b_min + 1, T):
            inp_free = torch.cat([z_free, action_embeds[:, i-1:i], population_embeds[:, i-1:i]], dim=-1)
            inp_free = torch.nan_to_num(inp_free, 0.0, 1e6, -1e6).clamp_(-1e6, 1e6)
            z_free, h_free = self.DynamicModel(inp_free, h_free)
            z_free = torch.nan_to_num(z_free, 0.0, 1e6, -1e6)
            z_roll_list.append(z_free)
        if len(z_roll_list) == 0:
            obs_pred_roll = torch.zeros_like(obs_preds)  # 极端短序列保护
        else:
            z_roll        = torch.cat(z_roll_list, 1)                    # (B, T-b_min-1, H)
            obs_pred_roll = self.ObsDecoder(z_roll)                      # (B, T-b_min-1, 1)
        pred_full_roll = torch.cat([observations_in[:, :b_min+1], obs_pred_roll], dim=1)  # (B,T,1)

        # === AUC/Cmax：在“>= b[i]”的时间段上计算（用 NaN 掩掉之前部分）===
        auc_true = auc_masked_trapz(obs_for_auc_true, time_h)
        # 预测侧也掩掉 < b[i] 的部分
        pred_for_auc = torch.where(keep_after_b.bool(), pred_full_roll, torch.full_like(pred_full_roll, float('nan')))
        auc_pred = auc_masked_trapz(pred_for_auc, time_h)
        auc_loss = ((auc_pred - auc_true) ** 2).mean() * self._loss_scale["auc"]

        # Cmax 同理（忽略 NaN）
        cmax_true = cmax_ignore_nan(obs_for_auc_true)
        cmax_pred = cmax_ignore_nan(pred_for_auc)
        cmax_loss = nn.functional.mse_loss(cmax_pred, cmax_true) * self._loss_scale["cmax"]

        # === 汇总 & 守护 ===
        model_loss = 0
        if self._update_obs:
            model_loss += obs_loss
        model_loss += auc_loss + cmax_loss

        if not torch.isfinite(model_loss):
            print("[WARN] non-finite loss; skip step")
            self.model_optimizer.zero_grad(set_to_none=True)
            return {}, obs_preds.detach()

        self.model_optimizer.zero_grad()
        model_loss.backward()
        total_norm = torch.nn.utils.clip_grad_norm_(get_parameters(self.update_list), max_norm=min(self._grad_clip_norm, 5.0))
        if not torch.isfinite(total_norm):
            print(f"[WARN] grad norm={total_norm}; skip step")
            self.model_optimizer.zero_grad(set_to_none=True)
            return {}, obs_preds.detach()

        self.model_optimizer.step()
        self.scheduler.step()

        train_metrics = {
            'train/model_loss': model_loss.item(),
            'train/obs_loss': obs_loss.item(),
            'train/w_per_sample': float(w_per_sample.mean().item()), 
            'train/reconstruction_loss': reconstruction_loss.item(),
            'train/consistency_loss': consistency_loss.item(),
            'train/smooth_loss': smooth_loss.item(),
            'train/auc_loss': auc_loss.item(),
            'train/cmax_loss': cmax_loss.item(),
            'train/burn_ctx': float(ctx),
            'train/t_first_mean': float(t_first.float().mean().item()),
            "active_frac": float(train_mask.mean().item()),
            "tf_prob": 0.0,               # 先固定 0
            "grad_norm": float(total_norm) if torch.isfinite(total_norm) else -1,
            "pred_scale": float(torch.nan_to_num(obs_preds).abs().mean().item())

        }
        return train_metrics, obs_preds.detach()


    
    def train(self):
        for model in self.world_list:
            model.train()
    
    def eval(self):
        for model in self.world_list:
            model.eval()

    @torch.no_grad()
    def eval_batch(self, observations, actions, populations, timesteps):
        B, T = observations.shape[0], observations.shape[1]
        device = observations.device

        ctx = self._burn_in_ctx

        # === 掩码 & 清洗（与 train 对齐）===
        obs_mask_full = (~torch.isnan(observations)).float()                # (B,T,1)
        observations_in = torch.nan_to_num(observations, 0.0).clamp_(-10, 10)
        actions_in      = torch.nan_to_num(actions,      0.0).clamp_(-10, 10)
        populations_in  = torch.nan_to_num(populations,  0.0).clamp_(-10, 10)

        # === 编码 ===
        obs_embeds        = self.ObsEncoder(observations_in)
        action_embeds     = self.ActionEncoder(actions_in)
        population_embeds = self.PopulationEncoder(populations_in)

        # === 动态 burn-in：为每个样本计算 b[i] ===
        m = obs_mask_full.squeeze(-1)                                       # (B,T)
        has_any = m.any(dim=1)                                              # (B,)
        csum = m.cumsum(dim=1)
        first_mask = (csum == 1) & (m == 1)
        t_first = torch.argmax(first_mask.int(), dim=1)                     # (B,)
        t_first = torch.where(has_any, t_first, torch.full_like(t_first, T-1))
        b = (t_first - ctx).clamp(min=0, max=T-2)                           # (B,)

        # === Teacher forcing 全序列前向，得到 z_preds(1..T-1) ===
        rnn_hidden_state = None
        z_preds = []
        z_state = None
        for i in range(1, T):
            prev_state = obs_embeds[:, i-1:i]  # eval 用纯 teacher-forcing
            stacked_inputs = torch.cat([prev_state,
                                        action_embeds[:, i-1:i],
                                        population_embeds[:, i-1:i]], dim=-1)
            stacked_inputs = torch.nan_to_num(stacked_inputs, 0.0, 1e6, -1e6).clamp_(-1e6, 1e6)
            z_state, rnn_hidden_state = self.DynamicModel(stacked_inputs, rnn_hidden_state)
            z_preds.append(z_state)

        z_preds = torch.cat(z_preds, dim=1)                                  # (B,T-1,H)
        obs_preds = self.ObsDecoder(z_preds)                                 # (B,T-1,1)

        # === 只在 “t > b[i] 且有观测” 的位置评估 rollout_loss ===
        target_obs  = observations[:, 1:]                                    # (B,T-1,1)
        target_mask_raw = obs_mask_full[:, 1:]                               # (B,T-1,1)

        t_idx = torch.arange(1, T, device=device).view(1, T-1, 1)            # (1,T-1,1)
        b_exp = b.view(B, 1, 1)
        burn_ok = (t_idx > b_exp).float()                                    # (B,T-1,1)
        eval_mask = target_mask_raw * burn_ok                                # (B,T-1,1)

        rollout_loss = masked_mse(obs_preds, target_obs, eval_mask)

        # === Cmax 只在 t >= b[i] 的区间上算（把更早的点置 NaN）===
        keep_after_b = (torch.arange(T, device=device).view(1, T, 1) >= b.view(B, 1, 1)).float()
        # 真实序列：保留 >=b 的段
        obs_for_cmax_true = torch.where(keep_after_b.bool(),
                                        observations,
                                        torch.full_like(observations, float('nan')))
        # 预测序列：teacher-forcing 版的全长预测（首步拼真实 t=0）
        pred_full = torch.cat([observations_in[:, :1], obs_preds], dim=1)    # (B,T,1)
        pred_for_cmax = torch.where(keep_after_b.bool(),
                                    pred_full,
                                    torch.full_like(pred_full, float('nan')))

        cmax_true = cmax_ignore_nan(obs_for_cmax_true)                       # (B,)
        cmax_pred = cmax_ignore_nan(pred_for_cmax)                           # (B,)
        cmax_loss = nn.functional.mse_loss(cmax_pred, cmax_true)

        metrics = {
            "rollout_loss": rollout_loss.item(),
            "cmax_loss": cmax_loss.item(),
            "burn_ctx": float(ctx),
            "t_first_mean": float(t_first.float().mean().item()),
        }
        return metrics

    def rollout_impute(self, observations, actions, populations, timesteps, train_mask, rollout_mode="all"): 
        """
        使用rollout对数据进行补全，并在遇到真实数据点时调整obs_decoder
        :param observations: 输入的观察数据
        :param actions: 输入的动作数据
        :param populations: 输入的种群数据
        :param timesteps: 时间步数据
        :param train_mask: 指示哪些数据点是真实的
        :param rollout_mode: roll-out模式
        :return: 补全后的数据
        """
        B, T = observations.shape[0], observations.shape[1]
        device = observations.device

        # 确保输入数据需要梯度
        observations = observations.clone().detach().requires_grad_(True)
        actions = actions.clone().detach().requires_grad_(True)
        populations = populations.clone().detach().requires_grad_(True)

        # 编码输入数据
        action_embeds = self.ActionEncoder(actions)
        population_embeds = self.PopulationEncoder(populations)
        obs_embeds = self.ObsEncoder(observations)

        rnn_hidden_state = None
        z_preds = []

        # 通过rollout补全数据
        for i in range(1, T):
            prev_state = obs_embeds[:, i-1:i]  # 使用之前的状态
            stacked_inputs = torch.cat([prev_state if i == 1 else z_state,
                                        action_embeds[:, i-1:i],
                                        population_embeds[:, i-1:i]], dim=-1)
            stacked_inputs = torch.nan_to_num(stacked_inputs, 0.0, 1e6, -1e6).clamp_(-1e6, 1e6)
            z_state, rnn_hidden_state = self.DynamicModel(stacked_inputs, rnn_hidden_state)
            z_preds.append(z_state)

        z_preds = torch.cat(z_preds, dim=1)  # (B, T-1, H)
        obs_preds = self.ObsDecoder(z_preds)  # (B, T-1, 1)
        obs_preds = torch.cat([observations[:, 0:1], obs_preds], dim=1)

        # 创建掩码来标识真实数据点
        mask = train_mask.bool()
        
        # 计算所有真实数据点的损失
        impute_loss = torch.nn.functional.mse_loss(
            obs_preds[mask], 
            observations[mask], 
            reduction='sum'
        )
        
        # 计算有效点的数量
        valid_points = mask.sum().item()
        
        if valid_points > 0:
            impute_loss = impute_loss / valid_points
        else:
            impute_loss = torch.tensor(0.0, device=device, requires_grad=True)
        
        # 用真实值替换预测值中的真实数据点
        obs_preds_copy = obs_preds.clone().detach()
        obs_preds_copy[mask] = observations[mask].detach()

        return obs_preds, obs_preds_copy, impute_loss


    @torch.no_grad()
    def rollout_batch(self, observations, actions, populations, timesteps, rollout_mode="all"):
        self.eval()
        # 使用补全数据进行rollout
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
