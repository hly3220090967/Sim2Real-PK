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


class RNNWorldModelTimeAwareFinetune():
    """
    时间感知的RNN世界模型
    
    主要改进：
    1. 添加时间编码器（TimeEncoder）来处理时间间隔信息
    2. 支持非等间隔时间序列
    3. 可以在任意时间点进行预测，捕获给药后的峰值等关键时间点
    4. 保持向后兼容：如果不提供时间信息，默认等间隔行为
    """
    def __init__(self, args):
        # 添加时间编码维度：embed_size = obs + action + population + time
        self.base_pop_dim = getattr(args, 'base_pop_dim', args.population_dim)
        # 使用线性层处理高维特征
        self.high_dim_size = args.population_dim - self.base_pop_dim
        high_dim_embed_dim = args.high_dim_embed_dim
        time_embed_size = 16
        args.embed_size = args.modelstate_size * 3 + time_embed_size + high_dim_embed_dim  # 增加时间编码维度
        
        self.DynamicModel = RNNModel(args.embed_size, args.modelstate_size, **args.dynamic_model).to(args.device)
        
        self.ObsEncoder = DenseModel(args.modelstate_size, args.observation_dim, **args.obs_encoder).to(args.device)
        self.ObsDecoder = DenseModel(args.observation_dim, args.modelstate_size, **args.obs_decoder).to(args.device)
        self.ActionEncoder = DenseModel(args.modelstate_size, args.action_dim, **args.action_encoder).to(args.device)
        self.PopulationEncoder = DenseModel(args.modelstate_size, args.base_pop_dim, **args.population_encoder).to(args.device)
        if self.high_dim_size > 0:
            self.HighDimEncoder = nn.Sequential(
                nn.Linear(self.high_dim_size, 64),
                nn.ReLU(),
                nn.Linear(64, high_dim_embed_dim) # 假设映射到 16 维
            ).to(args.device)
            # 更新 RNN 的输入维度：原有的 + 高维特征的 embedding
            # 注意：args.embed_size 此时需要包含高维特征的 embedding 维度
            
        else:
            self.HighDimEncoder = None
            high_dim_embed_dim = 0        
        # 添加时间编码器：将时间间隔（delta_t）编码为modelstate_size维
        # 使用简单的MLP将标量时间间隔编码为向量
        self.TimeEncoder = nn.Sequential(
            nn.Linear(1, 64),               # 输入是 1 (delta_t)，扩展到 64
            nn.ReLU(),
            nn.Linear(64, time_embed_size) # 输出是 modelstate_size
        ).to(args.device)
        
        self.world_list = [self.DynamicModel, self.ObsEncoder, self.ObsDecoder, self.ActionEncoder, self.PopulationEncoder, self.TimeEncoder]
        self.world_name = ['DynamicModel', 'ObsEncoder', 'ObsDecoder', 'ActionEncoder', 'PopulationEncoder', 'TimeEncoder']

        self.device = args.device
        self._loss_scale = args.loss_scale
        self.cmax_scale = args.cmax_scale
        self.cmin_scale = args.cmin_scale
        self._grad_clip_norm = args.grad_clip_norm
        
        self._loss_scale = args.loss_scale
        self._update_obs = args.update_obs
        
        # 梯度累积和混合精度训练设置
        self._use_amp = getattr(args, 'use_amp', True)  # 混合精度训练
        
        self.update_list = []
        if args.update_list is not None:
            for k in args.update_list:
                self.update_list.append(self.__dict__[k])
        else:
            if self._update_obs:
                self.update_list.extend()
        self.model_optimizer = torch.optim.Adam(get_parameters(self.update_list), lr=args.model_lr)
        
        # self.scheduler = torch.optim.lr_scheduler.StepLR(self.model_optimizer, step_size=100, gamma=0.9)
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(
            self.model_optimizer,
            gamma=0.998
        )
        self.segment_len = args.segment_len   # 每次只训练 64 步的自由回放 (可根据显存调整：32~128)
        self.warmup_len = args.warmup_len    # 预热长度，用于通过真实数据建立正确的 Hidden State
        
        # 用于自适应loss权重调整
        self.current_epoch = 0
        self.total_epochs = 100  # 默认值，会在set_epoch中更新
        self.adaptive_loss_mode = False  # 是否启用自适应loss权重
        self.base_reconstruction_loss = None  # 用于记录基准loss值
        self.base_consistency_loss = None
        self.reconstruction_loss_history = []  # 用于记录前几个epoch的loss，计算更稳定的基准值
        self.consistency_loss_history = []
        self.baseline_epochs = 3  # 使用前3个epoch的平均值作为基准
        self.last_reconstruction_loss = None  # 用于检测loss是否在增加
        
        self.model_summary()

    def set_epoch(self, epoch, total_epochs):
        """设置当前epoch和总epoch数，用于自适应loss权重调整"""
        self.current_epoch = epoch
        self.total_epochs = total_epochs
    
    def set_adaptive_loss_mode(self, enabled=True):
        """启用或禁用自适应loss权重模式"""
        self.adaptive_loss_mode = enabled
    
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
    
    def get_auc(self, obs, t=None):
        #print(obs.shape)
        #print(obs[0, :]) # (batch_size, n_timepoints, 1)
        #print(t[0, :]) #(batch_size, n_timepoints)
        obs = torch.nan_to_num(obs, nan=0)
        if t is not None:
            dt = t[:, 1:] - t[:, :-1]
            dt = torch.relu(dt)
            obs_avg = (obs[:, 1:] + obs[:, :-1]) / 2.0
            auc = torch.sum(obs_avg * dt.unsqueeze(-1), dim=1).mean()
        else:
            auc = (obs[:-1] + obs[:1]).mean() / 2
        return auc
      
    def get_tmax(self, obs):
        tmax = torch.argmax(torch.nan_to_num(obs, nan=0), dim=1)
        return tmax
    
    def get_cmax(self, obs):
         obs = obs.squeeze(-1)
         cmax, _ = torch.nan_to_num(obs, nan=0).max(dim=1)
         return cmax
     
    def get_cmin(self, obs):
         obs = obs.squeeze(-1)
         cmin, _ = torch.nan_to_num(obs, nan=float('inf')).min(dim=1)
         return cmin
     
    def train_batch(self, observations, actions, populations, timesteps, time_h, mask=None, prob=0.):
        # assert self._update_obs
        
        self.train()  # 显式设置为训练模式
        # self.PopulationEncoder.eval()

        train_metrics = {}
        batch_size, seq_len, _ = observations.shape
        observations = torch.nan_to_num(observations, nan=0.0)
        actions = torch.nan_to_num(actions, nan=0.0)
        populations = torch.nan_to_num(populations, nan=0.0)
        obs_embeds = self.ObsEncoder(observations)
        action_embeds = self.ActionEncoder(actions)
        # population_embeds = self.PopulationEncoder(populations)
        # 1. 拆分 Population 数据
        # 判断传入的 populations 维度是否超过了预训练的基础维度
        if populations.shape[-1] > self.base_pop_dim:
            # 切片操作：前 base_pop_dim 是基础特征，后面是高维特征
            base_pops = populations[:, :, :self.base_pop_dim]
            high_dim_feats = populations[:, :, self.base_pop_dim:]
            
            # 分别编码
            population_embeds = self.PopulationEncoder(base_pops)
            
            # 编码高维特征并广播（假设高维特征是静态的，这里已经是 seq_len 长度了）
            # 由于 HighDimEncoder 是 MLP，它会作用在每个时间步上 (Batch, T, Dim)
            high_dim_embed = self.HighDimEncoder(high_dim_feats)
        else:
            # 只有基础特征（Pretrain 模式）
            population_embeds = self.PopulationEncoder(populations)
            high_dim_embed = None        
        # 检查 PopulationEncoder 输出是否有 NaN
        if torch.isnan(population_embeds).any() or torch.isinf(population_embeds).any():
            print("Warning: NaN/Inf detected in population_embeds after PopulationEncoder!")
            print(f"  populations stats: min={populations.min().item():.4f}, max={populations.max().item():.4f}, mean={populations.mean().item():.4f}")
            print(f"  populations shape: {populations.shape}, pop_nan: {torch.isnan(populations).any()}, pop_emb_nan: {torch.isnan(population_embeds).any()}")
            # 检查 PopulationEncoder 的参数
            for name, param in self.PopulationEncoder.named_parameters():
                if torch.isnan(param).any() or torch.isinf(param).any():
                    print(f"  PopulationEncoder.{name} has NaN/Inf parameters!")
            # 尝试修复：将 NaN 替换为 0
            population_embeds = torch.nan_to_num(population_embeds, nan=0.0, posinf=1e6, neginf=-1e6)
        
        # 计算时间间隔
        if time_h is not None:
            delta_t = time_h[:, 1:] - time_h[:, :-1]  # (batch_size, seq_len-1)
            delta_t = delta_t.clamp(min=1e-6)
            # 扩展维度以适配 Linear 层: (B, T-1, 1)
            delta_t_full = delta_t.unsqueeze(-1)
        else:
            # 如果没有提供时间信息，假设等间隔（delta_t=1）
            # 注意：循环从 i=1 开始，只有 T-1 次迭代，所以需要 T-1 个时间嵌入
            delta_t_full = torch.ones(observations.shape[0], observations.shape[1] - 1, 1, 
                                     device=observations.device)
        
        time_embeds = self.TimeEncoder(delta_t_full)

        # rnn_hidden_state = None
        # z_preds = []
        # for i in range(1, observations.shape[1]):
        #     stacked_inputs = torch.cat([obs_embeds[:, i-1: i] if i == 1 else z_state, 
        #                                 action_embeds[:, i-1: i], 
        #                                 population_embeds[:, i-1: i],
        #                                 time_embeds[:, i-1: i],
        #                                 high_dim_embed[:, i-1: i]], -1)  # 添加时间编码
        #     z_state, rnn_hidden_state = self.DynamicModel(stacked_inputs, rnn_hidden_state)
        #     z_preds.append(z_state)
        rnn_hidden_state = None
        z_preds = []
        
        # 预先处理 mask，确保形状匹配 (Batch, Seq_Len, 1)
        # 假设 mask 原状是 (Batch, Seq_Len)
        mask_expanded = mask.unsqueeze(-1)

        for i in range(1, observations.shape[1]):
            # 1. 获取上一步的输入源
            # -----------------------------------------------------------
            # 真实观测的 Embedding (Ground Truth)
            gt_input = obs_embeds[:, i-1: i]
            
            # 模型上一步预测的 State (Prediction)
            # 注意：第一步没有 z_state，通常第一步必须用真实值或初始 token
            if i == 1:
                current_latent_input = gt_input
            else:
                # 核心逻辑：稀疏 Teacher Forcing
                # 获取上一步的 mask (Batch, 1, 1)
                step_mask = mask_expanded[:, i-1: i] 
                random_mask = (torch.rand_like(step_mask) < prob).float()
                final_use_gt_mask = step_mask * random_mask
                # 如果 mask=1，使用 gt_input (强制校正)
                # 如果 mask=0，使用 z_state (自回归)
                # 这是一个可微的操作，不会打断梯度回传（对于 z_state 部分）
                # current_latent_input = step_mask * gt_input + (1 - step_mask) * z_state
                current_latent_input = final_use_gt_mask * gt_input + (1 - final_use_gt_mask) * z_state

            # -----------------------------------------------------------

            # 2. 拼接其他条件 (Action, Population, Time, etc.)
            stacked_inputs = torch.cat([
                current_latent_input, 
                action_embeds[:, i-1: i], 
                population_embeds[:, i-1: i],
                time_embeds[:, i-1: i],
                high_dim_embed[:, i-1: i]
            ], -1) 

            # 3. 动力学模型推演
            z_state, rnn_hidden_state = self.DynamicModel(stacked_inputs, rnn_hidden_state)
            z_preds.append(z_state)            
        
        # 拼接 RNN 输出
        z_preds = torch.cat(z_preds, 1)
        # 解码预测值
        obs_preds = self.ObsDecoder(z_preds)
        # 确保输出非负（PK浓度不能为负）
        obs_preds = torch.clamp(obs_preds, min=0.0)

        # --- Loss 计算 (保持不变) ---
        if mask is not None:
            mask_for_loss = mask[:, 1:]
        else:
            mask_for_loss = None
        
        reconstruction_loss = self._obs_loss(obs_preds, observations[:, 1:], mask=mask_for_loss) * self._loss_scale["reconstruction"]
        consistency_loss = self._obs_loss(z_preds, obs_embeds[:, 1:], mask=mask_for_loss) * self._loss_scale["consistency"] 
        obs_loss = reconstruction_loss + consistency_loss
        # seg_time_h_slice = seg_time_h[:, self.warmup_len:] # 对应的实际时间点
        # auc_true_seg = self.get_auc(observations[:, 1:], time_h[:, 1:])
        # auc_pred_seg = self.get_auc(obs_preds, time_h[:, 1:])
        # auc_loss_origin = nn.functional.mse_loss(auc_pred_seg, auc_true_seg)
        # auc_loss = auc_loss_origin * self._loss_scale["auc"]
        # C. Segment Cmax Loss (近似)
        # 只在当前片段包含峰值时有效，否则就是优化片段最大值
        cmax_true_seg = self.get_cmax(observations[:, 1:])
        cmax_pred_seg = self.get_cmax(obs_preds)
        cmax_loss_origin = nn.functional.mse_loss(cmax_pred_seg, cmax_true_seg)
        cmax_loss = cmax_loss_origin * self.cmax_scale
        # D. Segment Cmin Loss (近似)
        # 只在当前片段包含峰值时有效，否则就是优化片段最大值
        cmin_true_seg = self.get_cmin(observations[:, 1:])
        cmin_pred_seg = self.get_cmin(obs_preds)
        cmin_loss_origin = nn.functional.mse_loss(cmin_pred_seg, cmin_true_seg)
        cmin_loss = cmin_loss_origin * self.cmin_scale


        # 正则化loss也使用自适应权重
        state_regularization_loss = torch.mean(z_preds ** 2) * 0.01 * self._loss_scale["L2"]
        # ==========================================================================
        # 4. 汇总 Loss
        # ==========================================================================
        model_loss = 0
        if self._update_obs:
            model_loss += obs_loss
        
        # 加上片段回放的 Loss
        model_loss += state_regularization_loss
        # model_loss += auc_loss 
        model_loss += cmax_loss
        model_loss += cmin_loss
        self.model_optimizer.zero_grad()
        model_loss.backward()
    # === 修复 2: 梯度检查与跳过 ===
        # 检查梯度是否含有 NaN，如果有，跳过这一步更新，避免污染参数
        has_nan_grad = False
        for param in get_parameters(self.update_list):
            if param.grad is not None:
                if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                    has_nan_grad = True
                    break
        
        if not has_nan_grad:
            torch.nn.utils.clip_grad_norm_(get_parameters(self.update_list), self._grad_clip_norm)
            self.model_optimizer.step()
            self.scheduler.step()
        else:
            print(f"Warning: NaN gradients detected at epoch {self.current_epoch}. Skipping step.")
        # ==============================
        # torch.nn.utils.clip_grad_norm_(get_parameters(self.update_list), self._grad_clip_norm)
        # self.model_optimizer.step()
        
        # self.scheduler.step()
        print(f"learning rate: {self.model_optimizer.param_groups[0]['lr']}")

        train_metrics['train/model_loss'] = model_loss.item()
        train_metrics['train/obs_loss'] = obs_loss.item()
        train_metrics['train/reconstruction_loss'] = reconstruction_loss.item()
        train_metrics['train/consistency_loss'] = consistency_loss.item()
        train_metrics['train/state_regularization_loss'] = state_regularization_loss.item()
        # train_metrics['train/auc_loss'] = auc_loss.item()
        train_metrics['train/cmax_loss'] = cmax_loss.item()
        train_metrics['train/cmin_loss'] = cmin_loss.item()    
        # train_metrics['train/auc_loss_origin'] = auc_loss_origin.item()
        train_metrics['train/cmax_loss_origin'] = cmax_loss_origin.item()
        train_metrics['train/cmin_loss_origin'] = cmin_loss_origin.item()            

        return train_metrics, obs_preds.detach()

    def _obs_loss(self, obs_pred, obs, mask=None):
        """
        计算观测损失，支持mask过滤padding部分
        
        参数:
            obs_pred: (B, T, obs_dim) 预测值
            obs: (B, T, obs_dim) 真实值
            mask: (B, T) 或 (B, T, 1) 掩码，1表示有效数据，0表示padding
        """
        if mask is not None:
            # 确保mask形状正确
            if mask.ndim == 2:
                # (B, T) -> (B, T, 1)
                mask = mask.unsqueeze(-1)
            # 扩展到obs的维度
            if mask.shape[-1] != obs.shape[-1]:
                mask = mask.expand_as(obs)
            # 计算masked loss
            squared_error = (obs_pred - obs) ** 2
            masked_error = squared_error * mask
            # 只对有效数据求平均
            valid_count = mask.sum().clamp(min=1e-8)
            obs_loss = torch.nan_to_num(masked_error, nan=0.0).sum() / valid_count
        else:
            obs_loss = torch.nan_to_num((obs_pred - obs) ** 2, nan=0.0).mean()
        return obs_loss

    def train(self):
        for model in self.world_list:
            model.train()
    
    def eval(self):
        for model in self.world_list:
            model.eval()

    @torch.no_grad()
    def eval_batch(self, observations, actions, populations, timesteps, time_h=None, mask=None):
        """
        评估batch，支持mask过滤padding部分
        
        参数:
            observations: (B, T, obs_dim) 观测值
            actions: (B, T, action_dim) 动作
            populations: (B, T, pop_dim) 人群特征
            timesteps: (B, T) 时间步
            time_h: (B, T) 实际时间点
            mask: (B, T) 掩码，1表示有效数据，0表示padding
        """
        obs_preds = self.rollout_batch(observations, actions, populations, timesteps, time_h)
        
        # 如果提供了mask，需要对应到observations[:, 1:]（因为obs_preds是T-1长度）
        if mask is not None:
            mask_for_loss = mask[:, 1:]  # (B, T-1)
        else:
            mask_for_loss = None
        
        rollout_loss = self._obs_loss(obs_preds, observations[:, 1:], mask=mask_for_loss)
        
        pred_full = torch.cat([observations[:, :1], obs_preds], dim=1)  # (B, T, 1)
        
        # 对于cmax计算，如果有mask，只考虑有效数据
        if mask is not None:
            # 使用mask过滤observations和pred_full
            mask_expanded = mask.unsqueeze(-1)  # (B, T, 1)
            obs_masked = observations * mask_expanded
            pred_masked = pred_full * mask_expanded
            cmax_true = self.get_cmax(obs_masked)        # (B,)
            cmax_pred = self.get_cmax(pred_masked)       # (B,)
        else:
            cmax_true = self.get_cmax(observations)        # (B,)
            cmax_pred = self.get_cmax(pred_full)           # (B,)
        
        cmax_loss = nn.functional.mse_loss(cmax_pred, cmax_true)

        metrics = {
            "rollout_loss": rollout_loss.item(),
            "cmax_loss": cmax_loss.item()
        }
        
        return metrics
        
    @torch.no_grad()
    def rollout_batch(self, observations, actions, populations, timesteps, time_h=None, rollout_mode="all"):
        """ 
        Rollout with time-aware dynamics
        
        参数:
            observations: (batch_size, seq_len, obs_dim) 观测值
            actions: (batch_size, seq_len, action_dim) 动作序列
            populations: (batch_size, seq_len, pop_dim) 人群特征
            timesteps: (batch_size, seq_len) 时间步索引（可选）
            time_h: (batch_size, seq_len) 实际时间点，如果为None则假设等间隔
            rollout_mode: rollout模式（可选）
        """
        self.eval()
        observations = torch.nan_to_num(observations, nan=0.0)
        actions = torch.nan_to_num(actions, nan=0.0)
        populations = torch.nan_to_num(populations, nan=0.0)

        # 1. 拆分 Population 数据
        # 判断传入的 populations 维度是否超过了预训练的基础维度
        if populations.shape[-1] > self.base_pop_dim:
            # 切片操作：前 base_pop_dim 是基础特征，后面是高维特征
            base_pops = populations[:, :, :self.base_pop_dim]
            high_dim_feats = populations[:, :, self.base_pop_dim:]
            
            # 分别编码
            population_embeds = self.PopulationEncoder(base_pops)
            
            # 编码高维特征并广播（假设高维特征是静态的，这里已经是 seq_len 长度了）
            # 由于 HighDimEncoder 是 MLP，它会作用在每个时间步上 (Batch, T, Dim)
            high_dim_embed = self.HighDimEncoder(high_dim_feats)
        else:
            # 只有基础特征（Pretrain 模式）
            population_embeds = self.PopulationEncoder(populations)
            high_dim_embed = None         
        obs_embeds = self.ObsEncoder(observations)
        action_embeds = self.ActionEncoder(actions)
        # population_embeds = self.PopulationEncoder(populations)
        
        # 计算时间间隔
        if time_h is not None:
            delta_t = time_h[:, 1:] - time_h[:, :-1]  # (batch_size, seq_len-1)
            delta_t = delta_t.clamp(min=1e-6)
            # 扩展维度以适配 Linear 层: (B, T-1, 1)
            delta_t_full = delta_t.unsqueeze(-1)
        else:
            # 如果没有提供时间信息，假设等间隔（delta_t=1）
            # 注意：循环从 i=1 开始，只有 T-1 次迭代，所以需要 T-1 个时间嵌入
            delta_t_full = torch.ones(observations.shape[0], observations.shape[1] - 1, 1, 
                                     device=observations.device)
        
        time_embeds = self.TimeEncoder(delta_t_full)

        rnn_hidden_state = None
        z_preds = []
        for i in range(1, observations.shape[1]):
            stacked_inputs = torch.cat([obs_embeds[:, i-1: i] if i == 1 else z_state, 
                                        action_embeds[:, i-1: i], 
                                        population_embeds[:, i-1: i],
                                        time_embeds[:, i-1: i],
                                        high_dim_embed[:, i-1: i]], -1)  # 添加时间编码
            z_state, rnn_hidden_state = self.DynamicModel(stacked_inputs, rnn_hidden_state)
            z_preds.append(z_state)
            

        z_preds = torch.cat(z_preds, 1)
        obs_preds = self.ObsDecoder(z_preds)
        # 确保输出非负（PK浓度不能为负）
        obs_preds = torch.clamp(obs_preds, min=0.0)
    
        self.train()

        return obs_preds
    def load_finetune_weights(self, pretrain_path):
        """
        专门用于加载 PopPK 预训练权重。
        会自动处理 DynamicModel 输入层的维度不匹配问题（Zero-Padding）。
        """
        # 1. 加载 checkpoint 文件
        # 注意：根据你的 save_model 代码，这里加载出来的是一个包含多个子模型 state_dict 的字典
        # 结构如: {'DynamicModel': {...}, 'ObsEncoder': {...}}
        checkpoint = torch.load(pretrain_path, map_location=self.device)
        
        print(f"Loading pretrained weights from {pretrain_path}...")
        
        # 2. 遍历你定义的子模型列表 (world_name 和 world_list)
        # 你的类中 self.world_name = ['DynamicModel', 'ObsEncoder', ...]
        for name, model in zip(self.world_name, self.world_list):
            
            # 如果这个子模型在预训练文件中存在
            if name in checkpoint:
                print(f"Processing module: {name}...")
                pretrain_state_dict = checkpoint[name]
                
                # --- 特殊处理 DynamicModel (RNN) ---
                if name == 'DynamicModel':
                    model_state_dict = model.state_dict()
                    
                    # 遍历 DynamicModel 的每一个参数
                    for param_name, param in model_state_dict.items():
                        if param_name in pretrain_state_dict:
                            pre_param = pretrain_state_dict[param_name]
                            
                            # A. 维度完全匹配 -> 直接赋值
                            if param.shape == pre_param.shape:
                                param.data.copy_(pre_param)
                                
                            # B. 维度不匹配 (通常是 RNN 第一层的输入权重 weight_ih_l0)
                            # param.shape[1] 变大了 (因为加入了高维特征)
                            elif 'weight_ih' in param_name and param.shape[0] == pre_param.shape[0] and param.shape[1] > pre_param.shape[1]:
                                print(f"  -> Adapting {param_name}: {pre_param.shape} -> {param.shape}")
                                
                                # 1. 复制原有的权重 (前 N 列)
                                param.data[:, :pre_param.shape[1]].copy_(pre_param)
                                
                                # 2. 新增部分的权重设为 0 (Zero Initialization)
                                # 这样新特征在初始阶段不会影响模型输出
                                # param.data[:, pre_param.shape[1]:].zero_()
                                 # 2. 新增部分的权重使用随机初始化（而不是0）
                                # 使用 Xavier/Glorot 初始化，保持与原有权重相似的尺度
                                new_dim = param.shape[1] - pre_param.shape[1]
                                fan_in = param.shape[1]  # 输入维度
                                fan_out = param.shape[0]  # 输出维度
                                
                                # Xavier uniform initialization
                                bound = np.sqrt(6.0 / (fan_in + fan_out))
                                nn.init.uniform_(param.data[:, pre_param.shape[1]:], -bound, bound)
                                
                                print(f"    -> Initialized {new_dim} new input dimensions with Xavier uniform (bound={bound:.6f})")
                                print(f"    -> New weights stats: mean={param.data[:, pre_param.shape[1]:].mean().item():.6f}, "
                                      f"std={param.data[:, pre_param.shape[1]:].std().item():.6f}")
                               
                            else:
                                print(f"  -> Skipping {param_name} due to unhandled shape mismatch: {pre_param.shape} vs {param.shape}")
                        else:
                            # 预训练里没有这个参数 (极为罕见，除非架构改了)
                            pass
                            
                # --- 其他模型 (Encoder/Decoder) ---
                else:
                    # 对于非 RNN 部分，直接加载
                    # 比如 PopulationEncoder，如果预训练是 (5->Hidden)，Finetune 也是 (5->Hidden)
                    # 高维特征走的是新增的 HighDimEncoder，那个是新初始化的，这里不会覆盖
                    try:
                        model.load_state_dict(pretrain_state_dict, strict=True)
                    except RuntimeError as e:
                        # 容错：万一其他层也有维度变化，打印出来但不中断
                        print(f"  -> Warning: Could not strict load {name}, trying strict=False. Error: {e}")
                        model.load_state_dict(pretrain_state_dict, strict=False)
            
            elif name == 'HighDimEncoder':
                print(f"Skipping {name} (New module, initialized randomly)")
            else:
                print(f"Warning: {name} not found in checkpoint")
    # @torch.no_grad()
    # def predict_at_times(self, initial_obs, actions, populations, target_times, time_h_initial=None):
    #     """
    #     在指定时间点预测浓度值（支持非等间隔时间）
        
    #     这个方法允许模型在任意时间点进行预测，即使这些时间点不在训练序列中。
    #     这对于捕获给药后的峰值特别有用。
        
    #     参数:
    #         initial_obs: (batch_size, 1, obs_dim) 初始观测值
    #         actions: (batch_size, num_actions, action_dim) 动作序列
    #         populations: (batch_size, num_actions, pop_dim) 人群特征
    #         target_times: (batch_size, num_targets) 目标时间点
    #         time_h_initial: (batch_size,) 初始时间，如果为None则假设从0开始
        
    #     返回:
    #         predictions: (batch_size, num_targets, obs_dim) 在目标时间点的预测值
        
    #     示例:
    #         # 预测给药后1小时、2小时、4小时、8小时的浓度
    #         target_times = torch.tensor([[1.0, 2.0, 4.0, 8.0]])  # (1, 4)
    #         predictions = model.predict_at_times(initial_obs, actions, populations, target_times)
    #     """
    #     self.eval()
    #     batch_size = initial_obs.shape[0]
        
    #     if time_h_initial is None:
    #         time_h_initial = torch.zeros(batch_size, device=initial_obs.device)
        
    #     # 编码初始状态
    #     obs_embed = self.ObsEncoder(initial_obs)  # (batch_size, 1, modelstate_size)
    #     z_state = obs_embed[:, 0:1]  # (batch_size, 1, modelstate_size)
    #     h_state = None
        
    #     predictions = []
    #     current_time = time_h_initial.unsqueeze(-1)  # (batch_size, 1)
        
    #     # 对每个目标时间点进行预测
    #     for t_idx in range(target_times.shape[1]):
    #         target_time = target_times[:, t_idx:t_idx+1]  # (batch_size, 1)
    #         delta_t = target_time - current_time  # (batch_size, 1)
            
    #         # 获取对应的action和population（如果可用）
    #         if t_idx < actions.shape[1]:
    #             action_embed = self.ActionEncoder(actions[:, t_idx:t_idx+1])
    #             pop_embed = self.PopulationEncoder(populations[:, t_idx:t_idx+1])
    #         else:
    #             # 如果超出范围，使用最后一个
    #             action_embed = self.ActionEncoder(actions[:, -1:])
    #             pop_embed = self.PopulationEncoder(populations[:, -1:])
            
    #         # 编码时间间隔
    #         delta_t_expanded = delta_t.unsqueeze(-1)  # (batch_size, 1, 1)
    #         time_embed = self.TimeEncoder(delta_t_expanded)  # (batch_size, 1, modelstate_size)
            
    #         # 前向传播
    #         stacked_inputs = torch.cat([z_state, action_embed, pop_embed, time_embed], dim=-1)
    #         z_state, h_state = self.DynamicModel(stacked_inputs, h_state)
            
    #         # 解码预测值
    #         obs_pred = self.ObsDecoder(z_state)  # (batch_size, 1, obs_dim)
    #         predictions.append(obs_pred)
            
    #         current_time = target_time
        
    #     predictions = torch.cat(predictions, dim=1)  # (batch_size, num_targets, obs_dim)
    #     self.train()
        
    #     return predictions
        
    def save_model(self, iter, save_dir):
        save_dict = {
            'DynamicModel': self.DynamicModel.state_dict(),
            'ObsEncoder': self.ObsEncoder.state_dict(),
            'ObsDecoder': self.ObsDecoder.state_dict(),
            'ActionEncoder': self.ActionEncoder.state_dict(),
            'PopulationEncoder': self.PopulationEncoder.state_dict(),
            'TimeEncoder': self.TimeEncoder.state_dict()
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

