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


class RNNWorldModelTimeAware():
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
        time_embed_size = 16
        args.embed_size = args.modelstate_size * 3 + time_embed_size   # 增加时间编码维度
        
        self.DynamicModel = RNNModel(args.embed_size, args.modelstate_size, **args.dynamic_model).to(args.device)
        
        self.ObsEncoder = DenseModel(args.modelstate_size, args.observation_dim, **args.obs_encoder).to(args.device)
        self.ObsDecoder = DenseModel(args.observation_dim, args.modelstate_size, **args.obs_decoder).to(args.device)
        self.ActionEncoder = DenseModel(args.modelstate_size, args.action_dim, **args.action_encoder).to(args.device)
        self.PopulationEncoder = DenseModel(args.modelstate_size, args.population_dim, **args.population_encoder).to(args.device)
        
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
        self._grad_clip_norm = args.grad_clip_norm
        
        self._loss_scale = args.loss_scale
        self._update_obs = args.update_obs
        
        # 梯度累积和混合精度训练设置
        self._gradient_accumulation_steps = getattr(args, 'gradient_accumulation_steps', 1)
        self._use_amp = getattr(args, 'use_amp', True)  # 混合精度训练
        self._accumulation_counter = 0
        
        self.update_list = []
        if args.update_list is not None:
            for k in args.update_list:
                self.update_list.append(self.__dict__[k])
        else:
            if self._update_obs:
                self.update_list.extend([self.DynamicModel, self.ObsEncoder, self.ObsDecoder, self.ActionEncoder, self.PopulationEncoder, self.TimeEncoder])
        self.model_optimizer = torch.optim.Adam(get_parameters(self.update_list), lr=args.model_lr)
        
        # self.scheduler = torch.optim.lr_scheduler.StepLR(self.model_optimizer, step_size=100, gamma=0.9)
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(
            self.model_optimizer,
            gamma=0.998
        )
        self.action_scale = 1
        self.segment_len = args.segment_len   # 每次只训练 64 步的自由回放 (可根据显存调整：32~128)
        self.warmup_len = args.warmup_len    # 预热长度，用于通过真实数据建立正确的 Hidden State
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
    
    def get_auc(self, obs, t=None):
        #print(obs.shape)
        #print(obs[0, :]) # (batch_size, n_timepoints, 1)
        #print(t[0, :]) #(batch_size, n_timepoints)
        if t is not None:
            obs_reshaped = obs.squeeze(-1)
            auc = torch.trapz(obs_reshaped, t, dim=1).mean()
            #dt = t[:, 1:] - t[:, :-1]
            #obs_avg = (obs[:, 1:, :] + obs[:, :-1, :]) / 2
            #dt_expanded = dt.unsqueeze(-1)
            #auc = torch.sum(obs_avg * dt_expanded, dim=(1, 2))
        else:
            auc = (obs[:-1] + obs[:1]).mean() / 2
        print(f"auc: {auc}")
        return auc
      
    def get_tmax(self, obs):
        tmax = torch.argmax(obs, dim=1)
        return tmax
    
    def get_cmax(self, obs):
         obs = obs.squeeze(-1)
         cmax, _ = obs.max(dim=1)
         return cmax

    def train_batch(self, observations, actions, populations, timesteps, time_h, mask=None, prob=0.):
        # assert self._update_obs
        
        # train_metrics = {}
        batch_size, seq_len, _ = observations.shape
        
        # # 混合精度上下文
        # # 注意：如果你使用的是 PyTorch旧版本，可能需要用 torch.cuda.amp.autocast
        # amp_ctx = torch.amp.autocast("cuda") if self._use_amp else(torch.cuda.amp.autocast() if hasattr(torch.cuda, 'amp') else torch.no_grad()) 
        # # 为了兼容性，如果不需要 no_grad 这里可以用一个空的 context manager，但在训练中通常都有 amp 或直接运行
        # # 这里简化处理，直接复用你原本的逻辑结构

        # with (torch.amp.autocast("cuda") if self._use_amp else torch.enable_grad()):
        #     # 1. ObsEncoder 必须先算，因为后面 consistency_loss 需要用到全序列的 embedding
        #     # 这是唯一保留的全序列预计算，用于计算 consistency loss
        #     obs_embeds = self.ObsEncoder(observations)
            
        #     rnn_hidden_state = None
        #     z_preds = []
            
        #     # --- 优化点：在循环内逐步计算 Embedding，节省显存 ---
        #     for i in range(1, seq_len):
        #         # A. 准备当前步的切片 (Batch, 1, Dim)
        #         curr_action = actions[:, i-1: i]
        #         curr_pop = populations[:, i-1: i]
                
        #         # B. 实时编码 Action 和 Population
        #         curr_action_embed = self.ActionEncoder(curr_action)
        #         curr_pop_embed = self.PopulationEncoder(curr_pop)
                
        #         # C. 实时计算并编码 Time (Delta t)
        #         # 计算 time_h[i] - time_h[i-1]
        #         curr_dt = time_h[:, i: i+1] - time_h[:, i-1: i]
        #         # 确保维度正确 (Batch, 1, 1)
        #         curr_dt = curr_dt.float()
        #         curr_dt = curr_dt.unsqueeze(-1) 
        #         curr_time_embed = self.TimeEncoder(curr_dt)
                
        #         # D. 决定当前步的输入 (Scheduled Sampling)
        #         use_ground_truth = (np.random.random() > prob) or (i == 1)
        #         curr_obs_input = obs_embeds[:, i-1: i] if use_ground_truth else z_state
                
        #         # E. 拼接输入
        #         stacked_inputs = torch.cat([
        #             curr_obs_input,
        #             curr_action_embed,
        #             curr_pop_embed,
        #             curr_time_embed
        #         ], dim=-1)
                
        #         # F. RNN 前向
        #         z_state, rnn_hidden_state = self.DynamicModel(stacked_inputs, rnn_hidden_state)
        #         z_preds.append(z_state)
            
        #     # 拼接 RNN 输出
        #     z_preds = torch.cat(z_preds, 1)
        #     # 解码预测值
        #     obs_preds = self.ObsDecoder(z_preds)

        # # --- Loss 计算 (保持不变) ---
        # if mask is not None:
        #     mask_for_loss = mask[:, 1:]
        # else:
        #     mask_for_loss = None
        
        # reconstruction_loss = self._obs_loss(obs_preds, observations[:, 1:], mask=mask_for_loss) * self._loss_scale["reconstruction"]
        # consistency_loss = self._obs_loss(z_preds, obs_embeds[:, 1:], mask=mask_for_loss) * self._loss_scale["consistency"] 
        # obs_loss = reconstruction_loss + consistency_loss

        assert self._update_obs
        
        train_metrics = {}
        
        obs_embeds = self.ObsEncoder(observations)
        action_embeds = self.ActionEncoder(actions)*self.action_scale
        population_embeds = self.PopulationEncoder(populations)
        # 计算时间间隔 delta_t = time_h[:, i] - time_h[:, i-1]
        # time_h shape: (batch_size, seq_len)
        delta_t = time_h[:, 1:] - time_h[:, :-1]  # (batch_size, seq_len-1)
        # 在第一个时间步，delta_t为0或使用初始值
        # delta_t_first = torch.zeros_like(time_h[:, :1])  # (batch_size, 1)
        # delta_t_full = torch.cat([delta_t_first, delta_t], dim=1)  # (batch_size, seq_len)
        # # 添加维度以匹配编码器输入: (batch_size, seq_len, 1)
        # delta_t_full = delta_t_full.unsqueeze(-1)
        delta_t = delta_t.clamp(min=1e-6)

        
        # 扩展维度以适配 Linear 层: (B, T-1, 1)
        delta_t_input = delta_t.unsqueeze(-1)
        # 编码时间间隔
        time_embeds = self.TimeEncoder(delta_t_input)  # (batch_size, seq_len, modelstate_size)

        rnn_hidden_state = None
        z_preds = []
        for i in range(1, observations.shape[1]):
            stacked_inputs = torch.cat([obs_embeds[:, i-1: i] if ((np.random.random() > prob) or (i==1)) else z_state, 
                                        action_embeds[:, i-1: i], 
                                        population_embeds[:, i-1: i],
                                        time_embeds[:, i-1: i]], -1)
            z_state, rnn_hidden_state = self.DynamicModel(stacked_inputs, rnn_hidden_state)
            z_preds.append(z_state)
            
            
        z_preds = torch.cat(z_preds, 1)
        obs_preds = self.ObsDecoder(z_preds)
        

        # ven loss
        reconstruction_loss = self._obs_loss(obs_preds, observations[:, 1:]) * self._loss_scale["reconstruction"]
        consistency_loss = self._obs_loss(z_preds, obs_embeds[:, 1:]) * self._loss_scale["consistency"] 
        obs_loss = reconstruction_loss + consistency_loss
        
        # # ==========================================================================
        # # 3. 优化的分段 Free Rollout (彻底解决 OOM，同时保留长期预测能力)
        # # ==========================================================================
        
        # # 设定回放参数
        # total_need = self.segment_len + self.warmup_len
        
        # rollout_loss = torch.tensor(0.0, device=self.device)
        # cmax_loss = torch.tensor(0.0, device=self.device)
        # auc_loss = torch.tensor(0.0, device=self.device)
        
        # # 只有当序列长度足够长时才进行 Segment Rollout
        # if seq_len > total_need:
        #     # 1. 随机选择起点
        #     # 范围: [0, seq_len - total_need]
        #     max_start_idx = seq_len - total_need
        #     t_start = np.random.randint(0, max_start_idx + 1)
        #     t_free_start = t_start + self.warmup_len
        #     t_end = t_start + total_need
            
        #     # 2. 截取片段数据
        #     # 注意：obs_embeds 已经在外面算好了，直接切片用，省显存
        #     seg_obs_embeds = obs_embeds[:, t_start:t_end]  
        #     seg_actions = actions[:, t_start:t_end]
        #     seg_pops = populations[:, t_start:t_end]
        #     # 时间差需要重新切片计算
        #     seg_time_h = time_h[:, t_start:t_end]
            
        #     # 3. 初始化状态
        #     # 我们从 t_start 开始，假设初始 hidden state 为 None (或者 0)
        #     # 通过 Warmup 阶段把状态“热”起来
        #     z_curr = seg_obs_embeds[:, 0:1] # 起点
        #     h_curr = None 
            
        #     pred_rollout_list = []
            
        #     # 4. 开始循环 (Warmup + Free Run)
        #     for k in range(1, total_need):
        #         # 当前在片段中的相对索引
        #         rel_idx = k 
        #         # 绝对索引 (用于获取 delta_t)
        #         abs_idx = t_start + k
                
        #         # 准备输入
        #         curr_action_embed = self.ActionEncoder(seg_actions[:, k-1:k])
        #         curr_pop_embed = self.PopulationEncoder(seg_pops[:, k-1:k])
                
        #         # 时间编码 (保持和前面一样的逻辑)
        #         curr_dt = (seg_time_h[:, k:k+1] - seg_time_h[:, k-1:k]).float().unsqueeze(-1)
        #         curr_time_embed = self.TimeEncoder(curr_dt)
                
        #         # === 关键逻辑：Warmup 还是 Free Run？ ===
        #         if k < self.warmup_len:
        #             # Warmup阶段: 使用真实观测值 (Teacher Forcing)
        #             # 目的是让 h_curr 快速收敛到真实状态
        #             curr_input_z = seg_obs_embeds[:, k-1:k]
        #         else:
        #             # Free Run阶段: 使用上一步的预测值 (Autoregressive)
        #             # 这里的 z_curr 是上一步 RNN 的输出
        #             curr_input_z = z_curr
                
        #         # 拼接
        #         inp_step = torch.cat([curr_input_z, curr_action_embed, curr_pop_embed, curr_time_embed], dim=-1)
                
        #         # RNN 前向
        #         z_curr, h_curr = self.DynamicModel(inp_step, h_curr)
                
        #         # 只收集 Free Run 阶段的预测结果用于算 Loss
        #         if k >= self.warmup_len:
        #             pred_rollout_list.append(z_curr)

        #     # 5. 整理预测结果
        #     z_rollout = torch.cat(pred_rollout_list, dim=1)  # (B, segment_len, H)
        #     obs_pred_rollout = self.ObsDecoder(z_rollout)    # (B, segment_len, Obs)
            
        #     # 6. 获取对应的真实值 (Ground Truth)
        #     # 注意索引：t_free_start 到 t_end
        #     obs_gt_segment = observations[:, t_free_start:t_end]
            
        #     # Mask 处理
        #     if mask is not None:
        #         mask_segment = mask[:, t_free_start:t_end]
        #     else:
        #         mask_segment = None

        #     # ==========================================
        #     # 计算 Segment 级别的 Loss
        #     # ==========================================
            
        #     # A. 轨迹重构 Loss (MSE) - 这是最重要的，让模型学会自己走路
        #     rollout_loss = self._obs_loss(obs_pred_rollout, obs_gt_segment, mask=mask_segment)
            
        #     # B. Segment AUC Loss (近似)
        #     # 计算这个片段内的 AUC 差异
        #     # 虽然不是全局 AUC，但优化局部 AUC 也能约束曲线形状
        #     seg_time_h_slice = seg_time_h[:, self.warmup_len:] # 对应的实际时间点
        #     auc_true_seg = self.get_auc(obs_gt_segment, seg_time_h_slice)
        #     auc_pred_seg = self.get_auc(obs_pred_rollout, seg_time_h_slice)
        #     auc_loss = ((auc_pred_seg - auc_true_seg) ** 2).mean() * self._loss_scale["auc"]

        #     # C. Segment Cmax Loss (近似)
        #     # 只在当前片段包含峰值时有效，否则就是优化片段最大值
        #     cmax_true_seg = self.get_cmax(obs_gt_segment)
        #     cmax_pred_seg = self.get_cmax(obs_pred_rollout)
        #     cmax_loss = nn.functional.mse_loss(cmax_pred_seg, cmax_true_seg) * self._loss_scale["cmax"]
                
        # else:
        #     # 如果序列太短（少于 warmup+segment），就跳过 rollout 训练，或者只做 Teacher Forcing
        #     pass
        z_state_free = obs_embeds[:, :1].detach()   # 起点用 t=0 的真值嵌入，并与主图割开
        h_free       = None
        z_roll_list  = []

        for i in range(1, observations.shape[1]):
            inp_free = torch.cat([z_state_free,
                                action_embeds[:, i-1:i],
                                population_embeds[:, i-1:i],
                                time_embeds[:, i-1:i]], dim=-1)

            z_state_free, h_free = self.DynamicModel(inp_free, h_free)
            z_roll_list.append(z_state_free)

        z_roll          = torch.cat(z_roll_list, 1)             # (B, T-1, H)
        obs_pred_roll   = self.ObsDecoder(z_roll)               # (B, T-1, 1)
        pred_full_roll  = torch.cat([observations[:, :1], obs_pred_roll], dim=1)  # (B, T, 1)        

        # # auc loss
        # auc = self.get_auc(observations, time_h)
        # auc_pred = self.get_auc(torch.cat([observations[:,0:1], obs_preds], dim=1), time_h)
        # auc_loss = ((auc_pred - auc) ** 2).mean() * self._loss_scale["auc"]

        # # cmax loss
        # tmax = self.get_tmax(observations)
        # cmax = torch.gather(observations.squeeze(), dim=1, index=tmax)
        # tmax_pred = self.get_tmax(obs_preds)
        # cmax_pred = torch.gather(obs_preds.squeeze(), dim=1, index=tmax_pred)
        # cmax_loss = self._obs_loss(cmax_pred, cmax) * self._loss_scale["cmax"]
        
        # ----------------------------------------------------------------------
        # 2.1 基于 roll‑out 计算全局指标（AUC / Cmax）
        # ----------------------------------------------------------------------
        auc_true = self.get_auc(observations,          time_h)  # 标准答案
        auc_pred = self.get_auc(pred_full_roll,        time_h)
        auc_loss = ((auc_pred - auc_true) ** 2).mean() * self._loss_scale["auc"]
        tmax = self.get_tmax(observations)
        cmax = torch.gather(observations.squeeze(), dim=1, index=tmax)
        tmax_pred = self.get_tmax(obs_pred_roll)
        cmax_pred = torch.gather(obs_pred_roll.squeeze(), dim=1, index=tmax_pred)
        cmax_loss = self._obs_loss(cmax_pred, cmax) * self._loss_scale["cmax"]
        # ==========================================================================
        # 4. 汇总 Loss
        # ==========================================================================
        model_loss = 0
        if self._update_obs:
            model_loss += obs_loss
        
        # 加上片段回放的 Loss
        model_loss += auc_loss 
        model_loss += cmax_loss
        
        self.model_optimizer.zero_grad()
        model_loss.backward()
        torch.nn.utils.clip_grad_norm_(get_parameters(self.world_list), self._grad_clip_norm)
        self.model_optimizer.step()
        
        self.scheduler.step()
        print(f"learning rate: {self.model_optimizer.param_groups[0]['lr']}")

        train_metrics['train/model_loss'] = model_loss.item()
        train_metrics['train/obs_loss'] = obs_loss.item()
        train_metrics['train/reconstruction_loss'] = reconstruction_loss.item()
        train_metrics['train/consistency_loss'] = consistency_loss.item()
        train_metrics['train/auc_loss'] = auc_loss.item()
        train_metrics['train/cmax_loss'] = cmax_loss.item()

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
            obs_loss = masked_error.sum() / valid_count
        else:
            obs_loss = ((obs_pred - obs) ** 2).mean()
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
        
        obs_embeds = self.ObsEncoder(observations)
        action_embeds = self.ActionEncoder(actions)*self.action_scale
        population_embeds = self.PopulationEncoder(populations)
        
        # 计算时间间隔
        if time_h is not None:
            delta_t = time_h[:, 1:] - time_h[:, :-1]  # (batch_size, seq_len-1)
            delta_t = delta_t.clamp(min=1e-6)
            
            # 扩展维度以适配 Linear 层: (B, T-1, 1)
            delta_t_full = delta_t.unsqueeze(-1)
        else:
            # 如果没有提供时间信息，假设等间隔（delta_t=1）
            delta_t_full = torch.ones(observations.shape[0], observations.shape[1], 1, 
                                     device=observations.device)
        
        time_embeds = self.TimeEncoder(delta_t_full)

        rnn_hidden_state = None
        z_preds = []
        for i in range(1, observations.shape[1]):
            stacked_inputs = torch.cat([obs_embeds[:, i-1: i] if i == 1 else z_state, 
                                        action_embeds[:, i-1: i], 
                                        population_embeds[:, i-1: i],
                                        time_embeds[:, i-1: i]], -1)  # 添加时间编码
            z_state, rnn_hidden_state = self.DynamicModel(stacked_inputs, rnn_hidden_state)
            z_preds.append(z_state)
            

        z_preds = torch.cat(z_preds, 1)
        obs_preds = self.ObsDecoder(z_preds)
    
        self.train()

        return obs_preds
    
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

