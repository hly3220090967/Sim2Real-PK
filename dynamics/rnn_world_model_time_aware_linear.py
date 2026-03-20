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


def masked_mse(pred, target, mask, eps=1e-8):
    """只在 mask==1 的位置计算 MSE；若全是0，返回0避免 NaN 扰动"""
    pred   = torch.nan_to_num(pred,   nan=0.0, posinf=0.0, neginf=0.0)
    target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
    mask   = torch.nan_to_num(mask,   nan=0.0, posinf=0.0, neginf=0.0)

    diff2 = (pred - target) ** 2
    num = (diff2 * mask).sum()
    den = mask.sum().clamp_min(eps)
    return num / den


class LinearMapper(nn.Module):
    """
    线性映射模型，用于将预训练模型的encoder特征映射到真实浓度值
    """
    def __init__(self, input_dim, output_dim, hidden_dim=256, num_layers=2, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        
        layers = []
        # 输入层
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        
        # 隐藏层
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
        
        # 输出层
        layers.append(nn.Linear(hidden_dim, output_dim))
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.model(x)


class RNNWorldModel_linear:
    """
    基于预训练模型的线性映射finetune模型
    输入：预训练模型的encoder输出特征 + 初始化的浓度预测值
    输出：真实浓度值
    """
    def __init__(self, args):
        # 添加时间编码维度：embed_size = obs + action + population + time
        time_embed_size = 16
        args.embed_size = args.modelstate_size * 3 + time_embed_size  # 增加时间编码维度
        
        # 初始化预训练模型的所有组件（用于特征提取）
        self.DynamicModel = RNNModel(args.embed_size, args.modelstate_size, **args.dynamic_model).to(args.device)
        self.ObsEncoder = DenseModel(args.modelstate_size, args.observation_dim, **args.obs_encoder).to(args.device)
        self.ObsDecoder = DenseModel(args.observation_dim, args.modelstate_size, **args.obs_decoder).to(args.device)
        self.ActionEncoder = DenseModel(args.modelstate_size, args.action_dim, **args.action_encoder).to(args.device)
        self.PopulationEncoder = DenseModel(args.modelstate_size, args.population_dim, **args.population_encoder).to(args.device)
        
        # 添加时间编码器：将时间间隔（delta_t）编码为time_embed_size维
        # 使用简单的MLP将标量时间间隔编码为向量
        self.TimeEncoder = nn.Sequential(
            nn.Linear(1, 64),               # 输入是 1 (delta_t)，扩展到 64
            nn.ReLU(),
            nn.Linear(64, time_embed_size) # 输出是 time_embed_size
        ).to(args.device)
        
        # 预训练模型列表（用于冻结参数）
        self.pretrain_list = [self.DynamicModel, self.ObsEncoder, self.ObsDecoder, self.ActionEncoder, self.PopulationEncoder, self.TimeEncoder]
        self.pretrain_name = ['DynamicModel', 'ObsEncoder', 'ObsDecoder', 'ActionEncoder', 'PopulationEncoder', 'TimeEncoder']
        
        # 创建线性映射模型
        # 输入维度：modelstate_size (RNN hidden state) + observation_dim (初始浓度预测)
        linear_input_dim = args.modelstate_size + args.observation_dim
        self.LinearMapper = LinearMapper(
            input_dim=linear_input_dim,
            output_dim=args.observation_dim,
            hidden_dim=getattr(args, 'linear_hidden_dim', 256),
            num_layers=getattr(args, 'linear_num_layers', 2),
            dropout=getattr(args, 'linear_dropout', 0.1)
        ).to(args.device)
        
        self.world_list = self.pretrain_list + [self.LinearMapper]
        self.world_name = self.pretrain_name + ['LinearMapper']
        
        self.device = args.device
        self._loss_scale = args.loss_scale
        self._grad_clip_norm = args.grad_clip_norm
        
        # 谷浓度和峰浓度loss的权重系数
        self._trough_loss_coef = getattr(args, 'trough_loss_coef', 1.0)
        self._cmax_loss_coef = getattr(args, 'cmax_loss_coef', 1.0)
        
        # 自适应加权损失配置
        self._adaptive_weight = getattr(args, 'adaptive_weight', True)  # 是否启用自适应加权
        self._weight_power = getattr(args, 'weight_power', 1.5)  # 权重幂次，越大对大值越敏感
        self._weight_min = getattr(args, 'weight_min', 0.1)  # 最小权重
        self._weight_max = getattr(args, 'weight_max', 10.0)  # 最大权重
        self._use_relative_error = getattr(args, 'use_relative_error', False)  # 是否使用相对误差
        
        # 只训练线性映射层和指定的组件
        # 将字符串列表转换为模型对象列表
        update_modules = [self.LinearMapper]
        pretrain_update_modules = []
        if args.update_list is not None:
            for k in args.update_list:
                module = self.__dict__[k]
                update_modules.append(module)
                if module in self.pretrain_list:
                    pretrain_update_modules.append(module)
        
        self.update_list = update_modules
        self.pretrain_update_list = pretrain_update_modules
        self.linear_only_list = [self.LinearMapper]
        
        # 分阶段训练配置
        self.staged_training = getattr(args, 'staged_training', True)  # 是否启用分阶段训练
        self.linear_only_epochs = getattr(args, 'linear_only_epochs', 0.5)  # 前50%的epoch只训练线性层
        self.pretrain_lr_ratio = getattr(args, 'pretrain_lr_ratio', 0.1)  # 预训练模型学习率是线性层的10%
        
        # 创建参数组：线性层和预训练模型使用不同的学习率
        param_groups = []
        # 线性层参数组
        param_groups.append({
            'params': get_parameters(self.linear_only_list),
            'lr': args.model_lr,
            'name': 'linear'
        })
        # 预训练模型参数组（如果存在）
        if len(pretrain_update_modules) > 0:
            param_groups.append({
                'params': get_parameters(pretrain_update_modules),
                'lr': args.model_lr * self.pretrain_lr_ratio,
                'name': 'pretrain'
            })
        
        self.model_optimizer = torch.optim.Adam(param_groups, lr=args.model_lr)
        
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(
            self.model_optimizer,
            gamma=0.998
        )
        
        # 记录总epoch数（会在train_batch中更新）
        self.total_epochs = getattr(args, 'train_epochs', 100)
        self.current_epoch = 0
        
        self.model_summary()
    
    def _torch_train(self, mode=True):
        for model in self.world_list:
            model.train(mode)
    
    def model_summary(self):
        total_param = 0
        print('-' * 50)
        for name, model in zip(self.world_name, self.world_list):
            param_num = sum(p.numel() for p in model.parameters())
            total_param += param_num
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
            dt = t[:, 1:] - t[:, :-1]
            dt = torch.relu(dt)
            obs_avg = (obs[:, 1:] + obs[:, :-1]) / 2.0
            auc = torch.sum(obs_avg * dt.unsqueeze(-1), dim=1).mean()
        else:
            auc = (obs[:-1] + obs[:1]).mean() / 2
        return auc
      
    def get_tmax(self, obs):
        tmax = torch.argmax(obs, dim=1)
        return tmax
    
    def get_cmax(self, obs):
         obs = obs.squeeze(-1)
         cmax, _ = obs.max(dim=1)
         return cmax
     
    def get_cmin(self, obs):
         obs = obs.squeeze(-1)
         cmin, _ = obs.min(dim=1)
         return cmin
         
    def train_batch(self, observations, actions, populations, timesteps, time_h, mask, prob=0.):
        """
        训练线性映射模型
        1. 用预训练模型生成特征（encoder输出）
        2. 使用预训练模型初始化浓度预测
        3. 将特征+初始化预测输入线性映射层
        4. 与真实浓度进行1v1匹配训练
        """
        B, T = observations.shape[0], observations.shape[1]
        device = observations.device
        
        # 分阶段训练：根据当前epoch决定是否训练预训练模型
        if self.staged_training and len(self.pretrain_update_list) > 0:
            # 计算当前训练阶段
            linear_only_threshold = int(self.total_epochs * self.linear_only_epochs)
            train_pretrain = self.current_epoch >= linear_only_threshold
        else:
            train_pretrain = len(self.pretrain_update_list) > 0
        
        # 先冻结所有预训练模型参数
        for model in self.pretrain_list:
            for param in model.parameters():
                param.requires_grad = False
        
        # 解冻线性层（始终训练）
        for model in self.linear_only_list:
            for param in model.parameters():
                param.requires_grad = True
        
        # 根据训练阶段决定是否解冻预训练模型
        if train_pretrain:
            for model in self.pretrain_update_list:
                for param in model.parameters():
                    param.requires_grad = True
        
        # 清理输入
        observations_in = torch.nan_to_num(observations, 0.0).clamp_(-10, 10)
        actions_in = torch.nan_to_num(actions, 0.0).clamp_(-10, 10)
        populations_in = torch.nan_to_num(populations, 0.0).clamp_(-10, 10)
        
        # 获取mask
        obs_mask = mask.unsqueeze(-1)  # (B, T, 1)
        
        # 如果当前阶段需要训练预训练模型，需要保留梯度；否则可以禁用梯度以节省内存
        if train_pretrain:
            # 需要梯度：直接调用，不使用torch.no_grad()
            action_embeds = self.ActionEncoder(actions_in)
            population_embeds = self.PopulationEncoder(populations_in)
            
            # 通过DynamicModel生成状态序列
            rnn_hidden_state = None
            z_states = []
            for i in range(T):
                # 计算时间间隔（delta_t）
                if time_h is not None:
                    if i == 0:
                        # 第一个时间步，使用默认时间间隔（假设为1）
                        curr_dt = torch.ones(B, 1, 1, device=device, dtype=torch.float32)
                    else:
                        # 计算 time_h[i] - time_h[i-1]
                        curr_dt = time_h[:, i:i+1] - time_h[:, i-1:i]
                        curr_dt = curr_dt.float().unsqueeze(-1)
                        curr_dt = curr_dt.clamp(min=1e-6)  # 避免除零
                else:
                    # 如果没有提供时间信息，假设等间隔（delta_t=1）
                    curr_dt = torch.ones(B, 1, 1, device=device, dtype=torch.float32)
                
                # 编码时间间隔
                curr_time_embed = self.TimeEncoder(curr_dt)
                
                if i == 0:
                    # 第一个时间步使用初始值
                    obs_embed = self.ObsEncoder(observations_in[:, 0:1])
                    stacked_inputs = torch.cat([obs_embed, action_embeds[:, 0:1], population_embeds[:, 0:1], curr_time_embed], dim=-1)
                else:
                    stacked_inputs = torch.cat([z_states[-1], action_embeds[:, i:i+1], population_embeds[:, i:i+1], curr_time_embed], dim=-1)
                
                z_state, rnn_hidden_state = self.DynamicModel(stacked_inputs, rnn_hidden_state)
                z_states.append(z_state)
            
            z_states = torch.cat(z_states, dim=1)  # (B, T, modelstate_size)
            obs_preds_init = self.ObsDecoder(z_states)  # (B, T, observation_dim)
        else:
            # 不需要梯度：使用torch.no_grad()节省内存
            with torch.no_grad():
                action_embeds = self.ActionEncoder(actions_in)
                population_embeds = self.PopulationEncoder(populations_in)
                
                # 通过DynamicModel生成状态序列
                rnn_hidden_state = None
                z_states = []
                for i in range(T):
                    # 计算时间间隔（delta_t）
                    if time_h is not None:
                        if i == 0:
                            # 第一个时间步，使用默认时间间隔（假设为1）
                            curr_dt = torch.ones(B, 1, 1, device=device, dtype=torch.float32)
                        else:
                            # 计算 time_h[i] - time_h[i-1]
                            curr_dt = time_h[:, i:i+1] - time_h[:, i-1:i]
                            curr_dt = curr_dt.float().unsqueeze(-1)
                            curr_dt = curr_dt.clamp(min=1e-6)  # 避免除零
                    else:
                        # 如果没有提供时间信息，假设等间隔（delta_t=1）
                        curr_dt = torch.ones(B, 1, 1, device=device, dtype=torch.float32)
                    
                    # 编码时间间隔
                    curr_time_embed = self.TimeEncoder(curr_dt)
                    
                    if i == 0:
                        # 第一个时间步使用初始值
                        obs_embed = self.ObsEncoder(observations_in[:, 0:1])
                        stacked_inputs = torch.cat([obs_embed, action_embeds[:, 0:1], population_embeds[:, 0:1], curr_time_embed], dim=-1)
                    else:
                        stacked_inputs = torch.cat([z_states[-1], action_embeds[:, i:i+1], population_embeds[:, i:i+1], curr_time_embed], dim=-1)
                    
                    z_state, rnn_hidden_state = self.DynamicModel(stacked_inputs, rnn_hidden_state)
                    z_states.append(z_state)
                
                z_states = torch.cat(z_states, dim=1)  # (B, T, modelstate_size)
                obs_preds_init = self.ObsDecoder(z_states)  # (B, T, observation_dim)
        
        # 准备线性映射模型的输入：concatenate z_states 和 obs_preds_init
        linear_input = torch.cat([z_states, obs_preds_init], dim=-1)  # (B, T, modelstate_size + observation_dim)
        
        # 重塑为 (B*T, feature_dim) 以便进行逐点匹配
        linear_input_flat = linear_input.view(-1, linear_input.shape[-1])  # (B*T, feature_dim)
        
        # 通过线性映射层
        obs_preds = self.LinearMapper(linear_input_flat)  # (B*T, observation_dim)
        obs_preds = obs_preds.view(B, T, -1)  # (B, T, observation_dim)
        
        # 计算loss：只在有真实观测的位置计算
        target_obs = observations_in
        
        # 计算每点的loss
        if self._use_relative_error:
            # 使用相对误差（MAPE-like），对大值更敏感
            abs_error = torch.abs(obs_preds - target_obs)
            per_point_loss = (abs_error / (target_obs.abs() + 1e-6)) ** 2  # 相对误差的平方
        else:
            # 使用绝对误差
            per_point_loss = (obs_preds - target_obs) ** 2  # (B, T, observation_dim)
        
        # 在loss计算中应用mask
        mask_expanded = obs_mask.expand_as(per_point_loss)  # (B, T, observation_dim)
        
        # 自适应加权：根据真实值的大小动态调整权重
        if self._adaptive_weight:
            # 计算权重：基于真实值的绝对值，大值获得更高权重
            # 使用归一化的权重，避免极端值
            abs_target = target_obs.abs() + 1e-6  # 避免除零
            # 计算分位数，用于归一化
            valid_targets = abs_target[mask_expanded.bool()]
            if len(valid_targets) > 0:
                # 使用分位数归一化，使权重更稳定
                q25 = torch.quantile(valid_targets, 0.25)
                q75 = torch.quantile(valid_targets, 0.75)
                median = torch.quantile(valid_targets, 0.5)
                
                # 基于中位数的相对大小计算权重
                relative_size = (abs_target / (median + 1e-6)) ** self._weight_power
                # 归一化到 [weight_min, weight_max] 范围
                # 使用sigmoid函数进行平滑归一化
                weights = torch.sigmoid((relative_size - 1.0) * 2) * (self._weight_max - self._weight_min) + self._weight_min
            else:
                weights = torch.ones_like(abs_target)
            
            # 应用权重
            weighted_loss = per_point_loss * weights * mask_expanded
            reconstruction_loss = weighted_loss.sum() / mask_expanded.sum().clamp_min(1e-8)
        else:
            # 不使用自适应加权
            reconstruction_loss = (per_point_loss * mask_expanded).sum() / mask_expanded.sum().clamp_min(1e-8)
        
        reconstruction_loss = reconstruction_loss * self._loss_scale.get("reconstruction", 1.0)
        
        # ============ 计算谷浓度（Ctrough）loss ============
        # 识别谷浓度点：除了第一次给药之外的其他dose不为零的时间点
        # actions_in: (B, T, action_dim)
        dose_nonzero = (actions_in.abs() > 1e-6).any(dim=-1)  # (B, T)
        trough_mask = dose_nonzero.clone()
        trough_mask[:, 0] = False  # 排除第一个时间点（第一次给药）
        
        # 提取谷浓度值
        trough_loss = 0.0
        trough_count = 0
        if trough_mask.any():
            for b in range(B):
                trough_indices = torch.where(trough_mask[b])[0]
                if len(trough_indices) > 0:
                    # 对每个谷浓度点，提取对应的预测值和真实值
                    for t_idx in trough_indices:
                        if obs_mask[b, t_idx].any():  # 确保该位置有真实观测
                            pred_trough = obs_preds[b, t_idx]
                            true_trough = target_obs[b, t_idx]
                            valid_mask = obs_mask[b, t_idx]
                            
                            # 计算该谷浓度点的loss
                            trough_loss += ((pred_trough - true_trough) ** 2 * valid_mask).sum()
                            trough_count += valid_mask.sum()
        
        if trough_count > 0:
            trough_loss = trough_loss / trough_count
            trough_loss = trough_loss * self._trough_loss_coef
        
        # ============ 计算峰浓度（Cmax）loss ============
        # 对每个batch样本，找到整条轨迹的最大浓度值
        cmax_loss = 0.0
        cmax_count = 0
        
        for b in range(B):
            # 找到该样本有效观测的位置
            valid_positions = obs_mask[b].any(dim=-1)  # (T,)
            if valid_positions.any():
                # 对每个observation维度分别计算Cmax
                for obs_dim in range(obs_preds.shape[-1]):
                    obs_dim_mask = obs_mask[b, :, obs_dim].bool()  # (T,)
                    if obs_dim_mask.any():
                        # 提取有效位置的预测值和真实值
                        valid_pred = obs_preds[b, obs_dim_mask, obs_dim]
                        valid_true = target_obs[b, obs_dim_mask, obs_dim]
                        
                        # 计算该维度的Cmax
                        pred_cmax = valid_pred.max()
                        true_cmax = valid_true.max()
                        
                        # 计算Cmax的loss，使用相对误差对大值更敏感
                        if self._use_relative_error:
                            cmax_error = torch.abs(pred_cmax - true_cmax) / (true_cmax.abs() + 1e-6)
                            cmax_loss += cmax_error ** 2
                        else:
                            cmax_loss += (pred_cmax - true_cmax) ** 2
                        
                        # 如果真实Cmax很大，给予额外权重
                        if self._adaptive_weight and true_cmax.abs() > 0:
                            # 计算权重（基于真实Cmax的大小）
                            cmax_weight = min(self._weight_max, max(self._weight_min, 
                                (true_cmax.abs() / (torch.quantile(valid_true.abs(), 0.5) + 1e-6)) ** self._weight_power))
                            cmax_loss = cmax_loss * cmax_weight if not isinstance(cmax_loss, float) else cmax_loss
                        
                        cmax_count += 1
        
        if cmax_count > 0:
            cmax_loss = cmax_loss / cmax_count
            cmax_loss = cmax_loss * self._cmax_loss_coef
        
        # ============ 极端值损失：鼓励模型学习分布边缘的数据 ============
        extreme_loss = 0.0
        extreme_count = 0
        if self._adaptive_weight:
            # 识别极端值：高于75分位数或低于25分位数的值
            for b in range(B):
                valid_positions = obs_mask[b].any(dim=-1)  # (T,)
                if valid_positions.any():
                    for obs_dim in range(obs_preds.shape[-1]):
                        obs_dim_mask = obs_mask[b, :, obs_dim].bool()  # (T,)
                        if obs_dim_mask.any():
                            valid_pred = obs_preds[b, obs_dim_mask, obs_dim]
                            valid_true = target_obs[b, obs_dim_mask, obs_dim]
                            
                            # 计算分位数
                            q25 = torch.quantile(valid_true, 0.25)
                            q75 = torch.quantile(valid_true, 0.75)
                            
                            # 识别极端值（高于q75或低于q25）
                            extreme_mask = (valid_true > q75) | (valid_true < q25)
                            if extreme_mask.any():
                                extreme_pred = valid_pred[extreme_mask]
                                extreme_true = valid_true[extreme_mask]
                                
                                # 对极端值使用更高的权重
                                extreme_error = (extreme_pred - extreme_true) ** 2
                                extreme_loss += extreme_error.sum() * 2.0  # 给予2倍权重
                                extreme_count += extreme_mask.sum()
        
        if extreme_count > 0:
            extreme_loss = extreme_loss / extreme_count
        else:
            extreme_loss = torch.tensor(0.0, device=obs_preds.device)
        
        # 可选：添加平滑正则化
        smooth_loss = 0.0
        if T > 1:
            # 计算相邻时间步之间的差异
            diff = obs_preds[:, 1:, :] - obs_preds[:, :-1, :]
            smooth_loss = (diff ** 2).mean() * getattr(self, '_smooth_coef', 0.01)
        
        # 总loss = 重建loss + 谷浓度loss + 峰浓度loss + 极端值loss + 平滑loss
        model_loss = reconstruction_loss + trough_loss + cmax_loss + extreme_loss + smooth_loss
        
        # 反向传播
        self.model_optimizer.zero_grad()
        model_loss.backward()
        
        # 根据训练阶段决定更新哪些参数
        if train_pretrain:
            # 更新所有参数（线性层 + 预训练模型）
            torch.nn.utils.clip_grad_norm_(get_parameters(self.update_list), self._grad_clip_norm)
        else:
            # 只更新线性层参数
            torch.nn.utils.clip_grad_norm_(get_parameters(self.linear_only_list), self._grad_clip_norm)
            # 清零预训练模型的梯度（如果存在）
            for model in self.pretrain_update_list:
                for param in model.parameters():
                    if param.grad is not None:
                        param.grad.zero_()
        
        self.model_optimizer.step()
        self.scheduler.step()
        
        train_metrics = {
            'train/model_loss': model_loss.item(),
            'train/reconstruction_loss': reconstruction_loss.item(),
            'train/trough_loss': trough_loss.item() if isinstance(trough_loss, torch.Tensor) else trough_loss,
            'train/cmax_loss': cmax_loss.item() if isinstance(cmax_loss, torch.Tensor) else cmax_loss,
            'train/extreme_loss': extreme_loss.item() if isinstance(extreme_loss, torch.Tensor) else extreme_loss,
            'train/smooth_loss': smooth_loss.item() if isinstance(smooth_loss, torch.Tensor) else smooth_loss,
            'train/mask_ratio': mask.mean().item(),
            'train/trough_points_count': trough_count if isinstance(trough_count, int) else trough_count.item(),
            'train/cmax_count': cmax_count,
            'train/extreme_count': int(extreme_count) if isinstance(extreme_count, (int, torch.Tensor)) else 0,
        }
        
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
            obs_pred_masked = obs_pred * mask
            #忽略obs中的nan值，nan值不参与计算
            obs_masked = torch.nan_to_num(obs * mask, nan=0.0)
            squared_error = (obs_pred_masked - obs_masked) ** 2
            # 只对有效数据求平均
            valid_count = obs_masked.sum().clamp(min=1e-8)
            obs_loss = squared_error.sum() / valid_count
        else:
            obs_loss = ((obs_pred - obs) ** 2).mean()
        return obs_loss
    
    def set_epoch(self, epoch, total_epochs=None):
        """设置当前epoch，用于分阶段训练"""
        self.current_epoch = epoch
        if total_epochs is not None:
            self.total_epochs = total_epochs
    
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
        """生成rollout预测"""
        self.eval()
        
        B, T = observations.shape[0], observations.shape[1]
        
        # 清理输入
        observations_in = torch.nan_to_num(observations, 0.0).clamp_(-10, 10)
        actions_in = torch.nan_to_num(actions, 0.0).clamp_(-10, 10)
        populations_in = torch.nan_to_num(populations, 0.0).clamp_(-10, 10)

        
        # 使用预训练模型编码
        obs_embeds = self.ObsEncoder(observations_in)
        action_embeds = self.ActionEncoder(actions_in)
        population_embeds = self.PopulationEncoder(populations_in)
        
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
        # 通过DynamicModel生成状态序列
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
        obs_preds_init = self.ObsDecoder(z_preds)
        
        # 线性映射
        linear_input = torch.cat([z_preds, obs_preds_init], dim=-1)
        linear_input_flat = linear_input.view(-1, linear_input.shape[-1])
        obs_preds = self.LinearMapper(linear_input_flat)
        obs_preds = obs_preds.view(B, T-1, -1)
        
        self.train()
        return obs_preds
    
    def save_model(self, iter, save_dir):
        save_dict = {
            'DynamicModel': self.DynamicModel.state_dict(),
            'ObsEncoder': self.ObsEncoder.state_dict(),
            'ObsDecoder': self.ObsDecoder.state_dict(),
            'ActionEncoder': self.ActionEncoder.state_dict(),
            'PopulationEncoder': self.PopulationEncoder.state_dict(),
            'TimeEncoder': self.TimeEncoder.state_dict(),
            'LinearMapper': self.LinearMapper.state_dict()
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

