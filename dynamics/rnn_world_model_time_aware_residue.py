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


class RNNWorldModelTimeAwareResidue():
    """
    时间感知的RNN世界模型
    
    主要改进：
    1. 添加时间编码器（TimeEncoder）来处理时间间隔信息
    2. 支持非等间隔时间序列
    3. 可以在任意时间点进行预测，捕获给药后的峰值等关键时间点
    4. 保持向后兼容：如果不提供时间信息，默认等间隔行为
    """
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.base_pop_dim = getattr(args, 'base_pop_dim', args.population_dim)
        self.high_dim_size = args.population_dim - self.base_pop_dim
        
        # === 1. 基础模型部分 (Base Model) ===
        # 注意：这里我们不再修改 args.embed_size，保持与预训练模型一致的输入维度
        # embed_size = obs + action + base_pop + time
        time_embed_size = 16
        high_dim_embed_dim = 256
        
        # 基础 RNN 的输入维度只包含基础特征
        self.rnn_input_size = args.modelstate_size * 3 + time_embed_size
        
        self.DynamicModel = RNNModel(self.rnn_input_size, args.modelstate_size, **args.dynamic_model).to(args.device)
        self.ObsEncoder = DenseModel(args.modelstate_size, args.observation_dim, **args.obs_encoder).to(args.device)
        self.ObsDecoder = DenseModel(args.observation_dim, args.modelstate_size, **args.obs_decoder).to(args.device)
        self.ActionEncoder = DenseModel(args.modelstate_size, args.action_dim, **args.action_encoder).to(args.device)
        self.PopulationEncoder = DenseModel(args.modelstate_size, args.base_pop_dim, **args.population_encoder).to(args.device)
        
        self.TimeEncoder = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, time_embed_size)
        ).to(args.device)

        # === 2. 残差网络部分 (Residual Path) ===
        if self.high_dim_size > 0:
            # 专门处理高维特征的 Encoder
            self.HighDimEncoder = nn.Sequential(
                nn.Linear(self.high_dim_size, 64),
                nn.ReLU(),
                nn.Linear(64, high_dim_embed_dim)
            ).to(args.device)
            
            # === 核心修改：ResidualDecoder ===
            # 输入：RNN的状态(context) + 高维特征(patient) + 时间特征(interval)
            # 输出：观测值的修正量 (Delta Obs)
            # 为什么需要RNN状态？因为误差通常与当前浓度有关（例如：高浓度时清除得比预测快）
            residual_input_dim = args.modelstate_size + high_dim_embed_dim + time_embed_size
            
            self.ResidualDecoder = nn.Sequential(
                nn.Linear(residual_input_dim, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, args.observation_dim) # 输出维度与 Obs 相同
            ).to(args.device)
            
            # [Trick] 零初始化最后一层
            # 这样初始阶段 Residual 为 0，模型表现完全等于预训练模型，避免破坏已有的知识
            nn.init.zeros_(self.ResidualDecoder[-1].weight)
            nn.init.zeros_(self.ResidualDecoder[-1].bias)
            
        else:
            self.HighDimEncoder = None
            self.ResidualDecoder = None
            high_dim_embed_dim = 0
        
        # === 3. 优化器与参数管理 ===
        self.world_list = [self.DynamicModel, self.ObsEncoder, self.ObsDecoder, 
                          self.ActionEncoder, self.PopulationEncoder, self.TimeEncoder]
        self.world_name = ['DynamicModel', 'ObsEncoder', 'ObsDecoder', 
                          'ActionEncoder', 'PopulationEncoder', 'TimeEncoder']
        
        # 如果有残差网络，加入管理列表
        if self.HighDimEncoder is not None:
            self.world_list.extend([self.HighDimEncoder, self.ResidualDecoder])
            self.world_name.extend(['HighDimEncoder', 'ResidualDecoder'])

        self.device = args.device
        self.update_list = []
        if args.update_list is not None:
            for k in args.update_list:
                self.update_list.append(self.__dict__[k])
        else:
            if self._update_obs:
                self.update_list.extend()
        
        # 建议：Residual模式下，可以考虑调低 Base Model 的学习率，或者只训练 Residual 部分
        self.model_optimizer = torch.optim.Adam(get_parameters(self.update_list), lr=args.model_lr)
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.model_optimizer, gamma=0.998)
        
        # Loss Config
        self._loss_scale = args.loss_scale
        self.cmax_scale = args.cmax_scale
        self.cmin_scale = args.cmin_scale
        self._grad_clip_norm = args.grad_clip_norm
        self.segment_len = args.segment_len
        self.warmup_len = args.warmup_len
        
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
     
    def forward_residual(self, z_state, high_dim_embed, time_embed):
        """计算残差修正量"""
        if self.ResidualDecoder is None:
            return 0.0
        
        # 拼接：当前动力学状态 + 个体高维特征 + 时间特征
        # z_state: (B, 1, modelstate_size)
        # high_dim_embed: (B, 1, high_dim_dim)
        # time_embed: (B, 1, time_dim)
        residual_input = torch.cat([z_state, high_dim_embed, time_embed], dim=-1)
        delta = self.ResidualDecoder(residual_input)
        return delta     
    
    def train_batch(self, observations, actions, populations, timesteps, time_h, mask=None, prob=0.):
        self.train()
        
        # 数据预处理
        observations = torch.nan_to_num(observations, nan=0.0)
        actions = torch.nan_to_num(actions, nan=0.0)
        populations = torch.nan_to_num(populations, nan=0.0)
        
        # === Encoding ===
        obs_embeds = self.ObsEncoder(observations)
        action_embeds = self.ActionEncoder(actions)
        
        # 处理 Population
        if populations.shape[-1] > self.base_pop_dim:
            base_pops = populations[:, :, :self.base_pop_dim]
            high_dim_feats = populations[:, :, self.base_pop_dim:]
            
            population_embeds = self.PopulationEncoder(base_pops)
            # HighDim 独立编码，不输入 RNN，而是输入 ResidualDecoder
            high_dim_embed = self.HighDimEncoder(high_dim_feats)
        else:
            population_embeds = self.PopulationEncoder(populations)
            high_dim_embed = None

        # 处理 Time
        if time_h is not None:
            delta_t = time_h[:, 1:] - time_h[:, :-1]
            delta_t = delta_t.clamp(min=1e-6).unsqueeze(-1)
        else:
            delta_t = torch.ones(observations.shape[0], observations.shape[1] - 1, 1, device=self.device)
        
        time_embeds = self.TimeEncoder(delta_t)

        # === RNN Rollout (Base Model) ===
        rnn_hidden_state = None
        z_preds = []
        obs_preds_list = [] # 用于存储每一步的最终预测（Base + Residual）
        
        mask_expanded = mask.unsqueeze(-1) if mask is not None else None

        for i in range(1, observations.shape[1]):
            # 1. 获取输入 (Teacher Forcing 逻辑)
            gt_input = obs_embeds[:, i-1: i]
            
            if i == 1:
                current_latent_input = gt_input
            else:
                if mask_expanded is not None:
                    step_mask = mask_expanded[:, i-1: i]
                    random_mask = (torch.rand_like(step_mask) < prob).float()
                    final_use_gt_mask = step_mask * random_mask
                    current_latent_input = final_use_gt_mask * gt_input + (1 - final_use_gt_mask) * z_state
                else:
                    current_latent_input = z_state

            # 2. 拼接 RNN 输入 (注意：不包含 high_dim_embed)
            stacked_inputs = torch.cat([
                current_latent_input, 
                action_embeds[:, i-1: i], 
                population_embeds[:, i-1: i],
                time_embeds[:, i-1: i]
            ], -1) 

            # 3. Base Model 推演
            z_state, rnn_hidden_state = self.DynamicModel(stacked_inputs, rnn_hidden_state)
            z_preds.append(z_state)
            
            # 4. 解码 Base Prediction
            obs_pred_base = self.ObsDecoder(z_state)
            
            # 5. 计算 Residual 并叠加 (核心步骤)
            if high_dim_embed is not None:
                # 使用当前步的 z_state, 高维特征, 和时间特征来计算残差
                delta_obs = self.forward_residual(
                    z_state.detach(), # 这里的 detach 可选，如果不想让 Residual 的梯度影响 RNN，就加上
                    high_dim_embed[:, i-1: i], 
                    time_embeds[:, i-1: i]
                )
                obs_pred_final = obs_pred_base + delta_obs
            else:
                obs_pred_final = obs_pred_base
            
            obs_preds_list.append(obs_pred_final)

        # 拼接输出
        z_preds = torch.cat(z_preds, 1)
        obs_preds = torch.cat(obs_preds_list, 1)
        
        # 物理约束：浓度 >= 0
        obs_preds = torch.clamp(obs_preds, min=0.0)

        # === Loss Calculation (基本保持不变) ===
        if mask is not None:
            mask_for_loss = mask[:, 1:]
        else:
            mask_for_loss = None
            
        reconstruction_loss = self._obs_loss(obs_preds, observations[:, 1:], mask=mask_for_loss) * self._loss_scale["reconstruction"]
        
        # Consistency Loss 通常针对 z_state，这里用 obs_encoder 的输出作为 target
        consistency_loss = self._obs_loss(z_preds, obs_embeds[:, 1:], mask=mask_for_loss) * self._loss_scale["consistency"] 
        
        # Cmax/Cmin Loss
        cmax_true = self.get_cmax(observations[:, 1:])
        cmax_pred = self.get_cmax(obs_preds)
        cmax_loss = nn.functional.mse_loss(cmax_pred, cmax_true) * self.cmax_scale
        
        cmin_true = self.get_cmin(observations[:, 1:])
        cmin_pred = self.get_cmin(obs_preds)
        cmin_loss = nn.functional.mse_loss(cmin_pred, cmin_true) * self.cmin_scale
        
        state_reg_loss = torch.mean(z_preds ** 2) * 0.01 * self._loss_scale["L2"]
        
        # 汇总
        model_loss = reconstruction_loss + consistency_loss + state_reg_loss + cmax_loss + cmin_loss
        
        self.model_optimizer.zero_grad()
        model_loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(get_parameters(self.update_list), self._grad_clip_norm)
        self.model_optimizer.step()
        self.scheduler.step()
        
        metrics = {
            'train/model_loss': model_loss.item(),
            'train/reconstruction_loss': reconstruction_loss.item(),
            'train/cmax_loss': cmax_loss.item(),
            'train/cmin_loss': cmin_loss.item(),
            'train/state_regularization_loss': state_reg_loss.item(),
            'train/consistency_loss': consistency_loss.item()
        }
        return metrics, obs_preds.detach()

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
        obs_preds_list = []
        z_preds = []
        for i in range(1, observations.shape[1]):
            stacked_inputs = torch.cat([obs_embeds[:, i-1: i] if i == 1 else z_state, 
                                        action_embeds[:, i-1: i], 
                                        population_embeds[:, i-1: i],
                                        time_embeds[:, i-1: i]], -1)  # 添加时间编码
            z_state, rnn_hidden_state = self.DynamicModel(stacked_inputs, rnn_hidden_state)
            obs_pred_base = self.ObsDecoder(z_state)
            z_preds.append(z_state)
            
            # D. 计算并叠加残差 (Residual Correction)
            if high_dim_embed is not None:
                # 使用 forward_residual 辅助函数 (需确保类中有定义)
                # 或者直接写在这里：
                # delta = self.ResidualDecoder(torch.cat([z_state, high_dim_embed[:, i-1:i], time_embeds[:, i-1:i]], -1))
                delta_obs = self.forward_residual(
                    z_state, 
                    high_dim_embed[:, i-1: i], 
                    time_embeds[:, i-1: i]
                )
                obs_pred_final = obs_pred_base + delta_obs
            else:
                obs_pred_final = obs_pred_base
            obs_preds_list.append(obs_pred_final)
        # z_preds = torch.cat(z_preds, 1)
        # obs_preds = self.ObsDecoder(z_preds)
        # 确保输出非负（PK浓度不能为负）
        # obs_preds = torch.clamp(obs_preds, min=0.0)
        # 4. 拼接输出
        obs_preds = torch.cat(obs_preds_list, 1)
        
        # 5. 物理约束
        obs_preds = torch.clamp(obs_preds, min=0.0)
    
        self.train()

        return obs_preds
    
    def load_finetune_weights(self, pretrain_path):
        """
        加载预训练权重。
        因为我们恢复了 DynamicModel 的原始输入结构，现在可以直接加载，不需要复杂的维度适配。
        HighDimEncoder 和 ResidualDecoder 会保持随机初始化（或零初始化）。
        """
        checkpoint = torch.load(pretrain_path, map_location=self.device)
        print(f"Loading pretrained weights from {pretrain_path}...")
        
        for name, model in zip(self.world_name, self.world_list):
            if name in checkpoint:
                # 预训练中存在的模型 (Base Model components)
                print(f"Loading {name}...")
                try:
                    model.load_state_dict(checkpoint[name], strict=True)
                except Exception as e:
                    print(f"Warning: Exact load failed for {name}, trying strict=False. Error: {e}")
                    model.load_state_dict(checkpoint[name], strict=False)
            else:
                # 新增的 Residual 组件
                print(f"Initializing new module: {name} (Not in pretrained checkpoint)")
        
    def save_model(self, iter, save_dir):
        save_dict = {
            'DynamicModel': self.DynamicModel.state_dict(),
            'ObsEncoder': self.ObsEncoder.state_dict(),
            'ObsDecoder': self.ObsDecoder.state_dict(),
            'ActionEncoder': self.ActionEncoder.state_dict(),
            'PopulationEncoder': self.PopulationEncoder.state_dict(),
            'TimeEncoder': self.TimeEncoder.state_dict(),
            'HighDimEncoder': self.HighDimEncoder.state_dict(),
            'ResidualDecoder':self.ResidualDecoder.state_dict()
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

