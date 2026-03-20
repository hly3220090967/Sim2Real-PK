import os
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from data.data_utils import *


def collate_fn_variable_length(batch):
    """
    自定义collate函数，用于处理不等长序列
    将batch中的序列padding到相同长度（batch中最长序列的长度）
    
    返回:
        observations: (B, max_len, obs_dim) - padding后的观测值
        actions: (B, max_len, action_dim) - padding后的动作
        populations: (B, max_len, pop_dim) - padding后的人群特征
        timesteps: (B, max_len) - padding后的时间步
        time_h: (B, max_len) - padding后的实际时间
        mask: (B, max_len) - 有效数据mask（1表示有效，0表示padding）
    """
    observations, actions, populations, timesteps, time_h, mask = zip(*batch)
    
    # 获取batch中最长的序列长度
    max_len = max(obs.shape[0] for obs in observations)
    batch_size = len(batch)
    
    # 获取特征维度
    obs_dim = observations[0].shape[-1] if observations[0].ndim > 1 else 1
    action_dim = actions[0].shape[-1] if actions[0].ndim > 1 else 1
    pop_dim = populations[0].shape[-1] if populations[0].ndim > 1 else 1
    
    # 确保维度正确
    if observations[0].ndim == 1:
        obs_dim = 1
    if actions[0].ndim == 1:
        action_dim = 1
    if populations[0].ndim == 1:
        pop_dim = 1
    
    device = observations[0].device
    
    # 初始化padded tensors
    obs_padded = torch.zeros(batch_size, max_len, obs_dim, device=device, dtype=observations[0].dtype)
    act_padded = torch.zeros(batch_size, max_len, action_dim, device=device, dtype=actions[0].dtype)
    pop_padded = torch.zeros(batch_size, max_len, pop_dim, device=device, dtype=populations[0].dtype)
    timesteps_padded = torch.zeros(batch_size, max_len, device=device, dtype=timesteps[0].dtype)
    time_h_padded = torch.zeros(batch_size, max_len, device=device, dtype=time_h[0].dtype)
    mask_padded = torch.zeros(batch_size, max_len, device=device, dtype=mask[0].dtype)
    
    # 填充数据
    for i, (obs, act, pop, ts, th, m) in enumerate(zip(observations, actions, populations, timesteps, time_h, mask)):
        seq_len = obs.shape[0]
        
        # 处理不同维度的tensor
        if obs.ndim == 1:
            obs = obs.unsqueeze(-1)
        if act.ndim == 1:
            act = act.unsqueeze(-1)
        if pop.ndim == 1:
            pop = pop.unsqueeze(-1)
        
        obs_padded[i, :seq_len] = obs
        act_padded[i, :seq_len] = act
        pop_padded[i, :seq_len] = pop
        timesteps_padded[i, :seq_len] = ts
        time_h_padded[i, :seq_len] = th
        mask_padded[i, :seq_len] = m
    
    return obs_padded, act_padded, pop_padded, timesteps_padded, time_h_padded, mask_padded

class Trainer(object):
    def __init__(
        self,
        train_dataset,
        valid_dataset,
        logger,
        world_model
    ) -> None:
        self.train_dataset = train_dataset
        self.valid_dataset = valid_dataset
        
        self.logger = logger
        self.world_model = world_model

    def train(self, train_mode, train_epoch, log_interval=100, plot_interval=10, save_interval=10, batch_size=256, output_epoch=-1,task="pretrain",model_path=None):
        train_loader = torch.utils.data.DataLoader(
            self.train_dataset, 
            batch_size=batch_size, 
            shuffle=True,
            collate_fn=collate_fn_variable_length
        )
        
        step = 0
        for epoch in range(train_epoch):
            # 设置当前epoch（用于分阶段训练）
            if hasattr(self.world_model, 'set_epoch'):
                self.world_model.set_epoch(epoch, train_epoch)
            
            # 重置梯度累积计数器（每个epoch开始时）
            if hasattr(self.world_model, '_accumulation_counter'):
                self.world_model._accumulation_counter = 0
            
            if train_mode == 'schedule':
                prob = epoch / train_epoch
            elif train_mode == "auto-regression":
                prob = 1
            elif train_mode == "two-stage":
                mid = train_epoch * 0.3
                k = 5
                if epoch < int(mid):
                    prob = 1.0 / (1.0 + np.exp(-k*(epoch-mid)))
                else:
                    prob = 1
            elif train_mode == "two-stage-adaptive":
                # 前50轮：使用schedule模式，逐步学会自回归
                # 改进：prob不要完全到1，只到0.8，给模型更多时间适应
                transition_epoch = train_epoch // 2
                if epoch < transition_epoch:
                    # 使用更平滑的增长曲线，最大值只到0.8
                    prob = (epoch / transition_epoch) * 0.8  # 在前50轮中从0逐渐增加到0.8
                else:
                    # 后50轮：从0.8逐渐增加到1.0，而不是直接跳到1.0
                    remaining_epochs = train_epoch - transition_epoch
                    progress = (epoch - transition_epoch) / remaining_epochs
                    prob = 0.8 + progress * 0.2  # 从0.8逐渐增加到1.0
                            # 启用自适应loss权重模式（在第一个epoch启用）
                if hasattr(self.world_model, 'set_adaptive_loss_mode'):
                    if epoch == 0:
                        self.world_model.set_adaptive_loss_mode(True)
                        # 重置loss历史记录
                        if hasattr(self.world_model, 'reconstruction_loss_history'):
                            self.world_model.reconstruction_loss_history = []
                            self.world_model.consistency_loss_history = []
                            self.world_model.base_reconstruction_loss = None
                            self.world_model.base_consistency_loss = None
            else:
                prob = 0
            # evaluate & plot
            if task == "finetune" and epoch == 0 and model_path.split("/")[1] == "pretrain":
                self.world_model.load_finetune_weights(model_path)
            self.world_model._torch_train(False)
            eval_metrics = self.evaluate(batch_size, plot_interval, epoch, task=task)
            for k, v in eval_metrics.items():
                self.logger.logkv_mean(k, v)
            self.logger.logkv_mean('epoch', epoch)
            # self.logger.set_timestep(step)
            self.logger.set_timestep(epoch)
            self.logger.dumpkvs()
            
            if output_epoch == -1:
                if epoch % save_interval == 0:
                    self.save_predict_csv(epoch, mode="valid")
                    self.save_predict_csv(epoch, mode="train")
            else:
                if epoch == output_epoch:
                    self.save_predict_csv(epoch, mode="valid")
                    self.save_predict_csv(epoch, mode="train")
                    assert False
                else:
                    pass
            
            self.world_model._torch_train(True)
            for observations, actions, populations, timesteps, time_h, mask in tqdm(train_loader, desc=f'Epoch #{epoch}/{train_epoch}'):
                metrics, obs_preds = self.world_model.train_batch(observations, actions, populations, timesteps, time_h, mask=mask, prob=prob)
                for k, v in metrics.items():
                    self.logger.logkv_mean(k, v)
                step += 1

                # if step % log_interval == 0:
                #     self.logger.set_timestep(step)
                #     self.logger.dumpkvs()
                # plot while training
                if epoch % plot_interval == 0:
                    observations = self.train_dataset.get_normalizer().unnormalize(observations, "observation").clip(min=0).cpu().numpy()
                    obs_preds = self.train_dataset.get_normalizer().unnormalize(obs_preds, "observation").clip(min=0).cpu().numpy()
                    self.plot(observations, obs_preds, "training", epoch, time_h, mask, task=task)
            # if epoch >= 100 and epoch % save_interval == 0:
            if epoch % save_interval == 0:
                self.save(epoch)

    @torch.no_grad()
    def save_predict_csv(self, epoch, mode="valid"):
        self.world_model._torch_train(False) 
        if mode == "valid":
            dataloader = torch.utils.data.DataLoader(
                self.valid_dataset, 
                batch_size=256, 
                shuffle=False,
                collate_fn=collate_fn_variable_length
            )
        else:
            dataloader = torch.utils.data.DataLoader(
                self.train_dataset, 
                batch_size=64, 
                shuffle=False,
                collate_fn=collate_fn_variable_length
            )
        obs_preds_list = []  # 存储每个样本的有效预测值（展平后）
        total_samples = 0
        for observations, actions, populations, timesteps, time_h, mask in tqdm(dataloader):
            obs_pred = self.world_model.rollout_batch(observations, actions, populations, timesteps, time_h=time_h, rollout_mode="all")
            # rollout_batch返回(B, T-1, obs_dim)，需要拼接第一个观测值
            obs_pred = torch.cat([observations[:, 0: 1, :], obs_pred], dim=1)  # (B, T, obs_dim)
            
            # 反归一化
            obs_pred_norm = self.train_dataset.get_normalizer().unnormalize(obs_pred, "observation").clip(min=0).cpu()
            mask_np = mask.cpu()  # (B, T)
            
            # 对每个样本，根据mask提取有效预测值
            batch_size = obs_pred_norm.shape[0]
            for b in range(batch_size):
                # 获取该样本的有效长度（mask中1的个数）
                zeros_from_end = 0
                time_np = time_h[b].cpu().numpy()
                for t in reversed(time_np):
                    if t == 0:
                        zeros_from_end += 1
                    else:
                        break
                valid_length = len(time_np) - zeros_from_end
                if valid_length > 0:
                    # 提取有效部分的预测值
                    valid_pred = obs_pred_norm[b, :valid_length]  # (valid_length, obs_dim)
                    # 展平为一维数组，确保可以拼接
                    # 注意：如果obs_dim=1，flatten后是(valid_length,)，否则是(valid_length * obs_dim,)
                    valid_pred = valid_pred.numpy().flatten()  # (valid_length * obs_dim,)
                    obs_preds_list.append(valid_pred)
                    total_samples += valid_length
        
        # 将所有样本的预测值拼接成一维数组
        if obs_preds_list:
            obs_preds = np.concatenate(obs_preds_list)
        else:
            obs_preds = np.array([])
        print(f"Total predictions shape: {obs_preds.shape}, total time points: {total_samples}, number of batches processed: {len(obs_preds_list)}")
        
        if mode == "valid":
            data = pd.read_csv(self.valid_dataset._data_path)
        else:
            data = pd.read_csv(self.train_dataset._data_path)
        print(data.shape, obs_preds.shape)
        if data.shape[0] == obs_preds.shape[0]:
            data['predict_ven_p'] = obs_preds

        data.to_csv(f"{self.logger._result_dir}/mode={mode}_epoch={epoch}.csv")  
            
    @torch.no_grad()
    def evaluate(self, batch_size, plot_interval, epoch, rollout_mode="all", task="pretrain"):
        results = {}
        eval_step = 0
        self.world_model._torch_train(False) 
        valid_loader = torch.utils.data.DataLoader(
            self.valid_dataset, 
            batch_size=batch_size, 
            shuffle=True,
            collate_fn=collate_fn_variable_length
        )
        
        for observations, actions, populations, timesteps, time_h, mask in tqdm(valid_loader):
            metrics = self.world_model.eval_batch(observations, actions, populations, timesteps, time_h=time_h, mask=mask)
            for k, v in metrics.items():
                if k not in results.keys():
                    results[k] = v
                else:
                    results[k] += v
            eval_step += 1
        
        for k, v in results.items():
            results[k] = v / eval_step
        self.world_model._torch_train(True)
        
        if epoch % plot_interval == 0:
            obs_preds = self.world_model.rollout_batch(observations, actions, populations, timesteps, time_h=time_h, rollout_mode=rollout_mode)
            observations = self.train_dataset.get_normalizer().unnormalize(observations, "observation").clip(min=0).cpu().numpy()
            obs_preds = self.train_dataset.get_normalizer().unnormalize(obs_preds, "observation").clip(min=0).cpu().numpy()

            self.plot(observations, obs_preds, "ven_p", epoch, time_h, mask, task=task)
            
            
        return results
    
    @torch.no_grad()
    def plot(self, targets, preds, name, epoch, time_h, mask, task):
        figure_dir = os.path.join(self.logger._plot_dir, name, "epoch=%d"%epoch)
        if not os.path.exists(figure_dir):
            os.makedirs(figure_dir)
        for i in range(len(targets[:10])):
            time_np = time_h[i].cpu().numpy()
            # 统计time序列尾部连续为0的元素个数，去除这些0后得到真实轨迹的有效长度
            zeros_from_end = 0
            for t in reversed(time_np):
                if t == 0:
                    zeros_from_end += 1
                else:
                    break
            valid_length = len(time_np) - zeros_from_end
            target = targets[i][:valid_length]
            pred = np.concatenate([targets[i, :1], preds[i]])[:valid_length]
            time = time_np[:valid_length]
            mask_i = mask[i][:valid_length]
            # 根据mask提取有用的target和pred
            if torch.is_tensor(mask_i):
                mask_np = mask_i.cpu().numpy()
            else:
                mask_np = np.array(mask_i)
            figure_path = os.path.join(figure_dir, "plot_%d.png"%i)
            plt.plot(time, pred, label='generated')
            if task == "pretrain":
                plt.plot(time, target, label='real')
            elif task == "rollout":
                plt.plot(time, target, label='real')
            elif task == "finetune":
                target = target[mask_np > 0]
                time_real = time[mask_np > 0]
                plt.scatter(time_real, target, label='real', s=14)
            plt.legend()
            plt.savefig(f'{figure_path}')
            print(f'figure saved at {figure_path}')
            plt.close()
    
    def save(self, epoch):
        self.world_model.save_model(epoch, self.logger._model_dir)
        self.train_dataset.save_normalizer(os.path.join(self.logger._model_dir,"normalizer.pkl"))
