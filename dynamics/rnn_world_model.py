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


class RNNWorldModel():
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
        """ 
        trains the world model
        """
        assert self._update_obs
        
        train_metrics = {}
        
        obs_embeds = self.ObsEncoder(observations)
        action_embeds = self.ActionEncoder(actions)
        population_embeds = self.PopulationEncoder(populations)

        rnn_hidden_state = None
        z_preds = []
        for i in range(1, observations.shape[1]):
            stacked_inputs = torch.cat([obs_embeds[:, i-1: i] if ((np.random.random() > prob) or (i==1)) else z_state, 
                                        action_embeds[:, i-1: i], 
                                        population_embeds[:, i-1: i]], -1)
            z_state, rnn_hidden_state = self.DynamicModel(stacked_inputs, rnn_hidden_state)
            z_preds.append(z_state)
            
            
        z_preds = torch.cat(z_preds, 1)
        obs_preds = self.ObsDecoder(z_preds)
        

        # ven loss
        reconstruction_loss = self._obs_loss(obs_preds, observations[:, 1:]) * self._loss_scale["reconstruction"]
        consistency_loss = self._obs_loss(z_preds, obs_embeds[:, 1:]) * self._loss_scale["consistency"] 
        obs_loss = reconstruction_loss + consistency_loss
        
        z_state_free = obs_embeds[:, :1].detach()   # 起点用 t=0 的真值嵌入，并与主图割开
        h_free       = None
        z_roll_list  = []

        for i in range(1, observations.shape[1]):
            inp_free = torch.cat([z_state_free,
                                action_embeds[:, i-1:i],
                                population_embeds[:, i-1:i]], dim=-1)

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
        # cmax_true = self.get_cmax(observations)                    # (B,)
        # cmax_pred = self.get_cmax(pred_full_roll)                  # (B,)
        # cmax_loss = nn.functional.mse_loss(cmax_pred, cmax_true) * self._loss_scale["cmax"]
 
        
        model_loss = 0
        if self._update_obs:
            model_loss += obs_loss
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

    def _obs_loss(self, obs_pred, obs):
        obs_loss = ((obs_pred - obs) ** 2).mean()
        return obs_loss

    def train(self):
        for model in self.world_list:
            model.train()
    
    def eval(self):
        for model in self.world_list:
            model.eval()

    @torch.no_grad()
    def eval_batch(self, observations, actions, populations, timesteps):
        obs_preds = self.rollout_batch(observations, actions, populations, timesteps)
        rollout_loss = self._obs_loss(obs_preds, observations[:, 1:])
        
        pred_full = torch.cat([observations[:, :1], obs_preds], dim=1)  # (B, T, 1)
        cmax_true = self.get_cmax(observations)        # (B,)
        cmax_pred = self.get_cmax(pred_full)           # (B,)
        cmax_loss = nn.functional.mse_loss(cmax_pred, cmax_true)

        metrics = {
            "rollout_loss": rollout_loss.item(),
            "cmax_loss": cmax_loss.item()
        }
        
        return metrics
        
    @torch.no_grad()
    def rollout_batch(self, observations, actions, populations, timesteps, rollout_mode="all"):
        """ 
        trains the world model
        """
        self.eval()
        
        obs_embeds = self.ObsEncoder(observations)
        action_embeds = self.ActionEncoder(actions)
        population_embeds = self.PopulationEncoder(populations)

        rnn_hidden_state = None
        z_preds = []
        for i in range(1, observations.shape[1]):
            stacked_inputs = torch.cat([obs_embeds[:, i-1: i] if i == 1 else z_state, 
                                        action_embeds[:, i-1: i], 
                                        population_embeds[:, i-1: i]], -1)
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