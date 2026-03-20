from tqdm import tqdm
import torch
import numpy as np
import pickle
import os
from typing import Union, Any, List
from torch.utils.data import  DataLoader
from copy import deepcopy
from torch.utils.tensorboard import SummaryWriter
import pandas as pd

from server.diffusion_padding.common.data_utils import PopulationDataset, load_k_fold_datasets
from server.diffusion_padding.common.normalizer import Normalizer
from server.diffusion_padding.common.visual_utils import feature_distribution, visual_correlation, plot_heatmaps, plot_distributions
from server.diffusion_padding.algorithm.baselines import GMMBaseline, VAEBaseline, EvaluationMetrics


class Trainer(object):
    def __init__(self, 
                 train_data: List[Union['PopulationDataset', 'DataLoader']], 
                 logger: 'SummaryWriter',
                 normalizer: 'Normalizer',
                 device: Any = torch.device('cuda'),
                 ) -> None:
        if isinstance(train_data[0], PopulationDataset):
            self._meta = train_data
            self._origin = deepcopy(self._meta)
            self.train_data = [DataLoader(item, batch_size=item.batch_size, shuffle=True) for item in self._meta]
            
        elif isinstance(train_data[0], DataLoader):
            self._meta = [train_data[id].dataset for id in range(len(train_data))]
            self._origin = deepcopy(self._meta)
            self.train_data = train_data
        else:
            raise ValueError

        self.logger = logger
        self.normalizer = normalizer
        self.device = device

    def train(self, args, algo, num_epoch=1000, log_interval=1, draw_interval=1000, reset_epoch=10, beta=0.9, batch_num=1000, predict=False, dataset_id=0):  
        FEATURES = args.features
        record_eval = np.inf
        MAEs = []
        with tqdm(total=num_epoch) as pbar:
            if not predict:
                pbar.set_description(f'Training {algo.name}')
            else:
                pbar.set_description("Predicting")

            update_step = 0              
            for epoch in range(num_epoch):
                if not predict:
                    for i, (data, mask) in enumerate(self.train_data[dataset_id]):
                        data = data.to(self.device)
                        mask = mask.to(self.device)
                        loss_dict = algo.update(data, mask)

                        update_step += 1
                        for k, v in loss_dict.items():
                            self.logger.add_scalar(k, v, update_step)

                if predict or (epoch + 1) % log_interval == 0:
                    generated_data = algo.generate(batch_num=batch_num)
                    filled_data = np.zeros_like(self._origin[dataset_id].x)
                    for start in range(0, len(self._origin[dataset_id].x), batch_num):
                        data = torch.tensor(self._origin[dataset_id].x[start:start+batch_num]).to(self.device)
                        mask = torch.tensor(self._origin[dataset_id].mask[start:start+batch_num]).to(self.device)
                        filled_data[start : start+batch_num] = algo.generate(data, mask, batch_num=batch_num)
                    
                    # # This is added to monitor changes of maes
                    # data_to_fill = load_k_fold_datasets(args, k=[args.fold], masked=True)
                    # data_raw = load_k_fold_datasets(args, k=[args.fold])
                    # data_to_fill = self.normalizer.normalize(data_to_fill)
                    # mask_to_fill = self.normalizer.get_mask(data_to_fill)
                    # data_to_fill = data_to_fill.values
                    # filled_data = np.zeros_like(data_to_fill)
                    # for start in range(0, data_to_fill.shape[0], batch_num):
                    #     data = torch.tensor(data_to_fill[start:start+batch_num]).to(self.device)
                    #     mask = torch.tensor(mask_to_fill[start:start+batch_num]).to(self.device)
                    #     filled_data[start : start+batch_num] = algo.generate(data, mask, batch_num=data.shape[0])
                    # # after debug, remove the above lines.    
                    
                    for i in range(algo.feature_dim):
                        feature = algo.normalizer.dataset_columns[args.datasets[dataset_id]][i]
                        feature = 'watch/' + feature
                        self.logger.add_scalar(feature, generated_data[:, i].mean(), epoch + 1)

                    # generated 
                    df = pd.DataFrame(columns=self.normalizer.dataset_columns[args.datasets[dataset_id]], data=generated_data)
                    df = df.reindex(columns=self.normalizer.columns_after)
                    # print(self.normalizer.feature_dim, df.values.shape[1])
                    df = self.normalizer.unnormalize(df.values)
                    df = pd.DataFrame(columns=self.normalizer.columns_before, data=df)
                    df.to_csv(os.path.join(args.log_path, f'{algo.name}_generate_tmp.csv'), index=None)
                    
                    # filled
                    df = pd.DataFrame(columns=self.normalizer.dataset_columns[args.datasets[dataset_id]], data=filled_data)
                    df = df.reindex(columns=self.normalizer.columns_after)
                    df = self.normalizer.unnormalize(df.values)
                    df = pd.DataFrame(columns=self.normalizer.columns_before, data=df)
                    name = '_'.join([item.replace('.csv', '') for item in args.datasets[:dataset_id]])
                    df.to_csv(os.path.join(args.log_path, f'{algo.name}_filled.csv'), index=None)
                
                    # # save mae
                    # MAEs.append(np.abs(self.normalizer.normalize(df) - self.normalizer.normalize(data_raw)).mean().mean())
                    # mae_df = pd.DataFrame(data=MAEs)
                    # mae_df.to_csv(os.path.join(args.log_path, 'results', 'data', 'MAE_single.csv'))
                if draw_interval > 0  and draw_interval >= log_interval and (epoch + 1) % draw_interval == 0:
                    feature_distribution(args, num_epoch*dataset_id+epoch+1, axis=0)
                    # feature_distribution(args, num_epoch*dataset_id+epoch+1, axis=1)
                    visual_correlation(args, num_epoch*dataset_id+epoch+1)
                   
                if reset_epoch > 0 and (epoch + 1) % reset_epoch == 0:
                    for start_idx in range(0, self._meta[dataset_id].x.shape[0], batch_num):
                        data =  torch.Tensor(self._meta[dataset_id].x[start_idx:start_idx+batch_num]).to(self.device)
                        mask = torch.Tensor(self._meta[dataset_id].mask[start_idx:start_idx+batch_num]).to(self.device)
                        x = np.zeros_like(self._meta[dataset_id].x)
                        x[start_idx: start_idx+batch_num] = algo.generate(data, mask, 
                                                                          batch_num=batch_num)
                    tmp_meta = self._meta[dataset_id]
                    self._meta[dataset_id].x = tmp_meta.x * tmp_meta.mask + (x * (1 - beta) + tmp_meta.x * beta) * (1 - tmp_meta.mask)
                    tmp_df = pd.DataFrame(data=self._meta[dataset_id].x, columns=self.normalizer.dataset_columns[args.datasets[dataset_id]]) # 对应列名和值
                    tmp_df = tmp_df.reindex(columns=self.normalizer.columns_after) # 按列扩张到normalizer能识别的表，匹配最大表的顺序 
                    tmp_df = pd.DataFrame(data=self.normalizer.clip_category(tmp_df.values), columns=self.normalizer.columns_before) # 生成值匹配其列名
                    tmp_df = tmp_df[self.normalizer.dataset_columns[args.datasets[dataset_id]]] # 取分数据集的各个列
                    self._meta[dataset_id].x = tmp_df.values.astype(np.float32)
                    self.train_data[dataset_id] = DataLoader(tmp_meta, batch_size=tmp_meta.batch_size, shuffle=True)
                    
                if algo.save_model_epoch > 0 and (epoch + 1) % algo.save_model_epoch == 0:
                    # torch.save(algo.diffuser.state_dict(), os.path.join(args.log_path, f'diffuser.pt'))
                    dataset_name = args.datasets[dataset_id].replace('.csv', '')
                    with open(os.path.join(args.log_path, f'ddpm_{dataset_name}.pickle'), 'wb') as f:
                        pickle.dump(algo, f)
                        
                if predict:
                    pbar.update(num_epoch)
                    break
            
                pbar.update(1)
        
        return generated_data


class RNDTrainer(object):
    def __init__(self, 
                 train_data: List[Union['PopulationDataset', 'DataLoader']], 
                 logger: 'SummaryWriter',
                 normalizer: 'Normalizer',
                 device: Any = torch.device('cuda'),
                 ) -> None:
        if isinstance(train_data[0], PopulationDataset):
            self._meta = train_data
            self._origin = deepcopy(self._meta)
            self.train_data = [DataLoader(item, batch_size=item.batch_size, shuffle=True) for item in self._meta]
            
        elif isinstance(train_data[0], DataLoader):
            self._meta = [train_data[id].dataset for id in range(len(train_data))]
            self._origin = deepcopy(self._meta)
            self.train_data = train_data
        else:
            raise ValueError

        self.logger = logger
        self.normalizer = normalizer
        self.device = device
    
    def train(self, algo, num_epoch, log_interval=1, batch_num=300, dataset_id=0):
        with tqdm(total=num_epoch) as pbar:
            pbar.set_description(f"Training RND")
            
            for epoch in range(num_epoch):
                epoch_loss = 0
                for i, (data, mask) in enumerate(self.train_data[dataset_id]):
                    data = data.to(self.device)
                    mask = mask.to(self.device)
                    data = data.masked_fill(mask == 0, 0).requires_grad_(False)
                    
                    loss = algo.cal_prediction_error(data).mean()
                    algo.optimizer.zero_grad()
                    loss.backward()
                    algo.optimizer.step()
                    
                    epoch_loss += loss.item()
                # if epoch % 10 == 0:
                #     print(f'Epoch{epoch}: loss={epoch_loss}')
                
                pbar.update(1)
        print("final loss:", epoch_loss)