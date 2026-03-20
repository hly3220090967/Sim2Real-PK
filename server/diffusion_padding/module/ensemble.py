import numpy as np
import pandas as pd
import torch
import os
from server.diffusion_padding.common.trainer import Trainer, RNDTrainer
from server.diffusion_padding.algorithm import DDPM
from server.diffusion_padding.module.rnd import RND
import pickle
from tqdm import tqdm

class EnsembleModels(object):
    def __init__(self, args, normalizer, device='cuda'):
        self.args = args
        self.normalizer = normalizer
        self.device = device
        self.model_num = len(args.datasets)
        self.diffusers = [DDPM(normalizer=normalizer,
                                num_layers=args.num_layers,
                                feature_dim=len(normalizer.dataset_columns[args.datasets[i]]),
                                hidden_dim=args.hidden_dim,
                                n_steps=args.n_steps,
                                guidance_w=args.guidance_w,
                                diff_lr=args.diff_lr,
                                save_model_epoch=args.save_model_epoch,
                                pre_train = args.pretrain,
                                model_path = args.model_path,
                                device = args.device) for i in range(self.model_num)]
        if args.pretrain == True:
            self.diffusers = []
            for dataset_id in range(self.model_num):
                dataset_name = self.args.datasets[dataset_id].replace('.csv', '')
                with open(os.path.join(args.model_path, f'ddpm_{dataset_name}.pickle'), 'rb') as fr:
                    self.diffusers.append(pickle.load(fr))
        self.rnds = [RND(state_dim=len(normalizer.dataset_columns[args.datasets[i]]),
                        device=self.device) for i in range(self.model_num)]
    
        
    def train(self, train_data, logger):
        diff_trainer = Trainer(train_data=train_data, logger=logger, normalizer=self.normalizer, device=self.device)
        rnd_trainer = RNDTrainer(train_data=train_data, logger=logger, normalizer=self.normalizer, device=self.device)
        for idx in range(self.model_num):
            diff_trainer.train(self.args, 
                                algo=self.diffusers[idx], 
                                num_epoch=self.args.num_epoch, 
                                log_interval=self.args.log_interval, 
                                draw_interval=self.args.draw_interval,
                                reset_epoch=self.args.reset_epoch,
                                beta=self.args.beta,
                                predict=self.args.predict,
                                batch_num=self.args.batch_size,
                                dataset_id=idx)        
    
    # def fill(self, sample : pd.DataFrame):
    #     # fill sample with train columns
    #     sample = sample.reindex(columns=self.normalizer.columns_before)
    #     mask_df = self.normalizer.get_mask_df(sample)
    #     sample = self.normalizer.normalize(sample)
    #     weight_matrix = np.zeros((self.model_num, sample.shape[0], self.normalizer.feature_num), dtype=float)
    #     filled_matrix = np.zeros((self.model_num, sample.shape[0], self.normalizer.feature_num), dtype=float)
    #     for id in range(self.model_num):
    #         rnd_model  = self.rnds[id]
    #         diff_model = self.diffusers[id]
    #         cur_sample = sample[self.normalizer.dataset_columns[self.args.datasets[id]]].values
    #         cur_mask   = mask_df[self.normalizer.dataset_columns[self.args.datasets[id]]].values
            
    #         # compute weight matrix
    #         error = rnd_model.cal_prediction_error(torch.from_numpy(cur_sample).to(self.device)).detach().cpu().numpy()
    #         error = np.where(error == 0, 1e-10, error)
    #         cur_weight = np.max(error) / error
    #         weight_matrix[id, :, :] = np.tile(cur_weight, (self.normalizer.feature_num, 1)).T
    #         for i in range(self.normalizer.feature_num):
    #             if self.normalizer.columns_before[i] not in self.normalizer.dataset_columns[self.args.datasets[id]]:
    #                 weight_matrix[id, :, i] = 0
                    
    #         # compute fill data of each model
    #         n_repeat = 5 # fill n_repeat times in case of accident
    #         filled_value_accumulated = np.zeros_like(cur_sample)
    #         for i in range(n_repeat):
    #             filled_data = diff_model.generate(data=torch.tensor(cur_sample).to(self.device), 
    #                                              mask=torch.tensor(cur_mask).to(self.device), 
    #                                              batch_num=cur_sample.shape[0], 
    #                                              normalize=False)
    #             filled_data = pd.DataFrame(data=filled_data, columns=self.normalizer.dataset_columns[self.args.datasets[id]])
    #             filled_data = filled_data.reindex(columns=self.normalizer.columns_after)
    #             filled_data = self.normalizer.unnormalize(filled_data)
    #             filled_data = self.normalizer.unnormalize(self.normalizer.normalize(filled_data)) # 填充该模型没有补到的部分
    #             filled_value_accumulated += filled_data.values
    #         filled_matrix[id, :, :] = filled_value_accumulated / n_repeat

    #     weight_matrix = weight_matrix / np.sum(weight_matrix, axis=0)
    #     # print(weight_matrix)
    #     ensemble_result = np.sum(weight_matrix * filled_matrix, axis=0)
    #     return pd.DataFrame(data=ensemble_result, columns=self.normalizer.columns_before)
    
    def generate_single(self, n_samples, model_id=0):
        model = self.diffusers[model_id]
        generated_data = np.zeros((n_samples, len(self.normalizer.columns_before)))
        for start in range(0, n_samples, self.args.batch_size):
            end = min(start+self.args.batch_size, n_samples)
            generated_data[start:end] = model.generate(batch_num=end-start)
        generated_df = pd.DataFrame(columns=self.normalizer.dataset_columns[self.args.datasets[model_id]], data=generated_data)
        generated_df = generated_df.reindex(columns=self.normalizer.columns_after)
        generated_df = self.normalizer.unnormalize(generated_df.values)
        generated_df = pd.DataFrame(columns=self.normalizer.columns_before, data=generated_df)
        return generated_df
    
    def generate(self, n_samples):
        ret_df = []
        for model_id in range(self.model_num):
            cur_df = self.generate_single(n_samples=n_samples, model_id=model_id)
            ret_df.append(cur_df)
        return pd.concat(ret_df, axis=1)
    
    def fill_single(self, sample, mask, model_id, pbar):
        model = self.diffusers[model_id]
        n_repeat = 5
        
        filled_value_accumulated = np.zeros_like(sample)
        for start in range(0, sample.shape[0], self.args.batch_size):
            sample_batch = sample[start:start+self.args.batch_size]
            mask_batch = mask[start:start+self.args.batch_size]
            for i in range(n_repeat): # 多次生成求平均
                filled_data = model.generate(data=torch.tensor(sample_batch.values, dtype=torch.float32).to(self.device), 
                                             mask=torch.tensor(mask_batch.values, dtype=torch.float32).to(self.device)) 
                filled_value_accumulated[start:start+self.args.batch_size] += filled_data 
            pbar.update(self.args.batch_size if start + self.args.batch_size <= sample.shape[0] else sample.shape[0] - start)
        filled_value_accumulated /= n_repeat
        return filled_value_accumulated
         
    def fill(self, sample : pd.DataFrame, normalize=True):
        sample = sample.reindex(columns=self.normalizer.columns_before)
        mask = self.normalizer.get_mask_df(sample)
        mask_raw = self.normalizer.get_mask_df(sample)[self.normalizer.columns_before].values
        if normalize:
            sample_normalized = self.normalizer.normalize(sample)
            
        with tqdm(total=sample.shape[0]*(self.model_num+1)) as pbar:
            pbar.set_description('Filling')
                
            for model_id in range(self.model_num):
                columns = self.normalizer.dataset_columns[self.args.datasets[model_id]]
                sample_normalized[columns] = self.fill_single(sample_normalized[columns], mask[columns], model_id, pbar) # *(1-mask[columns]) + sample[columns]*mask[columns] 
                mask[columns] = 1
                
            sample_new = pd.DataFrame(data=sample_normalized, columns=self.normalizer.columns_before)
            sample_raw = sample.fillna(0)#.astype("float32")
            ret = np.zeros_like(sample.values)
            for start in range(0, sample.shape[0], self.args.batch_size):
                mask_batch = mask_raw[start:start+self.args.batch_size]
                sample_new_batch = sample_new[start:start+self.args.batch_size].copy()
                ret[start:start+self.args.batch_size] = self.normalizer.unnormalize(sample_new_batch) * (1 - mask_batch) + sample_raw[start:start+self.args.batch_size] * mask_batch
                # ret[start:start+self.args.batch_size] = self.normalizer.unnormalize(sample_new_batch)
                
                pbar.update(self.args.batch_size if start + self.args.batch_size <= sample.shape[0] else sample.shape[0] - start)
            # ret = ret * (1-mask_raw) + sample_raw * mask_raw 
        return pd.DataFrame(data=ret, columns=sample.columns)