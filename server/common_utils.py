import numpy as np
import pandas as pd
import torch
import os
from common.trainer import Trainer, RNDTrainer
from algorithm import DDPM
from module.rnd import RND
import pickle
from tqdm import tqdm
from operator import xor
from tqdm import tqdm
import pandas as pd
import torch
import os
from torch.utils.data import Dataset, DataLoader
import numpy as np

class Normalizer(object):
    def __init__(self, data: pd.DataFrame, info: pd.DataFrame) -> None:
        data = data.astype(np.float32)
        dummy_variables = set(info[info.TYPE == 'category']['VARIABLE'].tolist())
        self.columns_before = data.columns
        dummy_variables = list(set(self.columns_before) & dummy_variables) # 既在data中，又在info的str中的才是这部分的dummy
        data = pd.get_dummies(data, columns=dummy_variables, dtype=np.float32) # 独热编码
        self.columns_after = data.columns
        self.discrete = set(info[info.TYPE == 'discrete']['VARIABLE'].tolist())
        self.discrete = list(set(self.columns_before) & self.discrete)
        
        self.dummy_variables = dummy_variables
        self.dummy_columns = list(set(self.columns_after) - set(self.columns_before))  
        self.columns_before = list(self.columns_before)
        self.columns_after = list(self.columns_after)
    
        # get data min max mean & mask
        self.data_max = dict()
        self.data_min = dict()
        self.data_mean = dict()
        
        # for c in data.columns:                
        #     self.data_max[c] = data[c].dropna().max()
        #     self.data_min[c] = data[c].dropna().min()
        #     self.data_mean[c] = data[c].dropna().mean()
        
        # print(info['VARIABLE'].values)
        for c in data.columns:
            if c in info['VARIABLE'].values and False:
                info_c = info.loc[info.VARIABLE == c][['MAX', 'MIN', 'MEAN']].astype(np.float32)
                self.data_max[c] = info_c['MAX'].mean()
                self.data_min[c] = info_c['MIN'].mean()
                self.data_mean[c] = info_c['MEAN'].mean()
            else:               
                self.data_max[c] = data[c].dropna().max()
                self.data_min[c] = data[c].dropna().min()
                self.data_mean[c] = data[c].dropna().mean() 
            # 处理既不在info又全列为空的情况
            self.data_max[c] = 0 if pd.isna(self.data_max[c]) else self.data_max[c]
            self.data_min[c] = 0 if pd.isna(self.data_min[c]) else self.data_min[c]
            self.data_mean[c] = 0 if pd.isna(self.data_mean[c]) else self.data_mean[c] 
        
        self.feature_num = len(self.columns_before)
        self.feature_dim = data.shape[1]
        self.dataset_columns = {} # 每个数据集名对应的列名列表
        
    def normalize(self, data: Union[pd.DataFrame, np.ndarray, torch.Tensor]) -> pd.DataFrame:
        assert data.shape[1] == self.feature_num
        
        if isinstance(data, torch.Tensor):
            data = data.detach().cpu().numpy()
        if isinstance(data, np.ndarray):
            data = pd.DataFrame(columns=self.columns_before, data=data)
        
        data = data.astype(np.float32)
        for c in self.dummy_variables:
            data[c].fillna(np.random.choice(data[c][~data[c].isna()]), inplace=True)
        data = pd.get_dummies(data, columns=self.dummy_variables, dtype=np.float32)
        for c in data.columns:
            if c not in self.dummy_columns:
                max_i = self.data_max[c]
                min_i = self.data_min[c]
                mean_i = self.data_mean[c]
                data[c].fillna(mean_i, inplace=True)
                data[c] = (data[c] - min_i) / (max_i - min_i + EPSILON) * 2 - 1 
        
        return data
    
    def unnormalize(self, data: Union[pd.DataFrame, np.ndarray, torch.Tensor]) -> Union[pd.DataFrame, np.ndarray, torch.Tensor]:
        assert data.shape[1] == self.feature_dim
        
        if isinstance(data, torch.Tensor):
            dtype = 'tensor'
            data = data.detach().cpu().numpy()
            data = pd.DataFrame(columns=self.columns_after, data=data)
        elif isinstance(data, np.ndarray):
            dtype = 'ndarray'
            data = pd.DataFrame(columns=self.columns_after, data=data)
        else:
            dtype = 'dataframe'
        
        for c in self.dummy_variables: # 处理category
            columns = sorted(self.get_dummy_columns(c))
            values = np.argmax(data[columns].values, axis=1)
            data[c] = values
        for c in data.columns: # 反归一化
            if c not in self.dummy_columns and c not in self.dummy_variables:
                max_i = self.data_max[c]
                min_i = self.data_min[c]
                data[c] = ((data[c] + 1) / 2 * (max_i - min_i + EPSILON) + min_i).clip(min_i, max_i)
        for c in self.discrete: # 处理discrete
            data[c].fillna(self.data_mean[c], inplace=True)
            data[c] = data[c].astype(int)
        
        
        if dtype == 'ndarray':
            data = data[self.columns_before].values
        elif dtype == 'tensor':
            data = torch.from_numpy(data[self.columns_before].values).float()
        else:
            data = data[self.columns_before]

        return data
    
    def clip_category(self, data: Union[pd.DataFrame, np.ndarray, torch.Tensor]) -> Union[pd.DataFrame, np.ndarray, torch.Tensor]:
        assert data.shape[1] == self.feature_dim

        if isinstance(data, torch.Tensor):
            dtype = 'tensor'
            data = data.detach().cpu().numpy()
            data = pd.DataFrame(columns=self.columns_after, data=data)
        elif isinstance(data, np.ndarray):
            dtype = 'ndarray'
            data = pd.DataFrame(columns=self.columns_after, data=data)
        else:
            dtype = 'dataframe'

        for c in self.dummy_variables:
            columns = self.get_dummy_columns(c)
            x_indices = np.arange(data.shape[0])
            y_indices = np.argmax(data[columns].values, axis=1)
            values = np.zeros_like(data[columns].values)
            values[x_indices, y_indices] += 1.
            data[columns] = values
            
        if dtype == 'ndarray':
            data = data.values
        elif dtype == 'tensor':
            data = torch.from_numpy(data.values).float()
        else:
            data = data
        
        return data

    def get_dummy_columns(self, column: str) -> List:
        columns = []
        for c in self.dummy_columns:
            if c.startswith(column):
                columns.append(c)
        return columns
    
    def get_mask(self, data: pd.DataFrame) -> np.ndarray:
        # if data.shape[1] == self.feature_num:
        #     data = pd.get_dummies(data, columns=self.dummy_variables, dtype=np.float32)

        return (1. - data.isna().values).astype(np.float32)
    
    def get_mask_df(self, data: pd.DataFrame) -> pd.DataFrame:
        # if data.shape[1] == self.feature_num:
        #     data = pd.get_dummies(data, columns=self.dummy_variables, dtype=np.float32)

        return pd.DataFrame(data=(1. - data.isna().values).astype(np.float32), columns=data.columns)
    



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
                with open(os.path.join(args.model_path, f'ddpm_{dataset_name}.pickle'),'rb') as fr:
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
    

def load_k_fold_datasets(args, k, masked=False):
    assert len(args.datasets) == 1 # 仅单个数据集可以使用此方法
    # 拼接所需数据集
    prefix = '_masked_' if masked else '_' 
    data_df = pd.read_csv(os.path.join(args.log_path, f'{k[0]}'+prefix+args.datasets[0]), index_col=None)
    for i in range(1, len(k)):
        tmp_df = pd.read_csv(os.path.join(args.log_path, f'{i}'+prefix+args.datasets[0]), index_col=None)
        data_df = pd.concat([data_df, tmp_df], axis=0)

    return data_df

def get_data(args, k=None, mask_rate=0, create=False):
    # print("datasets:",args.datasets)
    all_data, info_df, dataset_columns = load_multiple_datasets(args) 
    if isinstance(k, list):
        data = load_k_fold_datasets(args, k, masked=True)
    elif isinstance(k, int) and create:
        produce_k_fold_datasets(args, k, mask_rate)
        data = all_data
    else:
        data = all_data
    normalizer = Normalizer(all_data, info_df)
    for key in dataset_columns.keys():
        cur_columns = dataset_columns[key]
        for item in cur_columns:
            dummies = normalizer.get_dummy_columns(item)
            if len(dummies) > 0:
                cur_columns.remove(item)
                cur_columns += dummies
    normalizer.dataset_columns = dataset_columns
    mask = normalizer.get_mask_df(data)
    data = normalizer.normalize(data)
    train_data = []
    start_index = 0
    for id in range(len(args.datasets)):
        tmp_data = data[start_index:args.end_indexs[id]] # 每次用于训练的是第i个数据集
        tmp_mask_df = mask[start_index:args.end_indexs[id]]
        tmp_data = tmp_data[dataset_columns[args.datasets[id]]] # 转化回原始大小
        tmp_mask = tmp_mask_df[dataset_columns[args.datasets[id]]].values
        start_index = args.end_indexs[id]
        train_data.append(PopulationDataset(tmp_data.values, 
                                    tmp_mask, 
                                    batch_size=args.batch_size, 
                                    device=args.device, 
                                    description=dataset_columns[args.datasets[id]]))

    if args.load_data:
        train_data = [DataLoader(train_data[i], batch_size=args.batch_size, shuffle=True) for i in range(len(train_data))]

    return train_data, normalizer




FEATURES = []

PROCESSED_DATASET = 'input_processed.csv' # 存在于data目录下的处理过的数据集，可以直接读取
VARIABLE_EXPLAIN =  'variables_explanation.xlsx' # 存在于相同目录的数据集描述
DATA_SIZE_MIN = 2000 # 数据集最小值，小于这个值的会自动扩充为这个值


class PopulationDataset(Dataset):
    def __init__(self, x, mask=None, batch_size=64, device=torch.device('cuda'), description=None) -> None:
        super().__init__()
        
        self.x = x
        self.mask = np.ones_like(x) if mask is None else mask

        self.batch_size = batch_size
        self.descrption = description

        self.device = device

    def __getitem__(self, index):
        return self.x[index], self.mask[index]

    def __len__(self):
        return len(self.x)


def load_multiple_datasets(args):
    info = pd.read_excel(os.path.join(args.data_dir, VARIABLE_EXPLAIN))
    
    column_names = []
    for dataset in args.datasets:
        tmp_df = pd.read_csv(os.path.join(args.data_dir, 'datasets', dataset), index_col=None)
        column_names += tmp_df.columns.tolist()
    column_names = list(set(column_names))
    df = pd.DataFrame([], columns=column_names)    
    args.end_indexs = [] # 存放每个数据集在大表中的起始位置
    dataset_columns = {} # 存发每个数据集名对应的列名
    
    for dataset_id in range(len(args.datasets)):
        dataset = args.datasets[dataset_id]
        tmp_df = pd.read_csv(os.path.join(args.data_dir, 'datasets', dataset), index_col=None)
        dataset_columns[args.datasets[dataset_id]] = tmp_df.columns.tolist()
        tmp_df = tmp_df.reindex(columns=column_names) # 扩充子数据集，成为全数据集的一部分
        df = pd.concat([df, tmp_df], axis=0) # 拼接两个子数据集
        
        if dataset_id > 0:
            args.end_indexs.append(args.end_indexs[-1] + tmp_df.shape[0]) # 存放起始下标
        else:
            args.end_indexs.append(tmp_df.shape[0])
    
    save_path = os.path.join(args.log_path, 'input.csv')
    df.to_csv(save_path, index=None)
    return df, info, dataset_columns


def produce_k_fold_datasets(args, k, mask_rate):
    data_df = pd.read_csv(os.path.join(args.data_dir, 'datasets', args.datasets[0]), index_col=None)
    data_df = data_df.sample(frac=1) # 打乱数据
    part_size = int(data_df.shape[0] / k)
    k = 0
    for start_idx in range(0, data_df.shape[0], part_size):
        part_data = data_df[start_idx:start_idx+part_size]
        part_data.to_csv(os.path.join(args.log_path, f'{k}_'+args.datasets[0]), index=None)
        k += 1  
    # mask掉部分数据
    k = 0
    mask = (1. - data_df.isna().values).astype(np.float32)
    mask = random_mask(mask, rate=mask_rate)
    data_df[mask == 0] = np.nan
    for start_idx in range(0, data_df.shape[0], part_size):
        part_data = data_df[start_idx:start_idx+part_size]
        part_data.to_csv(os.path.join(args.log_path, f'{k}'+'_masked_'+args.datasets[0]), index=None)
        k += 1
        
def load_k_fold_datasets(args, k, masked=False):
    assert len(args.datasets) == 1 # 仅单个数据集可以使用此方法
    # 拼接所需数据集
    prefix = '_masked_' if masked else '_' 
    data_df = pd.read_csv(os.path.join(args.log_path, f'{k[0]}'+prefix+args.datasets[0]), index_col=None)
    for i in range(1, len(k)):
        tmp_df = pd.read_csv(os.path.join(args.log_path, f'{i}'+prefix+args.datasets[0]), index_col=None)
        data_df = pd.concat([data_df, tmp_df], axis=0)

    return data_df

def get_data(args, k=None, mask_rate=0, create=False):
    # print("datasets:",args.datasets)
    all_data, info_df, dataset_columns = load_multiple_datasets(args) 
    if isinstance(k, list):
        data = load_k_fold_datasets(args, k, masked=True)
    elif isinstance(k, int) and create:
        produce_k_fold_datasets(args, k, mask_rate)
        data = all_data
    else:
        data = all_data
    normalizer = Normalizer(all_data, info_df)
    for key in dataset_columns.keys():
        cur_columns = dataset_columns[key]
        for item in cur_columns:
            dummies = normalizer.get_dummy_columns(item)
            if len(dummies) > 0:
                cur_columns.remove(item)
                cur_columns += dummies
    normalizer.dataset_columns = dataset_columns
    mask = normalizer.get_mask_df(data)
    data = normalizer.normalize(data)
    train_data = []
    start_index = 0
    for id in range(len(args.datasets)):
        tmp_data = data[start_index:args.end_indexs[id]] # 每次用于训练的是第i个数据集
        tmp_mask_df = mask[start_index:args.end_indexs[id]]
        tmp_data = tmp_data[dataset_columns[args.datasets[id]]] # 转化回原始大小
        tmp_mask = tmp_mask_df[dataset_columns[args.datasets[id]]].values
        start_index = args.end_indexs[id]
        train_data.append(PopulationDataset(tmp_data.values, 
                                    tmp_mask, 
                                    batch_size=args.batch_size, 
                                    device=args.device, 
                                    description=dataset_columns[args.datasets[id]]))

    if args.load_data:
        train_data = [DataLoader(train_data[i], batch_size=args.batch_size, shuffle=True) for i in range(len(train_data))]

    return train_data, normalizer

def random_mask(mask, rate):
    tmp_mask = mask.astype(int)
    rows, cols = np.where(tmp_mask==1)
    missing_indices = np.random.choice(np.arange(np.sum(tmp_mask)), size=int(np.sum(tmp_mask)*rate), replace=False)
    rows, cols = rows[missing_indices], cols[missing_indices]
    tmp_mask[rows, cols] = 0
    tmp_mask = tmp_mask.astype(np.float32)
    return tmp_mask
