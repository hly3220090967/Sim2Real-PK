from operator import xor
from tqdm import tqdm
import pandas as pd
import torch
import os
from torch.utils.data import Dataset, DataLoader
import numpy as np

from common.normalizer import Normalizer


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
