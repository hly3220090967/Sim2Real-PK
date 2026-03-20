import numpy as np
import pandas as pd
import torch
from typing import Union, Set, List


EPSILON = 1e-6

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