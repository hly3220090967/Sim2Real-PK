import numpy as np
import pandas as pd
import torch
from typing import Union, Set, List


EPSILON = 1e-6


class StandardNormalizer:
    '''
        normalizes to zero mean and unit variance
    '''

    def __init__(self, data, cat_cols):
        self.num_cols = [col for col in data.columns if col not in cat_cols]
        self.cat_cols = cat_cols
        self.cat_dict = {cat:data[cat].dropna().unique() for cat in self.cat_cols}    
        self.cat_len = sum([len(self.cat_dict[cat]) for cat in cat_cols])
        self.means = data[self.num_cols].mean(axis=0).values
        self.stds = data[self.num_cols].std(axis=0).values
        self.normed_len = len(self.num_cols) + sum([len(self.cat_dict[col]) for col in self.cat_cols])
        self.columns = self.num_cols + self.cat_cols
    
    def normalize(self, x_num, x_cat, concat=False):
        # x_num
        if torch.is_tensor(x_num):
            device = x_num.device
            num_mask = (1 - torch.isnan(x_num)).to(device).astype(torch.float32)
            x_num[torch.isnan(x_num)] = torch.from_numpy(self.means).to(self.device)[torch.isnan(x_num).any(dim=0)] # fillna with column means
            x_num = (x_num.cpu().numpy() - self.means) / (self.stds + EPSILON)
            x_num = torch.as_tensor(x_num, device=device, dtype=torch.float32)
            
            if len(self.cat_cols) > 0:
                cat_mask_original = (1-torch.isnan(x_cat)).to(device).astype(torch.float32)
                x_cat_ret = []
                cat_mask_ret = []
                device = x_cat.device
                for i, col in enumerate(self.cat_cols):           
                    cur = x_cat[:, i].cpu().numpy().reshape(-1, 1)
                    cur[np.isnan(cur)] = cur[0, 0] # fill na with 0th item
                    cur = np.repeat(cur, axis=-1, repeats=len(self.cat_dict[col]))
                    x_cat_ret.append((cur == self.cat_dict[col]))
                    cat_mask_ret.append(cat_mask_original[:, i].cpu().numpy().reshape(-1, 1), axis=-1, repeats=len(self.cat_dict[col]))
                      
                x_cat = np.concatenate(x_cat_ret, axis=-1)
                x_cat = torch.from_numpy(x_cat).to(device).astype(torch.float32)
                cat_mask = np.concatenate(cat_mask, axis=-1)
                cat_mask = torch.from_numpy(cat_mask).to(device).astype(torch.float32)
            else:
                x_cat = torch.empty((x_num.shape[0], 0))
                cat_mask = torch.empty((x_num.shape[0], 0))
                        
            if concat:
                return torch.cat([x_num, x_cat], dim=-1).astype(torch.float32), torch.cat([num_mask, cat_mask], dim=-1).astype(torch.float32)
            else:
                return x_num, x_cat, num_mask, cat_mask
            
        elif isinstance(x_num, np.ndarray):
            num_mask = 1 - np.isnan(x_num)
            x_num = np.where(np.isnan(x_num), self.means, x_num) # fillna with column mean
            x_num =  (x_num - self.means) / (self.stds + EPSILON)
        
            if len(self.cat_cols) > 0:       
                cat_mask_original = 1-np.isnan(x_cat)
                x_cat_ret = []
                cat_mask = []
                for i, col in enumerate(self.cat_cols):
                    cur = x_cat[:, i].reshape(-1, 1)
                    cur[np.isnan(cur)] = cur[0, 0] # fill na with 0th item
                    cur = np.repeat(cur, axis=-1, repeats=len(self.cat_dict[col]))
                    cur = (cur == self.cat_dict[col]).astype(np.float32)
                    x_cat_ret.append(cur)
                    cat_mask.append(np.repeat(cat_mask_original[:, i].reshape(-1, 1), axis=-1, repeats=len(self.cat_dict[col])))
                    
                x_cat = np.concatenate(x_cat_ret, axis=-1)
                cat_mask = np.concatenate(cat_mask, axis=-1)
            else:
                x_cat = np.empty((x_num.shape[0], 0))
                cat_mask = np.empty((x_num.shape[0], 0))
            
            if concat:
                return np.concatenate([x_num, x_cat], axis=-1).astype(np.float32), np.concatenate([num_mask, cat_mask], axis=-1)
            else:
                return x_num, x_cat, num_mask, cat_mask
        else:
            raise NotImplementedError

    def unnormalize(self, 
                    x_num, 
                    x_cat, 
                    concat=False) -> np.ndarray:
        '''
        unnormalize maps data into original space, which contains str type
        '''
        if isinstance(x_num, torch.Tensor):
            x_num = x_num.detach().cpu().numpy()
            x_cat = x_cat.detach().cpu().numpy()
        x_num = x_num * (self.stds + EPSILON) + self.means

        start = 0
        if len(self.cat_cols) > 0:
            cat_ret = []
            for col in self.cat_cols:
                cat_len = len(self.cat_dict[col])
                idx = np.argmax(x_cat[:, start:start+cat_len], axis=-1)
                cat_ret.append(self.cat_dict[col][idx].reshape(-1, 1))
                start += cat_len
            x_cat = np.concatenate(cat_ret, axis=-1)
        else:
            x_cat = np.empty((x_num.shape[0], 0))
            
        if concat:
            return np.concatenate([x_num, x_cat], axis=-1)
        else:
            return x_num, x_cat 
    
    
class MinMaxNormalizer:
    '''
        normalizes to zero mean and unit variance
    '''

    def __init__(self, data, cat_cols):
        self.num_cols = [col for col in data.columns if col not in cat_cols]
        self.cat_cols = cat_cols
        self.cat_dict = {cat:data[cat].dropna().unique() for cat in self.cat_cols}    
        self.cat_len = sum([len(self.cat_dict[cat]) for cat in cat_cols])
        self.maxs = data[self.num_cols].max(axis=0).values
        self.mins = data[self.num_cols].min(axis=0).values
        self.means = data[self.num_cols].mean(axis=0).values
        self.normed_len = len(self.num_cols) + sum([len(self.cat_dict[col]) for col in self.cat_cols])
        self.columns = self.num_cols + self.cat_cols
    
    def normalize(self, x_num, x_cat, concat=False):
        # x_num
        if torch.is_tensor(x_num):
            device = x_num.device
            num_mask = (1 - torch.isnan(x_num)).to(device).astype(torch.float32)
            x_num[torch.isnan(x_num)] = torch.from_numpy(self.means).to(self.device)[torch.isnan(x_num).any(dim=0)] # fillna with column means
            x_num = (x_num.cpu().numpy() - self.mins) / (self.maxs - self.mins + EPSILON)
            x_num = torch.as_tensor(x_num, device=device, dtype=torch.float32)
            x_num = x_num * 2 - 1
            
            if len(self.cat_cols) > 0:
                cat_mask_original = (1-torch.isnan(x_cat)).to(device).astype(torch.float32)
                x_cat_ret = []
                cat_mask_ret = []
                device = x_cat.device
                for i, col in enumerate(self.cat_cols):           
                    cur = x_cat[:, i].cpu().numpy().reshape(-1, 1)
                    cur[np.isnan(cur)] = cur[0, 0] # fill na with 0th item
                    cur = np.repeat(cur, axis=-1, repeats=len(self.cat_dict[col]))
                    x_cat_ret.append((cur == self.cat_dict[col]))
                    cat_mask_ret.append(cat_mask_original[:, i].cpu().numpy().reshape(-1, 1), axis=-1, repeats=len(self.cat_dict[col]))
                      
                x_cat = np.concatenate(x_cat_ret, axis=-1)
                x_cat = torch.from_numpy(x_cat).to(device).astype(torch.float32)
                cat_mask = np.concatenate(cat_mask, axis=-1)
                cat_mask = torch.from_numpy(cat_mask).to(device).astype(torch.float32)
            else:
                x_cat = torch.empty((x_num.shape[0], 0))
                cat_mask = torch.empty((x_num.shape[0], 0))
                        
            if concat:
                return torch.cat([x_num, x_cat], dim=-1).astype(torch.float32), torch.cat([num_mask, cat_mask], dim=-1).astype(torch.float32)
            else:
                return x_num, x_cat, num_mask, cat_mask
            
        elif isinstance(x_num, np.ndarray):
            num_mask = 1 - np.isnan(x_num)
            x_num = np.where(np.isnan(x_num), self.means, x_num) # fillna with column mean
            x_num =  (x_num - self.mins + EPSILON) / (self.maxs - self.mins + EPSILON)
            x_num = x_num * 2 - 1
        
            if len(self.cat_cols) > 0:       
                cat_mask_original = 1-np.isnan(x_cat)
                x_cat_ret = []
                cat_mask = []
                for i, col in enumerate(self.cat_cols):
                    cur = x_cat[:, i].reshape(-1, 1)
                    cur[np.isnan(cur)] = cur[0, 0] # fill na with 0th item
                    cur = np.repeat(cur, axis=-1, repeats=len(self.cat_dict[col]))
                    cur = (cur == self.cat_dict[col]).astype(np.float32)
                    x_cat_ret.append(cur)
                    cat_mask.append(np.repeat(cat_mask_original[:, i].reshape(-1, 1), axis=-1, repeats=len(self.cat_dict[col])))
                    
                x_cat = np.concatenate(x_cat_ret, axis=-1)
                cat_mask = np.concatenate(cat_mask, axis=-1)
            else:
                x_cat = np.empty((x_num.shape[0], 0))
                cat_mask = np.empty((x_num.shape[0], 0))
            
            if concat:
                return np.concatenate([x_num, x_cat], axis=-1).astype(np.float32), np.concatenate([num_mask, cat_mask], axis=-1)
            else:
                return x_num, x_cat, num_mask, cat_mask
        else:
            raise NotImplementedError

    def unnormalize(self, 
                    x_num, 
                    x_cat, 
                    concat=False) -> np.ndarray:
        '''
        unnormalize maps data into original space, which contains str type
        '''
        if isinstance(x_num, torch.Tensor):
            x_num = x_num.detach().cpu().numpy()
            x_cat = x_cat.detach().cpu().numpy()
        x_num = x_num.clip(-1, 1)
        x_num = (x_num + 1) / 2
        x_num = x_num *  (self.maxs - self.mins + EPSILON) + self.mins - EPSILON

        start = 0
        if len(self.cat_cols) > 0:
            cat_ret = []
            for col in self.cat_cols:
                cat_len = len(self.cat_dict[col])
                idx = np.argmax(x_cat[:, start:start+cat_len], axis=-1)
                cat_ret.append(self.cat_dict[col][idx].reshape(-1, 1))
                start += cat_len
            x_cat = np.concatenate(cat_ret, axis=-1)
        else:
            x_cat = np.empty((x_num.shape[0], 0))
            
        if concat:
            return np.concatenate([x_num, x_cat], axis=-1)
        else:
            return x_num, x_cat 
    
    
if __name__ == '__main__':
    import pandas as pd
    data = pd.DataFrame({
        'a':[0,0,np.nan,1],
        'aa':[1,2,np.nan,0],
        # 'aaa':['Amy', 'Bob', 'Cat', 'Cat'],
        # 'aaaa':['ICLR', 'ICML', 'AAAI','ICLR'],
        'b':[2,3,4,2.5],
        'bb':[1,2,3,4]
    })
    # data = pd.DataFrame({
    #     'a':['ICLR'],
    #     'b':[2.5],
    #     'bb':[4]
    # })
    # print(data)
    cat_cols = ['a']
    num_cols = [col for col in data if col not in cat_cols]
    print(data[num_cols+cat_cols])
    
    norm = MinMaxNormalizer(data, cat_cols=cat_cols)
    x_num, x_cat, num_mask, cat_mask = norm.normalize(data[num_cols].values, data[cat_cols].values)
    # print(np.concatenate([x_num, x_cat], axis=-1))
    # print(x_num)
    
    x_num, x_cat, num_mask, cat_mask = torch.from_numpy(x_num), torch.from_numpy(x_cat), torch.from_numpy(num_mask), torch.from_numpy(cat_mask)
    print(norm.unnormalize(x_num, x_cat, concat=True)) 
    print('num encode', x_num)
    print('cat encode', x_cat)
    print('num_mask', num_mask)
    print('cat_mask', cat_mask)

    # data = pd.DataFrame({'A':[1,np.nan,3.1, 2.2, 1.9], 'B':[0, np.nan,1,1,0]})
    # print(data)
    # dummy_variables = set([col for col in data.columns if data[col].unique().shape[0] < 32])
    # # norm = Normalizer(data)
    # # print(norm.normalize(data))
    # print(pd.get_dummies(data, columns=['B']))
    
