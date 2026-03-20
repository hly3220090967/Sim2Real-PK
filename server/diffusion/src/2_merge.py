'''
    step 2: 补全完毕后, 若补前拆分了数据, 则使用此文件进行合并
'''
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--partition_path', type=str, default='data/valid_1016/valid_1016.csv')
parser.add_argument('--period', type=int, default=145)
parser.add_argument('--n_partitions', type=int, default=10)

if __name__ == "__main__":
    # raw = 'data/train_MMF/train_MMF.csv'
    # raw = 'data/valid_1016/valid_1016.csv'
    args = parser.parse_args()
    raw = args.partition_path
    ret = []
    with tqdm(total=args.n_partitions+1) as pbar:
        for i in range(args.n_partitions+1):
            data_path = raw.replace('.csv', f'_{i}-DDPM-fill.csv')
            if os.path.exists(data_path):
                df = pd.read_csv(data_path, index_col=None)
                ret.append(df)
            
            pbar.update(1)
            
    res = pd.concat(ret, axis=0)
    res.to_csv(raw.replace('.csv', '_result.csv'), index=None)