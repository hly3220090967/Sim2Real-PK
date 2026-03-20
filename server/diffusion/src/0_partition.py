'''
    step 0: 数据集过大时, 使用该文件对数据集进行划分
'''
import numpy as np
import pandas as pd
from tqdm import tqdm
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--partition_path', type=str, default='data/train_1127_skeleton/multidrug-1.csv')
parser.add_argument('--period', type=int, default=145)
parser.add_argument('--n_partitions', type=int, default=10)


if __name__ == "__main__":
    args = parser.parse_args()
    raw = args.partition_path
    period = args.period
    n_partitions = args.n_partitions
    
    raw_df = pd.read_csv(raw, index_col=None)
    interval = raw_df.shape[0] // (n_partitions*period) * period
    id = 0
    for start in range(0, raw_df.shape[0], interval):
        end = min(start+interval, raw_df.shape[0])
        df = raw_df[start:end]
        save_path = raw.replace('.csv', f'_{id}.csv')
        df.to_csv(save_path, index=None)
        print(f"{start}-{end} saved at {save_path}")
        id += 1

    
            