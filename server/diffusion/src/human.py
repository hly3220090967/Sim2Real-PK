
'''
    step 1: 使用fill对原始数据集进行补全
        使用时要显式指出fill_path:
        python src/1_fill.py --fill_path data/train_1020/train_1020_10.csv
sv
'''
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.tensorboard import SummaryWriter

from config import *
from common.data_utils import get_data, load_k_fold_datasets
from module.ensemble import EnsembleModels
from algorithm.baselines import *

from matplotlib import pyplot as plt
import seaborn as sns

INPUT = {"human_age": 60, "human_sex": 1, "human_weight": 78, "human_height" : 179, "human_albumin" : 30, "human_hct" : 25, "temp" : 37, "pulse" : 88, 
         "systolic" : 80, "diastolic": 90, "RBC": 3.98, "HB": 100, "MCV" : 100, "MHB": 30, "TBIL": 20, "TPR": 100, 
         "ALT": 80, "AST": 90, "Cr": 100, "DBIL": 25, "TC": 15, "TG": 15}

if __name__ == "__main__":
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        
    raw_data_path = 'diffusion/data/huamn_features.csv'#待补充数据集
        
    np.random.seed(args.seed)
    args.datasets = ['pksim_5000.csv', 'lab_726.csv'] #既定训练数据集
    args.predict = True
    args.pretrain = True
    args.fill_path = raw_data_path
    train_data, normalizer = get_data(args)

    model = EnsembleModels(args, normalizer, args.device)

    template_data_path = 'diffusion/data_fewshot/pkdb_final.csv' # 'data_skin/test/population_unfilled.csv'
    df = pd.read_csv(template_data_path)

    # Keep only the first line (row)
    data_to_fill = df.iloc[[0]]

    for key in INPUT.keys():
        if key in data_to_fill.index:
            INPUT[key] = data_to_fill[key]

    # data_to_fill = pd.DataFrame(INPUT)
    columns = normalizer.columns_before
    filled_data = model.fill(data_to_fill[columns])
    # filled_data_flag = pd.concat([filled_data, data_to_fill.reset_index()[["flag"]]],axis=1)
    # final_filled = pd.DataFrame()
    # raw = data_to_fill
    # fill_cols = ['HB', 'Cr', 'TC', 'TPR', 'ALT', 'DBIL', 'RBC', 'organ_kidney_GFR', 'AST', 'MHB', 'temp', 'pulse', 'MCV', 'diastolic', 'systolic', 'TBIL', 'TG']
    
    # raw_flag = filled_data
    # skin_col = raw_flag.columns.tolist()
    # fill_final_col = final_filled.columns.tolist()
    # for col in fill_final_col:
    #     if col in skin_col:
    #         skin_col.remove(col)
    # filled_merge = pd.merge(raw_flag[skin_col+["flag"]],final_filled.reset_index().drop(["index"],axis=1)[fill_final_col],on="flag",how = "left")
    # filled_merge = filled_merge.drop(["flag"],axis=1)
    # filled_merge = filled_merge.sort_values(by=['ID','time'], ascending=True)
    filled_data["human_sex"] = filled_data["human_sex"].apply(lambda x: 1 if x>0.5 else 0)
    filled_data.to_csv(os.path.join(args.fill_path.replace('.csv', '') + '-DDPM-fill.csv'), index=None)
