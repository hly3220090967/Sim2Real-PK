'''
    step 3:将生成的数据拆分为train和valid数据集
'''
import numpy as np
import pandas as pd
from tqdm import tqdm
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--split_path', type=str, default='/home/ubuntu/hanluyao/data_preprocess/diffusion/data_tac/tac_50_mice_cart.csv')

if __name__ == "__main__":
    # raw = 'data/train_1024/train_1024_result.csv'
    # raw = 'data/valid_1016/valid_1016.csv'
    args = parser.parse_args()
    raw = args.split_path
    raw_df = pd.read_csv(raw, encoding='latin-1')
#     kps = ["Kp_Bone",
#             "Kp_Brain", "Kp_Fat", "Kp_Gonads", "Kp_Heart", "Kp_Kidney", 
#             "Kp_Stomach", "Kp_SmallIntestine", "Kp_LargeIntestine", 
#             "Kp_Periportal", "Kp_Pericentral", "Kp_Lung", "Kp_Muscle",
#             "Kp_Pancreas", "Kp_Skin", "Kp_Spleen"]
#     raw_df = pd.concat([raw_df, pd.DataFrame(columns=kps)])
#     raw_df[kps] = 1

    #skeleton
    # raw_df.drop('organ_kidney_GRF', axis=1, inplace=True)
    
    # random stratified "compound" "population" "action"
    stratified_on = "ID"
    stratified = np.unique(raw_df[stratified_on].values)
    valid = np.random.choice(stratified, size=int(stratified.shape[0] * 0.2), replace=False)
    valid_df = raw_df[raw_df[stratified_on].isin(valid)]
    valid_df.to_csv(raw.replace('.csv', '_valid.csv'), index=None)
    train_df = raw_df[~raw_df[stratified_on].isin(valid)]
    train_df.to_csv(raw.replace('.csv', '_train.csv'), index=None)
    
    #fixed stratified "period"
    # stratified_on = "period"
    # stratified = np.unique(raw_df[stratified_on].values)
    # valid_df = raw_df[~raw_df[stratified_on].isin([2])]
    # valid_df.to_csv(raw.replace('.csv', '_valid.csv'), index=None)
    # train_df = raw_df[raw_df[stratified_on].isin([2])]
    # train_df.to_csv(raw.replace('.csv', '_train.csv'), index=None)