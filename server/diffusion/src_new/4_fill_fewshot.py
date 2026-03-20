'''
    step 1: 使用fill对原始数据集进行补全
        使用时要显式指出fill_path:
        python src/1_fill.py --fill_path data/train_1020/train_1020_10.csv
'''
import numpy as np
import pandas as pd
import torch
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader

from src_new.module.config import *
from src_new.module.data_utils import PopulationDataset
from src_new.module.normalizer import MinMaxNormalizer
from src_new.module.ddpm import DDPM

if __name__ == "__main__":
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        
    raw_data_path = 'data_fewshot/pkdb_final.csv'
        
    np.random.seed(args.seed)
    train_dfs = [pd.read_csv(path, index_col=None) for path in args.train_paths]
    joint_columns = []
    for df in train_dfs:
        joint_columns += df.columns.tolist()
    joint_columns = list(set(joint_columns))
    train_df = pd.concat([df.reindex(columns=joint_columns) for df in train_dfs], axis=0)
    cat_cols = []
    for dataset in args.datasets:
        cat_cols += CAT_COL_MAP[dataset]
    cat_cols = list(set(cat_cols))
    normalizer = MinMaxNormalizer(train_df, cat_cols=cat_cols)
    train_df_normed, mask = normalizer.normalize(x_num=train_df[normalizer.num_cols].values,
                                                 x_cat=train_df[normalizer.cat_cols].values, 
                                                 concat=True)
    train_loader = DataLoader(PopulationDataset(train_df_normed, mask), batch_size=256)
    
    logger = SummaryWriter(args.log_path) 
    model = DDPM(input_dim=normalizer.normed_len,  
                 hidden_dim=args.hidden_dim,
                 n_steps=args.n_steps,
                 extra_steps=args.extra_steps,
                 device=args.device,)
    model.ddpm_train(num_epochs=args.num_epoch, 
                     train_loader=train_loader, 
                     save_path=args.save_model_path, 
                     device=args.device, 
                     logger=logger,
                     reset_epoch=args.reset_epoch, 
                     reset_beta=args.reset_beta)
        
    args.fill_path = raw_data_path
    raw = pd.read_csv(args.fill_path, index_col=None)
    raw = raw.replace(" ", np.nan)
    # data_to_fill = data_to_fill.replace("3,51", 3.51)
    args.period = 49
    fill_cols = ['HB', 'Cr', 'TC', 'TPR', 'ALT', 'DBIL', 'RBC', 'organ_kidney_GFR', 'AST', 'MHB', 'temp', 'pulse', 'MCV', 'diastolic', 'systolic', 'TBIL', 'TG']
    raw_flag = pd.DataFrame()
    data_to_fill = pd.DataFrame()
    raw['flag'] = 0
    for i in raw["ID"].unique():
        raw_one = raw[raw["ID"].isin([i])]
        raw_one.loc[:,"flag"] = i
        fill_one = pd.concat([raw_one.head(5), pd.DataFrame(columns=fill_cols)], sort=False)
        fill_one.loc[:,"flag"] = i
        raw_flag = pd.concat([raw_flag, raw_one],axis=0)
        data_to_fill = pd.concat([data_to_fill,fill_one],axis=0)
    input_raw = data_to_fill[normalizer.columns+["flag"]]    
    input_normed, mask = normalizer.normalize(x_num=input_raw[normalizer.num_cols].values.astype(float),
                                              x_cat=input_raw[normalizer.cat_cols].values.astype(float), 
                                              concat=True)
    output_normed = model.fill(input_normed, mask=mask)
    fill = normalizer.unnormalize(x_num=output_normed[:, :len(normalizer.num_cols)],
                                  x_cat=output_normed[:, len(normalizer.num_cols):],
                                  concat=True)
    filled_data_flag = pd.DataFrame(data=fill, columns=normalizer.num_cols+normalizer.cat_cols).reindex(columns=input_raw.columns)
    filled_data_flag['flag'] = data_to_fill['flag'].values
    # filled_data_flag = pd.concat([filled_data_flag,data_to_fill.reset_index()[["flag"]]],axis=1)
    final_filled = pd.DataFrame()
    for start in range(0, filled_data_flag.shape[0]-1, 5):
        end = start + 4
        print(start)
        filled_one = filled_data_flag.loc[start:end, :].mean()
        filled_one_T = pd.DataFrame(filled_one.values).transpose()
        final_filled = pd.concat([final_filled,filled_one_T],axis=0)
    final_filled.columns = filled_data_flag.columns.to_list()
    raw_flag = raw_flag.dropna(axis=1,how='all')
    skin_col = raw_flag.columns.tolist()
    fill_final_col = final_filled.columns.tolist()
    for col in fill_final_col:
        if col in skin_col:
            skin_col.remove(col)
    filled_merge = pd.merge(raw_flag[skin_col+["flag"]],final_filled.reset_index().drop(["index"],axis=1)[fill_final_col],on="flag",how = "left")
    filled_merge = filled_merge.drop(["flag"],axis=1)
    filled_merge.to_csv(os.path.join(args.fill_path.replace('.csv', '') + '-DDPM-fill.csv'), index=None)



    # data_to_fill = pd.read_csv(args.fill_path, index_col=None)
    # data_to_fill = data_to_fill.replace(" ", np.nan)
    # data_to_fill = data_to_fill.replace("3,51", 3.51)

    # columns = normalizer.columns_before
    # data_to_fill = pd.concat([data_to_fill, pd.DataFrame(columns=['HB', 'Cr', 'TC', 'TPR', 'ALT', 'DBIL', 'RBC', 'organ_kidney_GFR', 'AST', 'MHB', 'temp', 'pulse', 'MCV', 'diastolic', 'systolic', 'TBIL', 'TG'])], sort=False)
    # filled_data = model.fill(data_to_fill[columns])
    # data_to_fill[columns] = filled_data
    # data_to_fill.to_csv(os.path.join(args.fill_path.replace('.csv', '') + '-DDPM-fill.csv'), index=None)
    
    # cols = pd.read_csv(os.path.join(args.log_path, 'input.csv'), index_col=None).columns
    # raw  = pd.read_csv(args.fill_path, index_col=None)
    # # raw = raw.replace(" ", np.nan)
    
    # raw =  pd.concat([raw, pd.DataFrame(columns=['HB', 'Cr', 'TC', 'TPR', 'ALT', 'DBIL', 'RBC', 'organ_kidney_GFR', 'AST', 'MHB', 'temp', 'pulse', 'MCV', 'diastolic', 'systolic', 'TBIL', 'TG'])], sort=False)
    # # raw = raw.replace("3,51", 3.51)
    # # raw["TC"] = raw["TC"].astype("float32")

    # fill = pd.read_csv(args.fill_path.replace('.csv', '-DDPM-fill.csv'), index_col=None)
    
    # mask = pd.DataFrame(data=(1. - raw.isna().values).astype(np.float32), columns=raw.columns)
    # # mask = mask[cols]
    # # IDs = list(set(raw['ID'].values.tolist()))
    
    # for start in range(0, raw.shape[0], 145):
    #     end = start + 144
    #     raw.loc[start:end, cols] = fill.loc[start:end, cols].mean() * (1-mask) + raw.loc[start:end, cols].fillna(0) * mask
    
    # fill = raw
    # # fill['human_sex'] = fill['human_sex'].apply(lambda x: round(x))
    
    # fill.to_csv(args.fill_path.replace('.csv', '-DDPM-fill-final.csv'), index=None)