'''
    step 1: 使用fill对原始数据集进行补全
        使用时要显式指出fill_path:
        python src/1_fill.py --fill_path data/train_1020/train_1020_10.csv
sv
'''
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
from common.visual_utils import plot_heatmaps, plot_distributions

if __name__ == "__main__":
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        
    for drug in [0,3,4,35]:
        for kfold in range(0,5):
            input = f"data_kfold/{drug}/{drug}_valid_data_{kfold}.csv"
            output = f"data_kfold/{drug}/{drug}_valid_data_{kfold}_simul.csv"
            raw_data_path = input
                
            np.random.seed(args.seed)
            args.datasets = ['pksim_5000.csv', 'lab_726.csv']
            args.predict = True
            args.pretrain = True
            args.model_path = os.path.join('models', 'DDPM')
            args.fill_path = raw_data_path
            train_data, normalizer = get_data(args)
            logger = SummaryWriter(args.log_path) 
            model = EnsembleModels(args, normalizer, args.device)
            raw = pd.read_csv(args.fill_path, index_col=None)
            raw = raw.replace(" ", np.nan)
            population_columns = ["human_ven_vol", "human_art_vol",
                        "organ_x_bone_blood", "organ_x_bone_vol", "organ_x_brain_vol", "organ_x_brain_blood", "organ_x_fat_vol", 
                        "organ_x_fat_blood", "organ_x_gonad_vol", "organ_x_gonad_blood", "organ_x_heart_vol", 
                        "organ_x_heart_blood", "organ_kidney_vol", "organ_kidney_GFR", "organ_kidney_blood", "organ_lumen_sto_dr", 
                        "organ_lumen_sto_GET", "organ_lumen_sto_alpha", "organ_lumen_sto_beta", "organ_lumen_sto_length", 
                        "organ_lumen_sto_pr", "organ_sto_vol", "organ_sto_blood", "organ_lumen_si_GET", 
                        "organ_si_vol", "organ_si_blood", "organ_lumen_li_GET", "organ_li_vol", "organ_li_blood", 
                        "organ_liver_vol", "organ_liver_blood", "organ_lung_vol", "organ_lung_blood", "organ_x_muscle_vol", 
                        "organ_x_muscle_blood", "organ_n_pancreas_vol", "organ_n_pancreas_blood", "human_por_vol", "organ_x_skin_vol", 
                        "organ_x_skin_blood", "organ_n_spleen_vol", "organ_n_spleen_blood"]
            raw[population_columns] = np.nan
            raw = raw[raw["formulation"]==1]
            # data_to_fill = data_to_fill.replace("3,51", 3.51)
            args.period = 145
            columns = normalizer.columns_before
            fill_cols = ['HB', 'Cr', 'TC', 'TPR', 'ALT', 'DBIL', 'RBC', 'organ_kidney_GFR', 'AST', 'MHB', 'temp', 'pulse', 'MCV', 'diastolic', 'systolic', 'TBIL', 'TG']
            raw_flag = pd.DataFrame()
            data_to_fill = pd.DataFrame()
            for i in raw["ID"].unique():
                raw_one = raw[raw["ID"].isin([i])]
                raw_one.loc[:,"flag"] = i
                fill_one = pd.concat([pd.DataFrame(np.repeat(raw_one.head(1).values,500,axis=0),columns=raw_one.columns), pd.DataFrame(columns=fill_cols)], sort=False)
                fill_one.loc[:,"flag"] = i
                fill_one.loc[:,"flag_rep"] = range(0,500)
                raw_flag = pd.concat([raw_flag,raw_one],axis=0)
                data_to_fill = pd.concat([data_to_fill,fill_one],axis=0)
            filled_data = model.fill(data_to_fill[columns+["flag","flag_rep"]])
            filled_data_flag = pd.concat([filled_data,data_to_fill.reset_index()[["flag","flag_rep"]]],axis=1)
            # final_filled = pd.DataFrame()
            # for start in range(0, filled_data_flag.shape[0]-1, 5):
            #     end = start + 4
            #     print(start)
            #     filled_one = filled_data_flag.loc[start:end, :].mean()
            #     filled_one_T = pd.DataFrame(filled_one.values).transpose()
            #     final_filled = pd.concat([final_filled,filled_one_T],axis=0)
            # final_filled.columns = filled_data_flag.columns.to_list()
            # raw_flag = raw_flag.dropna(axis=1,how='all')
            skin_col = raw_flag.columns.tolist()
            fill_final_col = filled_data_flag.columns.tolist()
            for col in fill_final_col:
                if col in skin_col:
                    skin_col.remove(col)
            filled_merge = pd.merge(raw_flag[skin_col+["flag"]],filled_data_flag.reset_index().drop(["index"],axis=1)[fill_final_col],on="flag",how = "inner")
            filled_merge = filled_merge.sort_values(by=["ID","flag_rep","period","time"],ascending=True)
            filled_merge = filled_merge.reset_index()
            filled_merge["ID"] = filled_merge.apply(lambda x:float(str(x["ID"])+str(x["flag_rep"])),axis=1)
            filled_merge = filled_merge.drop(["flag","flag_rep","index"],axis=1)
            filled_merge.to_csv(output, index=None)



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