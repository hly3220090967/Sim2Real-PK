import argparse
import pandas as pd
import numpy as np
import random 
import copy
import sys
sys.path.append('.')
from drug_config import *

# 判断一个患者是否存在并用药物（concomitant medication）
def has_concomitant_medication(drug_vector, concomitant_medication):
    return any(drug_vector[drug] == 1 for drug in concomitant_medication)

def generate_ske_data(pk_path: str,
                      dose_cov_path: str,
                      output_ske_path: str,
                      output_pk_cov_path: str,
                      output_train_path: str,
                      output_valid_path: str,
                      pop_num: int = 5,
                      random_seed: int = 42,
                      time_step: int = 1) -> None:
    random.seed(random_seed)
    pk_data = pd.read_csv(pk_path)
    cov_data = pd.read_csv(dose_cov_path)
    cov_data["dose_time"] = cov_data["dose_time"].astype(float)
    cov_lst = list(COVARIATE_CONFIG.keys())
    pk_cov_data = pd.merge(pk_data, cov_data, left_on=['ID','time'], right_on=['ID','dose_time'], how='left')
    pk_cov_data.drop_duplicates(subset=['ID', 'time'], inplace=True)
    pk_cov_data[['dose','duration']] = pk_cov_data[['dose','duration']].fillna(0)
    pk_cov_data[cov_lst] = pk_cov_data[cov_lst].fillna(method="ffill")
    pk_cov_data.reset_index(drop=True, inplace=True)
    pk_cov_data.drop(columns=['dose_time','dose_number','interval'], inplace=True)
    result = []
    pk_cov_result = []
    for id in cov_data["ID"].unique():
        pk_cov_data_id = pk_cov_data[pk_cov_data['ID'] == id].reset_index(drop=True)
        dose = pk_cov_data_id['dose'].values
        dose_time_pos = np.where(pk_cov_data_id['dose']!=0)[0]
        dose_cumu = np.zeros(len(pk_cov_data_id))
        for i in range(0, len(pk_cov_data_id)):
            dose_cumu[i] = dose_cumu[i-1] + dose[i]
        pk_cov_data_id.loc[:, "dose_cumu"] = dose_cumu
        dose_time = np.zeros_like(pk_cov_data_id['time'].values, dtype=float)
        time_array = pk_cov_data_id['time'].values
        if len(dose_time_pos) > 0:
            for i in range(len(dose_time_pos)):
                if i == len(dose_time_pos) - 1:
                    dose_begin_pos, dose_end_pos = dose_time_pos[i], len(time_array)
                else:
                    dose_begin_pos, dose_end_pos = dose_time_pos[i], dose_time_pos[i + 1]
                start_time = time_array[dose_begin_pos]
                dose_time[dose_begin_pos:dose_end_pos] = time_array[dose_begin_pos:dose_end_pos] - start_time
        # 对第一个窗口之前补充一个dose_time中的最大值，甚至再用最大值乘以1.5，以表示在这之前药物已经完全清除
        fill_value = 100
        dose_time[0] = fill_value
        pk_cov_data_id.loc[:, 'dose_time'] = dose_time
        pk_cov_result.append(pk_cov_data_id)
    final_output = pd.concat(result, ignore_index=True)
    final_output.to_csv(output_ske_path, index=False)
    pk_cov_data_all = pd.concat(pk_cov_result, ignore_index=True)
    pk_cov_data_all.to_csv(output_pk_cov_path, index=False)
    unique_ids = final_output['ID'].unique()
    train_ids = random.sample(list(unique_ids), k=int(len(unique_ids) * 0.8))
    train_data = final_output[final_output['ID'].isin(train_ids)].reset_index(drop=True)
    valid_ids = list(set(unique_ids) - set(train_ids))
    valid_data = final_output[final_output['ID'].isin(valid_ids)].reset_index(drop=True)
    train_data.to_csv(output_train_path, index=False)
    valid_data.to_csv(output_valid_path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pk", type=str, default='data/dara/simulated_data/generate_PK.csv')
    parser.add_argument("--dose-cov", dest="dose_cov", type=str, default='data/dara/simulated_data/generate_dose_cov.csv')
    parser.add_argument("--out-ske", type=str, default='data/dara/simulated_data/generate_ske_data.csv')
    parser.add_argument("--out-pk-cov", type=str, default='data/dara/simulated_data/generate_ske_pk_cov.csv')
    parser.add_argument("--out-train", type=str, default='data/dara/simulated_data/generate_ske_train.csv')
    parser.add_argument("--out-valid", type=str, default='data/dara/simulated_data/generate_ske_valid.csv')
    parser.add_argument("--pop-num", type=int, default=5)
    parser.add_argument("--time_step", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    time_step = TIME_SERIES_CONFIG["step"]
    generate_ske_data(args.pk, args.dose_cov, args.out_ske, args.out_pk_cov, args.out_train, args.out_valid, args.pop_num, args.seed,time_step)
