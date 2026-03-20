import os
import numpy as np
import copy
import argparse
import numpy as np
import pandas as pd
import h5py
from typing import Any, Dict,Tuple, List, Optional, Union
import random

from evaluate.rollout import vb2_skeleton_rollout
# from data_utils.split_data import kfold_split_data
from revive.utils.common_utils import save_h5
# from diffusion.generate import generate
def kfold_split_data(data: pd.DataFrame, 
                     split_id: str='MW', 
                     valid_ratio: Optional[int] = None, 
                     split_num: int = 5) -> Union[Tuple[pd.DataFrame, pd.DataFrame], List[pd.DataFrame]]:
    """divide data into train_data and valid_data according to the split_ratio.

    Args:
        data (pd.DataFrame): data
        split_id (str, optional): decides which column represents the subject id. The same person must be in the same dataset. Defaults to 'id'.
        split_ratio (int, optional): |train_data| = int(|data| * (1 - split_ratio)),  |valid_data| = int(|data| * split_ratio) . Defaults to 0.2.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: (train_data, valid_data)
    """
    
    subject = set(data[split_id].values)
    
    subject_num = len(subject)
    
    if valid_ratio is not None:
        valid_num = int(subject_num * valid_ratio)
        train_num = subject_num - valid_num
        
        train_id = np.random.choice(list(subject), size=train_num, replace=False)
        valid_id = subject - set(train_id)
        
        train_data = data[data[split_id].isin(train_id)]
        valid_data = data[data[split_id].isin(valid_id)]
        
        return [train_data], [valid_data]
    else:
        valid_data_lst = []
        train_data_lst = []
        subject_lst = list(subject)
        np.random.shuffle(subject_lst)
        
        for i in range(split_num):
            begin = (subject_num // split_num) * i
            end= (subject_num // split_num) * (i + 1) if i < split_num - 1 else subject_num
            data_id = subject_lst[begin: end]
            valid_data_lst.append(data[data[split_id].isin(data_id)])
            train_data_lst.append(data[~data[split_id].isin(data_id)])
            
        return train_data_lst, valid_data_lst

def save_h5(filename: str,
            data: Dict[str, np.ndarray]):
    """
    Loading npz file

    Args:
        filename(str): output *.h5 file path
    Return:
        output file
    """

    with h5py.File(filename, 'w') as f:
        for k, v in data.items():
            f[k] = v

EPSILON = 1E-8

dose_range = np.linspace(0, 0.005, 100)


def fill_concentration(data: pd.DataFrame) -> pd.DataFrame:
    conc =  ["art_p", "bon_pa", "bra_pa", "fat_pa", "gon_pa", "hea_pa", "kid_pa", "sto_pa", 
        "sma_p", "lar_p", "livpo_p", "lun_pa", "mus_pa", "pan_pa",	"por_p", "ski_pa", "spl_pa"] + \
        ["ven_bc", "art_bc", "bon_bc", "bra_bc", "fat_bc", "gon_bc", "hea_bc", "kid_bc", "sto_bc", 
        "sma_bc", "lar_bc", "livpo_bc", "lun_bc", "mus_bc", "pan_bc", "por_bc", "ski_bc", "spl_bc"] + \
        ["bon_ic", "bra_ic", "fat_ic", "gon_ic", "hea_ic", "kid_ic", "sto_ic", "sma_ic", "lar_ic", 
        "livpo_ic", "lun_ic", "mus_ic", "pan_ic", "ski_ic", "spl_ic"] + \
        ["bon_is", "bra_is", "fat_is", "gon_is", "hea_is", "kid_is", "sto_is", "sma_is", "lar_is", 
        "livpo_is", "lun_is", "mus_is", "pan_is", "ski_is", "spl_is"] + \
        ["gb", "urine", "feces", "sal_sa"] + \
        ["lum_dn_ab", "lum_uj_ab", "lum_lj_ab", "lum_ui_ab", "lum_li_ab", "lum_cm_ab", "lum_ca_ab",
        "lum_ct_ab",	"lum_cd_ab", "lum_cs_ab", "lum_rm_ab"] + \
        ["lum_sto", "lum_dn", "lum_uj", "lum_lj", "lum_ui", "lum_li", "lum_cm", "lum_ca", "lum_ct", 
        "lum_cd", "lum_cs",	"lum_rm"] + \
        ["f_cm", "f_ca", "f_cd", "f_cs", "f_ct", "f_dn", "f_li", "f_lj", "f_rm", "f_sto", "f_ui", 
        "f_uj", "f_tab"]

    for conc_name in conc: 
        data[conc_name] = np.zeros_like(data["dose"].values)
    data = data.reset_index().drop(["index"],axis=1)    
    data["timestep"] = (data["time"] // data["time"][1] - data["time"][0]).values.reshape(-1, 1)
    data["skin_ven_p"] = data["ven_p"]
    
    return data


def interpolation_ratio(H5_data):
    index = H5_data['index'][:-1]
    index.insert(0, 0)

    rollout_length_list = [j - i for i, j in zip(index, H5_data["index"])]
    pd_data = None
    for i, idx in enumerate(H5_data["index"]):
        idx_data = H5_data["ven_p"][H5_data["index"][i - 1] : idx] if idx != H5_data["index"][0] else H5_data["ven_p"][0: idx]
        horizon = rollout_length_list[i]
        idx_value = copy.deepcopy(idx_data)

        for t in range(horizon):
            if np.isnan(idx_value[0][0]):
                idx_value[t] = 0
            if np.isnan(idx_value[horizon - 1][0]):
                idx_value[horizon-1] = 0
            
            if np.isnan(idx_value[t][0]):
                interval = 1
                
                while np.isnan(idx_value[t + interval][0]):
                    interval += 1
                
                next_valid = idx_value[t + interval]
                last_valid = idx_value[t - 1]
                diff = next_valid - last_valid
                linear = next_valid == 0 or last_valid == 0
                if diff >= 0: 
                    idx_value[t] = (next_valid - last_valid) / (interval + 1) + last_valid
                else:
                    if linear :
                        next_valid += 1e-10
                        last_valid += 1e-10
                    idx_value[t] = \
                    np.exp(np.log(last_valid) + (np.log(next_valid) - np.log(last_valid)) / (interval + 1))
            else:
                idx_value[t] = idx_value[t]

        pd_data = idx_value if pd_data is None else np.concatenate([pd_data, idx_value], axis=0)
    H5_data["skin_ven_p"] = H5_data["ven_p"]
    H5_data["ven_p"] = pd_data
    return H5_data

            
    
def get_dict_data(pd_data):
    # delete the one point trajectory
    # start_id = np.where(pd_data['time'] == 0)[0]
    # del_id = [i for i,j in zip(start_id[:-1], start_id[1:]) if j-i == 1]
    # if len(del_id) > 0:
    #     pd_data = pd_data.drop(del_id, axis=0)
    #     pd_data.reset_index(inplace=True, drop=True)  

    # start_id = np.where(pd_data['time'] == 0)[0]    
    pd_data.reset_index(inplace = True, drop = True)
    # pd_data["dose"] = pd_data["dose"].apply(lambda x: 4e-5 if x !=0 else x)
    
    start_id = np.where(pd_data['time'] == 0)[0]    
    index = list(start_id[1:])
    index.append(pd_data.shape[0])
    pd_data["dose"] = pd_data["dose_kg"]
    action = pd_data[["dose", "meal"]].values
    event = pd_data[["dose_time", "meal_time"]].values
    ven_p = pd_data[["ven_p"]].values
    
    compound = pd_data[["CT1", "CT2", "CT3", "CT1_pka", "CT2_pka", "CT3_pka",
                        "Halogen_Br", "Halogen_Cl", "Halogen_F", "Halogen_I",
                        "MW", "LogP", "fu", "solu_refpH", "refpH"]].values
    
    ADME = pd_data[["DT_50", "Lag_time", "DS", "Permeation", "Enz_1_conc", 
                    "Enz_1_Km", "Enz_1_kcat", "Enz_2_conc", "Enz_2_Km", 
                    "Enz_2_kcat", "Biliary_CL", "kidney_CL", "Kp_Bone",
                    "Kp_Brain", "Kp_Fat", "Kp_Gonads", "Kp_Heart", "Kp_Kidney",
                    "Kp_Stomach", "Kp_SmallIntestine", "Kp_LargeIntestine", 
                    "Kp_Periportal", "Kp_Pericentral", "Kp_Lung", "Kp_Muscle", 
                    "Kp_Pancreas", "Kp_Skin", "Kp_Spleen"]].values
    
    lab_data = pd_data[["RBC", "HB", "MCV", "MHB", "TBIL", "TPR", "ALT", "AST", "Cr", "DBIL", 
                        "TC", "TG", "temp", "pulse", "systolic", "diastolic"]].values
    
    population = pd_data[["human_age", "human_sex", "human_height", "human_weight", "human_albumin", "human_agp", 
                        "human_hct", "human_ven_vol", "human_art_vol", "organ_x_bone_blood", 
                        "organ_x_bone_vol", "organ_x_brain_vol", "organ_x_brain_blood", "organ_x_fat_vol", 
                        "organ_x_fat_blood", "organ_x_gonad_vol", "organ_x_gonad_blood", "organ_x_heart_vol", 
                        "organ_x_heart_blood", "organ_kidney_vol", "organ_kidney_GFR", "organ_kidney_blood", "organ_lumen_sto_dr", 
                        "organ_lumen_sto_GET", "organ_lumen_sto_alpha", "organ_lumen_sto_beta", "organ_lumen_sto_length", 
                        "organ_lumen_sto_pr", "organ_sto_vol", "organ_sto_blood", "organ_lumen_si_GET", 
                        "organ_si_vol", "organ_si_blood", "organ_lumen_li_GET", "organ_li_vol", "organ_li_blood", 
                        "organ_liver_vol", "organ_liver_blood", "organ_lung_vol", "organ_lung_blood", "organ_x_muscle_vol", 
                        "organ_x_muscle_blood", "organ_n_pancreas_vol", "organ_n_pancreas_blood", "human_por_vol", "organ_x_skin_vol", 
                        "organ_x_skin_blood", "organ_n_spleen_vol", "organ_n_spleen_blood"]].values
                        
    concentration_pa = pd_data[["art_p", "bon_pa", "bra_pa", "fat_pa", "gon_pa", "hea_pa", "kid_pa", "sto_pa", 
                                "sma_p", "lar_p", "livpo_p", "lun_pa", "mus_pa", "pan_pa",	"por_p", "ski_pa", "spl_pa"]].values
    concentration_bc = pd_data[["ven_bc", "art_bc", "bon_bc", "bra_bc", "fat_bc", "gon_bc", "hea_bc", "kid_bc", "sto_bc", 
                                "sma_bc", "lar_bc", "livpo_bc", "lun_bc", "mus_bc", "pan_bc", "por_bc", "ski_bc", "spl_bc"]].values
    concentration_ic = pd_data[["bon_ic", "bra_ic", "fat_ic", "gon_ic", "hea_ic", "kid_ic", "sto_ic", "sma_ic", "lar_ic", 
                                "livpo_ic", "lun_ic", "mus_ic", "pan_ic", "ski_ic", "spl_ic"]].values
    concentration_is = pd_data[["bon_is", "bra_is", "fat_is", "gon_is", "hea_is", "kid_is", "sto_is", "sma_is", "lar_is", 
                                "livpo_is", "lun_is", "mus_is", "pan_is", "ski_is", "spl_is"]].values
    concentration_ex = pd_data[["gb", "urine", "feces", "sal_sa"]].values
    concentration_ab = pd_data[["lum_dn_ab", "lum_uj_ab", "lum_lj_ab", "lum_ui_ab", "lum_li_ab", "lum_cm_ab", "lum_ca_ab",
                                "lum_ct_ab",	"lum_cd_ab", "lum_cs_ab", "lum_rm_ab"]].values
    concentration_lum = pd_data[["lum_sto", "lum_dn", "lum_uj", "lum_lj", "lum_ui", "lum_li", "lum_cm", "lum_ca", "lum_ct", 
                                "lum_cd", "lum_cs",	"lum_rm"]].values
    concentration_und = pd_data[["f_cm", "f_ca", "f_cd",	"f_cs",	"f_ct",	"f_dn",	"f_li",	"f_lj",	"f_rm",	"f_sto", "f_ui", 
                                "f_uj", "f_tab"]].values
    skin_ven_p = pd_data[["skin_ven_p"]].values
    timestep = pd_data["timestep"].values.reshape(-1, 1)
    
    data = {
        "population": population,
        "concentration_pa": concentration_pa,
        "concentration_bc": concentration_bc,
        "concentration_ic": concentration_ic,
        "concentration_is": concentration_is,
        "concentration_ex": concentration_ex,
        "concentration_ab": concentration_ab,
        "concentration_lum": concentration_lum,
        "concentration_und": concentration_und,
        "action" : action,
        "compound" : compound,
        "lab_data": lab_data,
        "ADME": ADME,
        "event": event,
        "action": action,
        "timestep": timestep,
        "index": index,
        "ven_p": ven_p,
        "skin_ven_p": skin_ven_p
    }
    
    return data, pd_data

def augment(skin_data):
    skin_data = fill_concentration(skin_data)
    #augment longitudinal concentration
    skin_data, origin_skin_data = get_dict_data(skin_data)
    skin_data_filled = interpolation_ratio(skin_data)
    csv_data = pd.concat([origin_skin_data.drop(["ven_p"],axis=1),pd.DataFrame(skin_data_filled["ven_p"],columns = ["ven_p"])],axis=1)
    return skin_data_filled, csv_data

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=os.path.join("data_fewshot"))
    parser.add_argument("--source_file", type=str, default=os.path.join("pkdb_final-DDPM-fill.csv"))
    parser.add_argument("--target_file", type=str, default=os.path.join("TBST_valid_dose_normal.h5"))
    parser.add_argument("--kfold_save_dir", type=str, default=os.path.join("data_kfold"))
    parser.add_argument("--split_num", type=str, default=5)
    parser.add_argument("--timestep_interval", type=str, default=30)
    args = parser.parse_args()
    np.random.seed(42) 
    # load data
    skin_data = pd.read_csv(os.path.join(args.data_dir, args.source_file)) 

    #extract 34 35

    drug_ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 34, 35]
    skin_data = skin_data[skin_data["drug"].isin(drug_ids)]
    skin_data["Permeation"] = skin_data["Permeation"].apply(lambda x : x * 1e-4 if x > 1e-2 else(x))
    skin_data["Enz_2_conc"] = skin_data["Enz_2_conc"].apply(lambda x : x + 0.0001 if x == 0 else(x))
    skin_data["Enz_2_Km"] = skin_data["Enz_2_Km"].apply(lambda x : x + 200 if x == 0 else(x))
    skin_data["Enz_2_kcat"] = skin_data["Enz_2_kcat"].apply(lambda x : x + 0.0001 if x == 0 else(x))
    skin_data["Biliary_CL"] = skin_data["Biliary_CL"].apply(lambda x : x + 0.0001 if x == 0 else(x))
    skin_data["ven_p"] = skin_data.apply(lambda x : x["ven_p"] * (x["human_ven_vol"] * (1 - x["human_hct"])), axis = 1)
    #share same ID

    # train_data_lst, valid_data_lst = kfold_split_data(skin_data, split_id = "ID", split_num=5)
    
    #5_fold

    stratified_on = "drug"
    stratified = np.unique(skin_data[stratified_on].values)
    train_id = np.random.choice(stratified, size=int(stratified.shape[0] * 0.8), replace=False)

    train_all = skin_data[skin_data[stratified_on].isin(train_id)]
    stratified_15 = np.random.choice(train_id, size=9, replace=False)
    train_15 = train_all[train_all[stratified_on].isin(stratified_15)]
    stratified_10 = np.random.choice(stratified_15, size=6, replace=False)
    train_10 = train_all[train_all[stratified_on].isin(stratified_10)]
    stratified_5 = np.random.choice(stratified_10, size=3, replace=False)
    train_5 = train_all[train_all[stratified_on].isin(stratified_5)]
    valid_all = skin_data[~skin_data[stratified_on].isin(train_id)]    
    
    valid_data_filled, valid_csv_filled = augment(valid_all)
    train_15_data_filled, train_15_filled = augment(train_15)
    train_10_data_filled, train_10_filled = augment(train_10)
    train_5_data_filled, train_5_filled = augment(train_5)
    train_data_filled, train_csv_filled = augment(train_all)

    train_csv_filled.to_csv("data_skin/skin_drug_train_be.csv", index = None)
    train_15_filled.to_csv("data_skin/skin_drug_train_15.csv", index = None)
    train_10_filled.to_csv("data_skin/skin_drug_train_10.csv", index = None)
    train_5_filled.to_csv("data_skin/skin_drug_train_5.csv", index = None)
    valid_csv_filled.to_csv("data_skin/skin_drug_valid_be.csv", index = None)
    
    print(train_all["drug"].unique())
    print(train_15["drug"].unique())
    print(train_10["drug"].unique())
    print(train_5["drug"].unique())
    print(valid_all["drug"].unique())


        
    



