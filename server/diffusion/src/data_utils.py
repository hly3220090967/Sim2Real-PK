import os
import argparse
import numpy as np
import pandas as pd

from revive.utils.common_utils import save_h5, load_data


def generate_skeleton_dataset(source_file='data/data.csv', target_file='data/data.h5'):
    pd_data = pd.read_csv(source_file)
    # pd_data = pd_data[0:300]
    # pd_data["organ_kidney_GFR"] = pd_data["organ_kidney_GRF"].values
    action = pd_data[["dose", "meal"]].values
    event = pd_data[["dose_time", "meal_time"]].values
    compound = pd_data[["CT1", "CT2", "CT3", "CT1_pka", "CT2_pka", "CT3_pka",
                        "Halogen_Br", "Halogen_Cl", "Halogen_F", "Halogen_I",
                        "MW", "LogP", "fu", "solu_refpH", "refpH"]].values
    ADME = pd_data[["DT_50", "Lag_time", "DS", "Permeation", "Enz_1_conc", 
                    "Enz_1_Km", "Enz_1_kcat", "Enz_2_conc", "Enz_2_Km", 
                    "Enz_2_kcat", "Biliary_CL", "kidney_CL", "Kp_Bone",
                    "Kp_Brain", "Kp_Fat", "Kp_Gonads", "Kp_Heart", "Kp_Kidney", 
                    "Kp_Stomach", "Kp_SmallIntestine", "Kp_LargeIntestine", 
                    "Kp_Periportal", "Kp_Pericentral", "Kp_Lung", "Kp_Muscle",
                    "Kp_Pancreas", "Kp_Skin", "Kp_Spleen",]].values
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
    lab_data = pd_data[["RBC", "HB", "MCV", "MHB", "TBIL", "TPR", "ALT", "AST", "Cr", "DBIL", "TC", "TG", "temp", "pulse", "systolic", "diastolic"]].values
    # ven_p = pd_data[["ven_p"]].values
    # concentration_pa = pd_data[["art_p", "bon_pa", "bra_pa", "fat_pa", "gon_pa", "hea_pa", "kid_pa", "sto_pa", 
    #                             "sma_p", "lar_p", "livpo_p", "lun_pa", "mus_pa", "pan_pa",	"por_p", "ski_pa", "spl_pa"]].values
    # concentration_bc = pd_data[["ven_bc", "art_bc", "bon_bc", "bra_bc", "fat_bc", "gon_bc", "hea_bc", "kid_bc", "sto_bc", 
    #                             "sma_bc", "lar_bc", "livpo_bc", "lun_bc", "mus_bc", "pan_bc", "por_bc", "ski_bc", "spl_bc"]].values
    # concentration_ic = pd_data[["bon_ic", "bra_ic", "fat_ic", "gon_ic", "hea_ic", "kid_ic", "sto_ic", "sma_ic", "lar_ic", 
    #                             "livpo_ic", "lun_ic", "mus_ic", "pan_ic", "ski_ic", "spl_ic"]].values
    # concentration_is = pd_data[["bon_is", "bra_is", "fat_is", "gon_is", "hea_is", "kid_is", "sto_is", "sma_is", "lar_is", 
    #                             "livpo_is", "lun_is", "mus_is", "pan_is", "ski_is", "spl_is"]].values
    # concentration_ex = pd_data[["gb", "urine", "feces", "sal_sa"]].values
    # concentration_ab = pd_data[["lum_dn_ab", "lum_uj_ab", "lum_lj_ab", "lum_ui_ab", "lum_li_ab", "lum_cm_ab", "lum_ca_ab",
    #                             "lum_ct_ab",	"lum_cd_ab", "lum_cs_ab", "lum_rm_ab"]].values
    # concentration_lum = pd_data[["lum_sto", "lum_dn", "lum_uj", "lum_lj", "lum_ui", "lum_li", "lum_cm", "lum_ca", "lum_ct", 
    #                              "lum_cd", "lum_cs",	"lum_rm"]].values
    # concentration_und = pd_data[["f_cm", "f_ca", "f_cd", "f_cs",	"f_ct",	"f_dn",	"f_li",	"f_lj",	"f_rm",	"f_sto", "f_ui", 
    #                              "f_uj", "f_tab"]].values
    # dose_ratio = pd_data[["dose_ratio"]].values
    # disturb_ven_p = pd_data[["disturb_ven_p"]].values
    index = np.where(pd_data['time'] == 0)[0]
    index = list(index[1:])
    index.append(pd_data.shape[0])
    
    timestep = (pd_data['time'] // 30).values.reshape(-1, 1)
    
    data = {
        "population": population,
        "lab_data": lab_data,
        # "ven_p": ven_p,
        # "concentration_pa": concentration_pa,
        # "concentration_bc": concentration_bc,
        # "concentration_ic": concentration_ic,
        # "concentration_is": concentration_is,
        # "concentration_ex": concentration_ex,
        # "concentration_ab": concentration_ab,
        # "concentration_lum": concentration_lum,
        # "concentration_und": concentration_und,
        "compound" : compound,
        "ADME": ADME,
        "event": event,
        "action": action,
        # "dose_ratio": dose_ratio,
        # "disturb_ven_p":disturb_ven_p,
        "timestep": timestep,
        "index": index
    }
    
    save_h5(target_file, data)
    

def generate_baseline_dataset(source_file='data/data.csv', target_file='data/data.h5'):
    pd_data = pd.read_csv(source_file)
    
    ven = pd_data[["ven"]].values
    action = pd_data[["dose", "meal"]].values
    
    time = pd_data[["dose_time", "meal_time"]].values
    next_time = np.append(time[1:], time[0]).reshape((-1, 2))
    
    timestep = pd_data[["time"]].values 
    
    human = pd_data[['age', 'sex', 'height', 'weight', 'BMI', 'ALB', 
                     'ALT', 'AST', 'CR', 'DBIL', 'HB', 'HCT', 'MCV',
                     'MHB', 'RBC', 'TBIL', 'TC', 'TG', 'TP', 'diastolic', 
                     'pulse', 'systolic', 'temp']].values

    index = np.where(pd_data['time'] == 0)[0]
    index = list(index[1:])
    index.append(pd_data.shape[0])
    
    data = {
        "timestep" : timestep,
        "time" : time,
        "next_time": next_time,
        "human": human,
        "ven": ven,
        "action" : action,
        "index" : index,
    }

    return data 


def merge_kfold(file_lst, save_dir):
    k = len(file_lst)
    for i in range(k):
        valid_data = file_lst[i]
        train_data = []
        for j in range(k):
            if i != j:
                train_data.append(file_lst[j])
        train_data = pd.concat(train_data)
        train_data.to_csv(os.path.join(save_dir, 'train_data_%d.csv'%i), index=None)
        valid_data.to_csv(os.path.join(save_dir, 'valid_data_%d.csv'%i), index=None)
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data_skin/test')
    parser.add_argument('--source_file', type=str, default='all_test_result.csv', help='name of the source .csv file')
    parser.add_argument('--target_file',  type=str, default = "all_test.h5", help='name of the training `.h5` file.')
    args = parser.parse_args()
    
    source_file = os.path.join(args.data_dir, args.source_file)
    target_file = os.path.join(args.data_dir, args.target_file)
    
    generate_skeleton_dataset(source_file, target_file)
    