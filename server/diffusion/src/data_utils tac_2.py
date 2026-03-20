import os
import argparse
import numpy as np
import pandas as pd

from revive.utils.common_utils import save_h5, load_data

def generate_skeleton_dataset(source_file='data_tac/tac_24h_xian2_valid.csv', target_file='data_tac/tac_24h_xian2_valid_C.h5'):
    pd_data = pd.read_csv(source_file)
    # Fill missing values with NaN
    pd_data.fillna(np.nan, inplace=True)

# Convert Object columns to float
    object_cols = pd_data.select_dtypes(include=['object']).columns
    for col in object_cols:
        pd_data[col] = pd_data[col].astype(float)
    # pd_data = pd_data[0:300]
    # pd_data["organ_kidney_GFR"] = pd_data["organ_kidney_GRF"].values
    concentrations= pd_data[["DV"]].values
    #POD = pd_data[["POD"]].values 
    action = pd_data[["dose1","dose2"]].values
    event = pd_data[["dose time"]].values
    compound = pd_data[["CT1", "CT1_pka", "Halogen_Br", "Halogen_Cl", "Halogen_F", "Halogen_I",
                        "MW", "LogP", "fu", "solu_refpH", "refpH"]].values
    ADME = pd_data[["DT_50", "Lag_time", "DS", "Permeation", "Enz_1_conc", 
                    "Enz_1_Km", "Enz_1_kcat", "Enz_2_conc", "Enz_2_Km", 
                    "Enz_2_kcat", "Biliary_CL", "kidney_CL", ]].values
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
    lab_data = pd_data[["RBC", "HB", "MCV", "MHB", "TBIL", "TPR", "ALT", "AST", "Cr", "DBIL","WBC","LYMPH", "NEUT","MONO",
                        "TC", "TG", "temp", "pulse", "systolic", "diastolic","PLT","GLB","ALP",
                        "GGT","UREA","UA","Ga"]].values
    Gene = pd_data[["rs1800872","rs1800871","rs1800896","rs776746","rs2242480"]].values
    DDI = pd_data[["Voriconazole","PPI","Diltiazem","Phenobarbital","CCB","Metoclopramide","Amiodarone","Statins"]].values
  
    index = np.where(pd_data['TIME'] == 0)[0]
    index = list(index[1:])
    index.append(pd_data.shape[0])
    
    timestep = (pd_data['TIME'] // 24).values.reshape(-1, 1)
    
    data = {
        "concentrations":concentrations,
        #"POD":POD,
        "population": population,
        "lab_data": lab_data,
        "Gene": Gene,
        "DDI":DDI,
        "compound" : compound,
        "ADME": ADME,
        "event": event,
        "action": action,
        "timestep": timestep,
        "index": index
    }
    
    save_h5(target_file, data)
    



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data_tac')
    parser.add_argument('--source_file', type=str, default='tac_24h_xian2_valid.csv', help='name of the source .csv file')
    parser.add_argument('--target_file',  type=str, default = "tac_24h_xian2_valid_C.h5", help='name of the training `.h5` file.')
    args = parser.parse_args()
    
    source_file = os.path.join(args.data_dir, args.source_file)
    target_file = os.path.join(args.data_dir, args.target_file)
    
    generate_skeleton_dataset(source_file, target_file)
    