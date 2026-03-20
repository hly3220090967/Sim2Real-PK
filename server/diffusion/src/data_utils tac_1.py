import os
import argparse
import numpy as np
import pandas as pd

from revive.utils.common_utils import save_h5, load_data

def generate_skeleton_dataset(source_file='data_tac/tac_50_mice_cart_valid.csv', target_file='data_tac/tac_50_mice_cart_valid.h5'):
    pd_data = pd.read_csv(source_file)
    # Fill missing values with NaN
    pd_data.fillna(np.nan, inplace=True)

# Convert Object columns to float
    object_cols = pd_data.select_dtypes(include=['object']).columns
    for col in object_cols:
        pd_data[col] = pd_data[col].astype(float)
    # pd_data = pd_data[0:300]
    # pd_data["organ_kidney_GFR"] = pd_data["organ_kidney_GRF"].values
    dm = pd_data[["human_sex", "human_age","human_height","human_weight"]].values
    POD = pd_data[["POD"]].values    
    event = pd_data[["dose time"]].values
    vs = pd_data[["temp","pulse", "systolic","diastolic"]].values
    concentrations = pd_data[["DV"]].values    
    action = pd_data[["dose"]].values  
    gene = pd_data[["rs1800872","rs1800871","rs1800896","rs776746","rs2242480"]].values     
    CBC = pd_data[["WBC", "LYMPH","NEUT","MONO","RBC","HB","human_hct","PLT"]].values   
    LB_1= pd_data[["ALT","AST","human_albumin","GLB","TPR","ALP","GGT"]].values 
    LB_2 = pd_data[["DBIL","UREA","Cr","UA","Ga"]].values 
    combination = pd_data[["Voriconazole","PPI","Diltiazem","Phenobarbital", "CCB","Metoclopramide","Amiodarone","Statins"]].values

    #post_complicatins = pd_data[["renal injury","infection"]].values



    #"LDH","CK","Glu","PT","APTT","TT","INR","D_Dimer", "hs_CRP"

    #UCG = pd_data[["FS","SV","EF","E/A","E'/A'","E/E'"]].values

    


    index = np.where(pd_data['TIME'] == 0)[0]
    index = list(index[1:])
    index.append(pd_data.shape[0])
    
    timestep = (pd_data['TIME'] // 6).values.reshape(-1, 1)
    
    data = {
        "dm": dm,
        "POD": POD,
        "event": event,
       # "UCG":UCG,
        "timestep":timestep,
        "vs":vs,
        "action" : action,
        "gene": gene,
        "CBC": CBC,
        "LB_1": LB_1,
        "LB_2": LB_2,
        "combination": combination,
        #"post_complicatins":post_complicatins,
        "concentrations":concentrations,
        "index":index
    }
    
    save_h5(target_file, data)
    



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data_tac')
    parser.add_argument('--source_file', type=str, default='tac_50_mice_cart_valid.csv', help='name of the source .csv file')
    parser.add_argument('--target_file',  type=str, default = "tac_50_mice_cart_valid.h5", help='name of the training `.h5` file.')
    args = parser.parse_args()
    
    source_file = os.path.join(args.data_dir, args.source_file)
    target_file = os.path.join(args.data_dir, args.target_file)
    
    generate_skeleton_dataset(source_file, target_file)
    