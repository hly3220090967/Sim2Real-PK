import h5py
import pandas as pd

# 打开HDF5文件
file = h5py.File("tbst_valid_data_0.h5", 'r')

action = ["dose", "meal"]
event = ["dose_time", "meal_time"]
compound = ["CT1", "CT2", "CT3", "CT1_pka", "CT2_pka", "CT3_pka",
                    "Halogen_Br", "Halogen_Cl", "Halogen_F", "Halogen_I",
                    "MW", "LogP", "fu", "solu_refpH", "refpH"]
ADME = ["DT_50", "Lag_time", "DS", "Permeation", "Enz_1_conc", 
                "Enz_1_Km", "Enz_1_kcat", "Enz_2_conc", "Enz_2_Km", 
                "Enz_2_kcat", "Biliary_CL", "kidney_CL", "Kp_Bone",
                "Kp_Brain", "Kp_Fat", "Kp_Gonads", "Kp_Heart", "Kp_Kidney", 
                "Kp_Stomach", "Kp_SmallIntestine", "Kp_LargeIntestine", 
                "Kp_Periportal", "Kp_Pericentral", "Kp_Lung", "Kp_Muscle",
                "Kp_Pancreas", "Kp_Skin", "Kp_Spleen",]
population = ["human_age", "human_sex", "human_height", "human_weight", "human_albumin", "human_agp", 
                        "human_hct", "human_ven_vol", "human_art_vol", "organ_x_bone_blood", 
                        "organ_x_bone_vol", "organ_x_brain_vol", "organ_x_brain_blood", "organ_x_fat_vol", 
                        "organ_x_fat_blood", "organ_x_gonad_vol", "organ_x_gonad_blood", "organ_x_heart_vol", 
                        "organ_x_heart_blood", "organ_kidney_vol", "organ_kidney_GFR", "organ_kidney_blood", "organ_lumen_sto_dr", 
                        "organ_lumen_sto_GET", "organ_lumen_sto_alpha", "organ_lumen_sto_beta", "organ_lumen_sto_length", 
                        "organ_lumen_sto_pr", "organ_sto_vol", "organ_sto_blood", "organ_lumen_si_GET", 
                        "organ_si_vol", "organ_si_blood", "organ_lumen_li_GET", "organ_li_vol", "organ_li_blood", 
                        "organ_liver_vol", "organ_liver_blood", "organ_lung_vol", "organ_lung_blood", "organ_x_muscle_vol", 
                        "organ_x_muscle_blood", "organ_n_pancreas_vol", "organ_n_pancreas_blood", "human_por_vol", "organ_x_skin_vol", 
                        "organ_x_skin_blood", "organ_n_spleen_vol", "organ_n_spleen_blood"]
lab_data = ["RBC", "HB", "MCV", "MHB", "TBIL", "TPR", "ALT", "AST", "Cr", "DBIL", "TC", "TG", "temp", "pulse", "systolic", "diastolic"]
predict_ven_p = ["predict_ven_p"]
concentration_pa = ["art_p", "bon_pa", "bra_pa", "fat_pa", "gon_pa", "hea_pa", "kid_pa", "sto_pa", 
                            "sma_p", "lar_p", "livpo_p", "lun_pa", "mus_pa", "pan_pa",	"por_p", "ski_pa", "spl_pa"]
concentration_bc = ["ven_bc", "art_bc", "bon_bc", "bra_bc", "fat_bc", "gon_bc", "hea_bc", "kid_bc", "sto_bc", 
                            "sma_bc", "lar_bc", "livpo_bc", "lun_bc", "mus_bc", "pan_bc", "por_bc", "ski_bc", "spl_bc"]
concentration_ic = ["bon_ic", "bra_ic", "fat_ic", "gon_ic", "hea_ic", "kid_ic", "sto_ic", "sma_ic", "lar_ic", 
                            "livpo_ic", "lun_ic", "mus_ic", "pan_ic", "ski_ic", "spl_ic"]
concentration_is = ["bon_is", "bra_is", "fat_is", "gon_is", "hea_is", "kid_is", "sto_is", "sma_is", "lar_is", 
                            "livpo_is", "lun_is", "mus_is", "pan_is", "ski_is", "spl_is"]
concentration_ex = ["gb", "urine", "feces", "sal_sa"]
concentration_ab = ["lum_dn_ab", "lum_uj_ab", "lum_lj_ab", "lum_ui_ab", "lum_li_ab", "lum_cm_ab", "lum_ca_ab",
                            "lum_ct_ab",	"lum_cd_ab", "lum_cs_ab", "lum_rm_ab"]
concentration_lum = ["lum_sto", "lum_dn", "lum_uj", "lum_lj", "lum_ui", "lum_li", "lum_cm", "lum_ca", "lum_ct", 
                            "lum_cd", "lum_cs",	"lum_rm"]
concentration_und = ["f_cm", "f_ca", "f_cd",	"f_cs",	"f_ct",	"f_dn",	"f_li",	"f_lj",	"f_rm",	"f_sto", "f_ui", 
                            "f_uj", "f_tab"]

column_name = [action,event,compound,ADME,population,lab_data, predict_ven_p,concentration_pa,concentration_bc,concentration_ic,concentration_is,concentration_ex,concentration_ab,concentration_lum,concentration_und]
key_col = ["action","event","compound","ADME","population","lab_data","predict_ven_p","concentration_pa","concentration_bc","concentration_ic","concentration_is","concentration_ex","concentration_ab","concentration_lum","concentration_und"]
col_dict = dict(zip(key_col,column_name))
data_all = pd.DataFrame()

for key in list(file.keys()):
    if key in col_dict.keys():
        single_col = col_dict.get(key)
        dataset = file[key]
        dataframe = pd.DataFrame(dataset[:])
        dataframe.columns = single_col
        data_all = pd.concat([data_all, dataframe],axis = 1)

origin_data = pd.read_csv("data_skin/test/all_test_result.csv")
origin_data = origin_data[origin_data["group"] == "logp"]
# print((origin_data.shape()))
# print((data_all.shape()))

final_data = pd.concat([origin_data[["ID","compound","group","time"]],data_all[["LogP","Permeation","Biliary_CL","predict_ven_p","bra_is","bra_ic","fat_is","fat_ic","gb","kid_pa","kid_bc","kid_is","kid_ic","urine","feces","livpo_is","livpo_ic","livpo_p"]]],axis=1)

final_data[final_data["group"] == "logp"].to_csv('data_rollout/logp_test_organ.csv', index=False)
# final_data[final_data["group"] == "permeation"].to_csv('data_rollout/permeation_test_organ.csv', index=False)
# final_data[final_data["group"] == "biliary"].to_csv('data_rollout/biliary_test_organ.csv', index=False)
# final_data[final_data["group"] == "logp_permeation"].to_csv('data_rollout/logp_permeation_test_organ.csv', index=False)
# final_data.to_csv('data_rollout/all_test_rollout.csv', index=False)