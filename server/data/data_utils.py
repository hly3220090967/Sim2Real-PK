population_columns = [  "RBC", "HB", "MCV", "MHB", "TBIL", "TPR", "ALT", "AST", "Cr", "DBIL", 
                        "TC", "TG", "temp", "pulse", "systolic", "diastolic",  
                        "human_age", "human_sex", "human_weight", "human_height", "human_albumin", "human_agp", 
                        "human_hct", "human_ven_vol", "human_art_vol",
                        "organ_x_bone_blood", "organ_x_bone_vol", "organ_x_brain_vol", "organ_x_brain_blood", "organ_x_fat_vol", 
                        "organ_x_fat_blood", "organ_x_gonad_vol", "organ_x_gonad_blood", "organ_x_heart_vol", 
                        "organ_x_heart_blood", "organ_kidney_vol", "organ_kidney_GFR", "organ_kidney_blood", "organ_lumen_sto_dr", 
                        "organ_lumen_sto_GET", "organ_lumen_sto_alpha", "organ_lumen_sto_beta", "organ_lumen_sto_length", 
                        "organ_lumen_sto_pr", "organ_sto_vol", "organ_sto_blood", "organ_lumen_si_GET", 
                        "organ_si_vol", "organ_si_blood", "organ_lumen_li_GET", "organ_li_vol", "organ_li_blood", 
                        "organ_liver_vol", "organ_liver_blood", "organ_lung_vol", "organ_lung_blood", "organ_x_muscle_vol", 
                        "organ_x_muscle_blood", "organ_n_pancreas_vol", "organ_n_pancreas_blood", "human_por_vol", "organ_x_skin_vol", 
                        "organ_x_skin_blood", "organ_n_spleen_vol", "organ_n_spleen_blood"]

compound_columns = [    "CT1", "CT2", "CT3", "CT1_pka", "CT2_pka", "CT3_pka","Halogen_Br", "Halogen_Cl",
                        "Halogen_F", "Halogen_I","MW", "LogP", "fu", "solu_refpH", "refpH","DT_50","Lag_time",
                        "DS","Permeation","Enz_1_conc","Enz_1_Km","Enz_1_kcat","Enz_2_conc","Enz_2_Km",
                        "Enz_2_kcat","Biliary_CL","kidney_CL","Kp_Bone","Kp_Brain","Kp_Fat","Kp_Gonads",
                        "Kp_Heart","Kp_Kidney","Kp_Stomach","Kp_SmallIntestine","Kp_LargeIntestine",
                        "Kp_Periportal","Kp_Pericentral","Kp_Lung","Kp_Muscle","Kp_Pancreas","Kp_Skin","Kp_Spleen"]

observation_all_columns = ["ven_p", "art_p", "bon_pa", "bra_pa", "fat_pa", "gon_pa", "hea_pa", "kid_pa", "sto_pa", 
                        "sma_p", "lar_p", "livpo_p", "lun_pa", "mus_pa", "pan_pa",	"por_p", "ski_pa",
                        "spl_pa","ven_bc", "art_bc", "bon_bc", "bra_bc", "fat_bc", "gon_bc", "hea_bc",
                        "kid_bc", "sto_bc", "sma_bc", "lar_bc", "livpo_bc", "lun_bc", "mus_bc", "pan_bc", 
                        "por_bc", "ski_bc", "spl_bc","bon_ic", "bra_ic", "fat_ic", "gon_ic", "hea_ic",
                        "kid_ic", "sto_ic", "sma_ic", "lar_ic", "livpo_ic", "lun_ic", "mus_ic", "pan_ic",
                        "ski_ic", "spl_ic","bon_is", "bra_is", "fat_is", "gon_is", "hea_is", "kid_is",
                        "sto_is", "sma_is", "lar_is", "livpo_is", "lun_is", "mus_is", "pan_is", "ski_is",
                        "spl_is","gb", "urine", "feces", "sal_sa","lum_dn_ab", "lum_uj_ab", "lum_lj_ab",
                        "lum_ui_ab", "lum_li_ab", "lum_cm_ab", "lum_ca_ab","lum_ct_ab",	"lum_cd_ab", 
                        "lum_cs_ab", "lum_rm_ab","lum_sto", "lum_dn", "lum_uj", "lum_lj", "lum_ui", 
                        "lum_li", "lum_cm", "lum_ca", "lum_ct", "lum_cd", "lum_cs",	"lum_rm","f_cm",
                        "f_ca", "f_cd",	"f_cs",	"f_ct",	"f_dn",	"f_li",	"f_lj",	"f_rm",	"f_sto", "f_ui", "f_uj", "f_tab"]

organ_columns = ["art_p", "bon_pa", "bra_pa", "fat_pa", "gon_pa", "hea_pa", "kid_pa", "sto_pa", 
                 "sma_p", "lar_p", "livpo_p", "lun_pa", "mus_pa", "pan_pa",	"por_p", "ski_pa",
                 "spl_pa","ven_bc", "art_bc", "bon_bc", "bra_bc", "fat_bc", "gon_bc", "hea_bc",
                 "kid_bc", "sto_bc", "sma_bc", "lar_bc", "livpo_bc", "lun_bc", "mus_bc", "pan_bc", 
                 "por_bc", "ski_bc", "spl_bc","bon_ic", "bra_ic", "fat_ic", "gon_ic", "hea_ic",
                 "kid_ic", "sto_ic", "sma_ic", "lar_ic", "livpo_ic", "lun_ic", "mus_ic", "pan_ic",
                 "ski_ic", "spl_ic","bon_is", "bra_is", "fat_is", "gon_is", "hea_is", "kid_is",
                 "sto_is", "sma_is", "lar_is", "livpo_is", "lun_is", "mus_is", "pan_is", "ski_is",
                 "spl_is","gb", "urine", "feces", "sal_sa","lum_dn_ab", "lum_uj_ab", "lum_lj_ab",
                 "lum_ui_ab", "lum_li_ab", "lum_cm_ab", "lum_ca_ab","lum_ct_ab",	"lum_cd_ab", 
                 "lum_cs_ab", "lum_rm_ab","lum_sto", "lum_dn", "lum_uj", "lum_lj", "lum_ui", 
                 "lum_li", "lum_cm", "lum_ca", "lum_ct", "lum_cd", "lum_cs","lum_rm","f_cm",
                 "f_ca", "f_cd",	"f_cs",	"f_ct",	"f_dn",	"f_li",	"f_lj",	"f_rm",	"f_sto", "f_ui", "f_uj", "f_tab"]
# organ_columns = ["art_p", "sma_p", "lar_p", "livpo_p", "por_p", "lun_pa", "mus_pa", "pan_pa", "ski_pa",
#                  "spl_pa", "bon_pa", "bra_pa", "fat_pa", "gon_pa", "hea_pa", "kid_pa", "sto_pa"]
observation_columns = ["ven_p"]

action_columns = ['dose', 'meal']

