import pandas as pd
import numpy as np
import math
import os     

from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from scipy.stats import randint
import joblib


def metric(y_pred,y_true):
    y_pred = y_pred.astype(float)
    y_true = y_true.astype(float)
    rmse_all = []
    mape_all = []
    mpe_all = []
    mse_all = []
    F20_all = []
    F30_all = []
    F50_all = []
    r2_pop_all = []
    rmse_ind_all = []
    r2_trend_all = []
    #train and predict and inverse_transform

    # metrics of every fold
    PE = 2*(y_true-y_pred)/(y_true+y_pred)
    PE = PE.astype(float)
    # 替换 inf 和 -inf 为 0
    PE[np.isinf(PE)] = 0
    APE = abs(PE)
    mse = ((y_pred - y_true)**2).mean()
    rmse_ind = np.sqrt(((y_pred - y_true)**2).mean(axis=0))
    rmse = np.sqrt(((y_pred - y_true)**2).mean())
    mape = np.median(APE)*100
    mpe = np.median(PE)*100
    F20 = np.count_nonzero(APE < 0.2)/np.size(APE)*100
    F30 = np.count_nonzero(APE < 0.3)/np.size(APE)*100
    F50 = np.count_nonzero(APE < 0.5)/np.size(APE)*100
    #r2_ind
    # r2_ind_sse = ((y_pred - y_true) ** 2).sum()
    # r2_ind_sst = ((y_true - y_true.mean(axis=1, keepdims=True)) ** 2).sum()
    # r2_ind = 1 - r2_ind_sse/r2_ind_sst
    #r2_pop
    r2_pop_sse = ((y_pred - y_true) ** 2).sum()
    r2_pop_sst = ((y_true - y_true.mean()) ** 2).sum()
    r2_pop = 1 - r2_pop_sse/r2_pop_sst


    
    #metrics append
    rmse_all.append("%.3f"%rmse)
    mape_all.append("%.2f"%mape)
    mpe_all.append("%.3f"%mpe)
    mse_all.append("%.3f"%mse)
    F20_all.append("%.2f"%F20)
    F30_all.append("%.2f"%F30)
    F50_all.append("%.2f"%F50)
    r2_pop_all.append("%.3f"%r2_pop)
    rmse_ind_all.append(rmse_ind)

    metrics_iso = pd.DataFrame({"rmse_all": rmse_all,
                                "mape_all": mape_all,
                                "mpe_all": mpe_all,
                                "mse_all": mse_all,
                                "F20_all": F20_all,
                                "F30_all": F30_all,
                                "F50_all": F50_all,
                                "r2_pop_all": r2_pop_all})
    return metrics_iso


def cal_metrics(pred_true_id, para):
    #metrics
    metrics_iso_pa = pd.DataFrame()

    for pa in para:
        if (pa != "y") and (pa != "y_ss"):
            pa_data = pred_true_id.loc[:,["ID","time",f"{pa}_true",f"{pa}_pred"]]
            pa_data = pa_data.drop_duplicates(subset=["ID"]).dropna().reset_index(drop=True)
            pa_data = pa_data[pa_data[f"{pa}_true"] != 0]
            y_true_pa = pa_data.loc[:,f"{pa}_true"]
            y_pred_pa = pa_data.loc[:,f"{pa}_pred"]
        elif pa == "y":
            pred_true_id = pred_true_id[pred_true_id[f"{pa}_true"] != 0]
            y_true_pa = pred_true_id.loc[:,f"y_true"]
            y_pred_pa = pred_true_id.loc[:,f"y_pred"]
        elif pa == "y_ss":
            pred_true_id_ss = pred_true_id[(pred_true_id["y_true"] != 0) & (pred_true_id["ss_flag"] == True)]
            y_true_pa = pred_true_id_ss.loc[:,"y_true"]
            y_pred_pa = pred_true_id_ss.loc[:,"y_pred"]
        metrics_iso = metric(y_pred_pa,y_true_pa)
        metrics_iso["parameter"] = pa
        metrics_iso_pa = pd.concat([metrics_iso_pa,metrics_iso],axis=0)
    return metrics_iso_pa
    
    
            # # ,"c0","c0_5","c2"
        # if pa == "auc_first":
        #     pa_data = pred_true_id.loc[:,["ID","time",f"{pa}_true",f"{pa}_pred"]]
        #     pa_data = pa_data.drop_duplicates(subset=["ID"]).reset_index(drop=True)
        #     pa_data = pa_data[pa_data[f"{pa}_true"] != 0]
        #     y_true_pa = pa_data.loc[:,f"{pa}_true"]
        #     y_pred_pa = pa_data.loc[:,f"{pa}_pred"]
        # elif pa == "auc_last":
        #     pa_data = pred_true_id.loc[:,["ID","time",f"{pa}_true",f"{pa}_pred"]]
        #     pa_data = pa_data.drop_duplicates(subset=["ID"]).reset_index(drop=True)
        #     pa_data = pa_data[pa_data[f"{pa}_true"] != 0]
        #     y_true_pa = pa_data.loc[:,f"{pa}_true"]
        #     y_pred_pa = pa_data.loc[:,f"{pa}_pred"]
        # elif pa == "cmin_first":
        #     pa_data = pred_true_id.loc[:,["ID","time",f"{pa}_true",f"{pa}_pred"]]
        #     pa_data = pa_data.drop_duplicates(subset=["ID"]).reset_index(drop=True)
        #     pa_data = pa_data[pa_data[f"{pa}_true"] != 0]
        #     y_true_pa = pa_data.loc[:,f"{pa}_true"]
        #     y_pred_pa = pa_data.loc[:,f"{pa}_pred"]
        # elif pa == "cmin_last":
        #     pa_data = pred_true_id.loc[:,["ID","time",f"{pa}_true",f"{pa}_pred"]]
        #     pa_data = pa_data.drop_duplicates(subset=["ID"]).reset_index(drop=True)
        #     pa_data = pa_data[pa_data[f"{pa}_true"] != 0]
        #     y_true_pa = pa_data.loc[:,f"{pa}_true"]
        #     y_pred_pa = pa_data.loc[:,f"{pa}_pred"]
        # elif pa == "y":
        #     pred_true_id = pred_true_id[pred_true_id[f"{pa}_true"] != 0]
        #     y_true_pa = pred_true_id.loc[:,f"{pa}_true"]
        #     y_pred_pa = pred_true_id.loc[:,f"{pa}_pred"]
    
    # rmse_conc = []
    # mdape_conc = []
    # F10_conc = []
    # F20_conc = []
    # F30_conc = []
    # F40_conc = []
    # F50_conc = []
    # for a in range(3):
    #     y_pred_one = y_pred[:,a]
    #     y_true_one = y_true[:,a]
    #     rmse_ind = np.sqrt(((y_pred_one - y_true_one)**2).mean())
    #     rmse_conc.append(rmse_ind)
    #     ape_conc = abs((y_true_one-y_pred_one)/y_true_one)
    #     mdape_conc.append(np.median(ape_conc)*100)
    #     F10_A = np.count_nonzero(ape_conc < 0.1)/np.size(ape_conc)*100
    #     F10_conc.append(F10_A)
    #     F20_A = np.count_nonzero(ape_conc < 0.2)/np.size(ape_conc)*100
    #     F20_conc.append(F20_A)
    #     F30_A = np.count_nonzero(ape_conc < 0.3)/np.size(ape_conc)*100
    #     F30_conc.append(F30_A)
    #     F40_A = np.count_nonzero(ape_conc < 0.4)/np.size(ape_conc)*100
    #     F40_conc.append(F40_A)
    #     F50_A = np.count_nonzero(ape_conc < 0.5)/np.size(ape_conc)*100
    #     F50_conc.append(F50_A)

    # metrics_ind = pd.DataFrame({"rmse": rmse_conc,
    #                             "mdape":mdape_conc,
    #                             "F10":F10_conc,
    #                             "F20":F20_conc,
    #                             "F30":F30_conc,
    #                             "F40":F40_conc,
    #                             "F50":F50_conc,
    #                             })

    # metrics_ind["model"] = j
    # metrics_ind.to_csv(folder+"/"+new_dir+"/"+mode+"_metrics_ind.csv")
    


