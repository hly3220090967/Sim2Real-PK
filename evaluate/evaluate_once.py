#读取log/finetune/RNN-model_size=M-log_id=0821_leaveone_fientune_calibrator_0至log/finetune/RNN-model_size=M-log_id=0821_leaveone_fientune_calibrator_41文件夹下result的第5轮结果
#然后读取实测值Cp，预测值predict_ven_p，调用metrics.py中的cal_metrics函数，计算
#如果metrics有些接口没有必要使用，我会删除
# def cal_metrics(y_pred_raw,y_test_raw,mode,folder,new_dir,j):
import os
import pandas as pd
import numpy as np
from metrics import cal_metrics

def AUC_function(time, conc):
    return np.trapz(conc,time)

# mode = "finetune_calibrator"
mode = "finetune_linear"
os.makedirs(f"evaluate/{mode}",exist_ok=True)


folder = f"log/finetune/RNN_linear-model_size=M-log_id=linear_finetune_test_trough_max"
for epoch in np.linspace(0,100,11):
    leaveone_result = pd.DataFrame()
    y_pred_raw = pd.read_csv(f"{folder}/result/mode=valid_epoch={str(int(epoch))}.csv")
    y_pred_raw = y_pred_raw.loc[:,["ID","time","predict_ven_p","Cp"]]
    y_pred_raw = y_pred_raw.sort_values(by=["ID","time"]).reset_index(drop=True)
    y_pred_raw = y_pred_raw.dropna(subset=["Cp"])
    #在计算metric之前应该分别对每个id提取一些药代动力学的指标，包括第一次给药后的AUC，最后一次给药后的AUC，最后一次给药前的谷浓度
    for id in y_pred_raw["ID"].unique():
        y_pred_raw_id = y_pred_raw.loc[y_pred_raw["ID"]==id,:].reset_index(drop=True)
        y_pred_raw_id = y_pred_raw_id.assign(
            auc_first_pred = AUC_function(y_pred_raw_id.loc[y_pred_raw_id["time"]<=120,"time"],
                                        y_pred_raw_id.loc[y_pred_raw_id["time"]<=120,"predict_ven_p"]),
            auc_last_pred  = AUC_function(y_pred_raw_id.loc[y_pred_raw_id["time"]>=120,"time"],
                                        y_pred_raw_id.loc[y_pred_raw_id["time"]>=120,"predict_ven_p"]),
            cmin_first_pred= np.min(y_pred_raw_id.loc[y_pred_raw_id["time"]==24,"predict_ven_p"]),
            cmin_last_pred = np.min(y_pred_raw_id.loc[y_pred_raw_id["time"]==192,"predict_ven_p"]),
            auc_first_true = AUC_function(y_pred_raw_id.loc[y_pred_raw_id["time"]<=120,"time"],
                                        y_pred_raw_id.loc[y_pred_raw_id["time"]<=120,"Cp"]),
            auc_last_true  = AUC_function(y_pred_raw_id.loc[y_pred_raw_id["time"]>=120,"time"],
                                        y_pred_raw_id.loc[y_pred_raw_id["time"]>=120,"Cp"]),
            cmin_first_true= np.min(y_pred_raw_id.loc[y_pred_raw_id["time"]==24,"Cp"]),
            cmin_last_true = np.min(y_pred_raw_id.loc[y_pred_raw_id["time"]==192,"Cp"])
        )
        y_pred_raw_id["y_true"] = y_pred_raw_id["Cp"]
        y_pred_raw_id["y_pred"] = y_pred_raw_id["predict_ven_p"]
        leaveone_result = pd.concat([leaveone_result,y_pred_raw_id],axis=0)
    true_col = [col for col in leaveone_result.columns if "true" in col]
    pred_col = [col for col in leaveone_result.columns if "pred" in col]
    keep_col = ["ID", "time"] + pred_col + true_col
    pred_true_id = leaveone_result.loc[:,keep_col]
    metrics_iso = cal_metrics(pred_true_id)
    metrics_iso.to_csv(f"evaluate/{mode}/metrics_{epoch}.csv")


