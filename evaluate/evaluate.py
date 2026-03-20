#读取log/finetune/RNN-model_size=M-log_id=0821_leaveone_fientune_calibrator_0至log/finetune/RNN-model_size=M-log_id=0821_leaveone_fientune_calibrator_41文件夹下result的第5轮结果
#然后读取实测值Cp，预测值predict_ven_p，调用metrics.py中的cal_metrics函数，计算
#如果metrics有些接口没有必要使用，我会删除
# def cal_metrics(y_pred_raw,y_test_raw,mode,folder,new_dir,j):
import os
from tkinter import Y
import pandas as pd
import numpy as np
from metrics import cal_metrics
import matplotlib.pyplot as plt
import argparse

def AUC_function(time, conc):
    return np.trapezoid(conc,time)

def calculate_pk_metrics(df, cmin_last_time):
    """
    计算药代动力学指标
    
    Args:
        df: 包含 'time', 'Cp', 'predict_ven_p' 列的DataFrame（单个ID的数据）
        cmin_last_time: 最后一次给药的时间点（用于计算最后谷浓度）
    
    Returns:
        dict: 包含以下指标的字典
            - auc_first_true: 第一次给药后的真实AUC (time <= 120)
            - auc_first_pred: 第一次给药后的预测AUC (time <= 120)
            - auc_last_true: 最后一次给药后的真实AUC (time >= 120)
            - auc_last_pred: 最后一次给药后的预测AUC (time >= 120)
            - cmin_first_true: 第一次给药期内的真实谷浓度 (time == 24)
            - cmin_first_pred: 第一次给药期内的预测谷浓度 (time == 24)
            - cmin_last_true: 最后一次给药时刻的真实谷浓度 (cmin_last_time)
            - cmin_last_pred: 最后一次给药时刻的预测谷浓度 (cmin_last_time)
            - cmax_first_true: 第一次给药期内的真实峰浓度 (time <= 120, Cp最大值)
            - cmax_first_pred: 第一次给药期内的预测峰浓度 (time <= 120, predict_ven_p最大值)
            - cmax_last_true: 最后一次给药期内的真实峰浓度 (time >= 120, Cp最大值)
            - cmax_last_pred: 最后一次给药期内的预测峰浓度 (time >= 120, predict_ven_p最大值)
            - tmax_first_true: 第一次给药期内达到真实最大浓度（Cp最大值）对应的时间点 (time <= 120, Cp最大值对应的time)
            - tmax_first_pred: 第一次给药期内预测最大浓度（predict_ven_p最大值）对应的时间点 (time <= 120, predict_ven_p最大值对应的time)
            - tmax_last_true: 最后一次给药期内达到真实最大浓度（Cp最大值）对应的时间点 (time >= 120, Cp最大值对应的time)
            - tmax_last_pred: 最后一次给药期内预测最大浓度（predict_ven_p最大值）对应的时间点 (time >= 120, predict_ven_p最大值对应的time)

    """
    metrics = {}
    
    # 第一次给药后的指标 (time <= 120)
    first_mask = df["time"] <= 120
    if first_mask.any():
        first_df = df[first_mask]
        if len(first_df) > 1:
            metrics['auc_first_pred'] = AUC_function(
                first_df["time"], 
                first_df["predict_ven_p"]
            )
            metrics['auc_first_true'] = AUC_function(
                first_df["time"], 
                first_df["Cp"]
            )
        else:
            metrics['auc_first_pred'] = np.nan
            metrics['auc_first_true'] = np.nan
    else:
        metrics['auc_first_pred'] = np.nan
        metrics['auc_first_true'] = np.nan
    
    # 第一次给药的谷浓度 (time == 24)
    cmin_first_mask = df["time"] == 24
    if cmin_first_mask.any():
        cmin_first_df = df[cmin_first_mask]
        metrics['cmin_first_pred'] = np.min(cmin_first_df["predict_ven_p"].values)
        metrics['cmin_first_true'] = np.min(cmin_first_df["Cp"].values)
    else:
        metrics['cmin_first_pred'] = np.nan
        metrics['cmin_first_true'] = np.nan
    
    # 最后一次给药后的指标 (time >= 120)
    last_mask = df["time"] >= 120
    if last_mask.any():
        last_df = df[last_mask]
        if len(last_df) > 1:
            metrics['auc_last_pred'] = AUC_function(
                last_df["time"], 
                last_df["predict_ven_p"]
            )
            metrics['auc_last_true'] = AUC_function(
                last_df["time"], 
                last_df["Cp"]
            )
        else:
            metrics['auc_last_pred'] = np.nan
            metrics['auc_last_true'] = np.nan
    else:
        metrics['auc_last_pred'] = np.nan
        metrics['auc_last_true'] = np.nan
    
    # 最后一次给药的谷浓度
    cmin_last_mask = df["time"] == cmin_last_time
    if cmin_last_mask.any():
        cmin_last_df = df[cmin_last_mask]
        metrics['cmin_last_pred'] = np.min(cmin_last_df["predict_ven_p"].values)
        metrics['cmin_last_true'] = np.min(cmin_last_df["Cp"].values)
    else:
        metrics['cmin_last_pred'] = np.nan
        metrics['cmin_last_true'] = np.nan
    # 第一次给药的峰浓度（取time小于120的最大浓度点） 以及第一次给药的峰浓度所在的时间
    cmax_first_duration = df[(df["time"] < 120)]
    if ~cmax_first_duration["Cp"].isna().all():
        metrics['cmax_first_pred'] = np.max(cmax_first_duration["predict_ven_p"].values)
        metrics['cmax_first_true'] = np.max(cmax_first_duration["Cp"].values)
        # 取cmax_first_duration中Cp最大时的time
        idx_cmax_first_true = cmax_first_duration["Cp"].idxmax()
        metrics["tmax_first_true"] = cmax_first_duration.loc[idx_cmax_first_true, "time"]
        idx_cmax_first_pred = cmax_first_duration["predict_ven_p"].idxmax()
        metrics["tmax_first_pred"] = cmax_first_duration.loc[idx_cmax_first_pred, "time"]
    else:
        metrics['cmax_first_pred'] = np.nan
        metrics['cmax_first_true'] = np.nan
        metrics["tmax_first_true"] = np.nan
        metrics["tmax_first_pred"] = np.nan
    
    # 最后一次给药的峰浓度（取time超过120后的最大浓度点）
    cmax_last_duration = df[df["time"] > 120]
    if len(cmax_last_duration) > 0 and not cmax_last_duration["Cp"].isna().all():
        metrics['cmax_last_pred'] = np.max(cmax_last_duration["predict_ven_p"].values)
        metrics['cmax_last_true'] = np.max(cmax_last_duration["Cp"].values)
        # 取cmax_last_duration中Cp最大时的time
        idx_cmax_last_true = cmax_last_duration["Cp"].idxmax()
        metrics["tmax_last_true"] = cmax_last_duration.loc[idx_cmax_last_true, "time"]
        idx_cmax_last_pred = cmax_last_duration["predict_ven_p"].idxmax()
        metrics["tmax_last_pred"] = cmax_last_duration.loc[idx_cmax_last_pred, "time"]
    else:
        metrics['cmax_last_pred'] = np.nan
        metrics['cmax_last_true'] = np.nan
        metrics["tmax_last_true"] = np.nan
        metrics["tmax_last_pred"] = np.nan
    # for key, value in metrics.items():
    #     print(f"{key}: {value}")
    return metrics

def main(args):
    mode = args.mode
    date = args.date
    os.makedirs(f"evaluate/{mode}_{date}",exist_ok=True)
    #计算poppk的预测结果与真实值的对比
    poppk_result = pd.DataFrame()
    for i in range(0, 5):
        table_path = f"evaluate/ibru_poppk/sim_scm_log_00{i}"
        # 读取tab文件（跳过前两行：TABLE NO. 和列名）
        # 使用read_csv读取，指定分隔符为空白字符
        poppk_data = pd.read_csv(
            table_path, 
            sep=r'\s+',  # 空白字符分隔
            skiprows=1,  # 跳过第一行 "TABLE NO.  1"
            header=0,    # 第二行是列名
            engine='python'
        )
        # 清理列名（去除前后空格）
        poppk_data.columns = poppk_data.columns.str.strip()
        # 转换数据类型（科学计数法会自动转换）
        poppk_data['ID'] = pd.to_numeric(poppk_data['ID'], errors='coerce')
        poppk_data['REP'] = pd.to_numeric(poppk_data['REP'], errors='coerce')
        poppk_data['TIME'] = pd.to_numeric(poppk_data['TIME'], errors='coerce')
        poppk_data['ODV'] = pd.to_numeric(poppk_data['ODV'], errors='coerce')
        poppk_data['IPRED'] = pd.to_numeric(poppk_data['IPRED'], errors='coerce')
        
        # 过滤掉REP=0的数据（初始值）
        poppk_data = poppk_data[poppk_data['REP'] > 0].copy()
        
        # 对每个ID的每个TIME，计算500个REP的IPRED中位数
        poppk_aggregated = []
        for id_val in poppk_data['ID'].unique():
            id_data = poppk_data[poppk_data['ID'] == id_val].copy()
            
            for time_val in id_data['TIME'].unique():
                time_data = id_data[id_data['TIME'] == time_val].copy()
                
                # 计算IPRED的中位数（500个复制品）
                # 注意：IPRED是LOG过的值
                ipred_median = time_data['IPRED'].median()
                
                # EXP反向处理：IPRED是LOG过的，需要EXP(IPRED)得到原始浓度值
                ipred_exp = np.exp(ipred_median)
                
                # ODV（真实值）：对于同一个ID和TIME，ODV应该相同（因为是真实观测值）
                # 取第一个非零值，如果全为零则取第一个值
                odv_values = time_data['ODV'].values
                odv_nonzero = odv_values[odv_values > 0]
                if len(odv_nonzero) > 0:
                    odv_val = odv_nonzero[0]  # 取第一个非零值
                else:
                    odv_val = odv_values[0] if len(odv_values) > 0 else 0.0
                
                poppk_aggregated.append({
                    'ID': int(id_val),
                    'time': time_val,
                    'predict_ven_p': ipred_exp,  # 预测值（已EXP处理）
                    'Cp': odv_val,  # 真实值
                    'fold': i
                })
        
        poppk_df = pd.DataFrame(poppk_aggregated)
        
        # 排序：按ID和time排序，与AI模型结果格式一致
        poppk_df = poppk_df.sort_values(by=["ID", "time"]).reset_index(drop=True)
        
        # 过滤掉ODV为0或NaN的数据点（没有真实观测值）
        poppk_df = poppk_df[(poppk_df['Cp'] > 0) & (~poppk_df['Cp'].isna())].copy()
        
        # 计算药代动力学指标
        cmin_last_time_lst = [a for a in np.linspace(4, 10, 7) * 24]
        for id_val in poppk_df['ID'].unique():
            poppk_id = poppk_df[poppk_df['ID'] == id_val].copy().reset_index(drop=True)
            
            # 确定cmin_last_time
            cmin_last_time = [a for a in cmin_last_time_lst if a in poppk_id["time"].values]
            if len(cmin_last_time) > 0:
                cmin_last_time = cmin_last_time[0]
            else:
                cmin_last_time = max(poppk_id["time"].values)
            
            # 计算药代动力学指标
            pk_metrics = calculate_pk_metrics(poppk_id, cmin_last_time)
            
            # 将指标添加到DataFrame
            for key, value in pk_metrics.items():
                poppk_id[key] = value
            
            poppk_id["y_true"] = poppk_id["Cp"]
            poppk_id["y_pred"] = poppk_id["predict_ven_p"]
            
            poppk_result = pd.concat([poppk_result, poppk_id], axis=0)
    # 计算poppk的metrics
    if len(poppk_result) > 0:
        true_col = [col for col in poppk_result.columns if "true" in col]
        pred_col = [col for col in poppk_result.columns if "pred" in col]
        keep_col = ["ID", "time", "fold"] + pred_col + true_col
        poppk_pred_true = poppk_result.loc[:, keep_col]
        poppk_metrics = cal_metrics(poppk_pred_true)
        poppk_metrics["model"] = "PopPK"
        poppk_metrics.to_csv(f"evaluate/{mode}_{date}/poppk_metrics.csv", index=False)

    metrics_all = pd.DataFrame()
    metrics_all = pd.concat([metrics_all,poppk_metrics],axis=0)
    for epoch in np.linspace(0,195,40):
        leaveone_result = pd.DataFrame()
        for i in range(0,5):
            folder = f"log/finetune/RNN-linear-model_size=M-log_id=nested_cv_fold{i}"
            y_pred_raw = pd.read_csv(f"{folder}/result/mode=valid_epoch={str(int(epoch))}.csv")
            y_pred_raw = y_pred_raw.loc[:,["ID","time","predict_ven_p","Cp"]]
            y_pred_raw = y_pred_raw.sort_values(by=["ID","time"]).reset_index(drop=True)
            y_pred_raw = y_pred_raw.dropna(subset=["Cp"])
            # merged_df["Cp"] = merged_df["Cp"].apply(lambda x: np.log(x + 1) if x > 0 else x + 1) 对cp和predict_ven_p进行log逆变换
            # y_pred_raw["Cp"] = y_pred_raw.apply(lambda x: np.exp(x["Cp"]) - 1 if x["time"] != 0 else x["Cp"], axis=1)
            # y_pred_raw["predict_ven_p"] = y_pred_raw.apply(lambda x: np.exp(x["predict_ven_p"]) - 1 if x["time"] != 0 else x["predict_ven_p"], axis=1)
            #在计算metric之前应该分别对每个id提取一些药代动力学的指标，包括第一次给药后的AUC，最后一次给药后的AUC，最后一次给药前的谷浓度
            #因为最后一个周期的cmin不一定会出现在168/192或者更后面的24的倍数，所以请加一个前置判断，决定这个id的cmin_last应该取哪个时间点的值
            cmin_last_time_lst = [a for a in np.linspace(4,10,7)*24]
            for id in y_pred_raw["ID"].unique():
                y_pred_raw_id = y_pred_raw.loc[y_pred_raw["ID"]==id,:].reset_index(drop=True)
                cmin_last_time = [a for a in cmin_last_time_lst if a in y_pred_raw_id["time"].values]
                if len(cmin_last_time) > 0:
                    cmin_last_time = cmin_last_time[0]
                else:
                    cmin_last_time = max(y_pred_raw_id["time"].values)

                # 计算药代动力学指标
                pk_metrics = calculate_pk_metrics(y_pred_raw_id, cmin_last_time)
                
                # 将指标添加到DataFrame（为所有行添加相同的指标值）
                for key, value in pk_metrics.items():
                    y_pred_raw_id[key] = value
                
                y_pred_raw_id["y_true"] = y_pred_raw_id["Cp"]
                y_pred_raw_id["y_pred"] = y_pred_raw_id["predict_ven_p"]
                
                y_pred_raw_id['fold'] = i
                leaveone_result = pd.concat([leaveone_result,y_pred_raw_id],axis=0)
        true_col = [col for col in leaveone_result.columns if "true" in col]
        pred_col = [col for col in leaveone_result.columns if "pred" in col]
        keep_col = ["ID", "time", "fold"] + pred_col + true_col
        pred_true_id = leaveone_result.loc[:,keep_col]
        metrics_iso = cal_metrics(pred_true_id)
        metrics_iso["epoch"] = int(epoch)
        metrics_iso["model"] = "RNN"
        metrics_iso.to_csv(f"evaluate/{mode}_{date}/metrics_{epoch}.csv")
        metrics_all = pd.concat([metrics_all,metrics_iso],axis=0)

    os.makedirs(f"evaluate/{mode}_{date}/figures",exist_ok=True)
    for fig_id in leaveone_result["ID"].unique():
        fig = plt.figure(figsize=(10, 6))
        id_df = leaveone_result[leaveone_result["ID"] == fig_id].dropna(subset=["time", "Cp", "predict_ven_p"])
        plt.scatter(id_df["time"], id_df["Cp"], label=f"ID: {fig_id}",color="red")
        plt.scatter(id_df["time"], id_df["predict_ven_p"], label=f"ID: {fig_id}",color="blue")
        plt.legend(loc="upper right")
        plt.savefig(f"evaluate/{mode}_{date}/figures/id_{fig_id}.png")
        plt.close()
        plt.clf()
    #所有轮次结束以后画几个折线图，横轴是epoch，左y轴是rmse_all, 右y轴是F50_all
    os.makedirs(f"evaluate/{mode}_{date}/metrics",exist_ok=True)
    for pa in  ["auc_first","auc_last","cmin_first","cmin_last","cmax_first","cmax_last","tmax_first","tmax_last","y","y_last"]:
        metrics_pa = metrics_all[metrics_all["parameter"]==pa].copy()
        metrics_pa = metrics_pa[metrics_pa["epoch"]>0].copy()
        # 确保所有列都是数值类型
        metrics_pa["epoch"] = pd.to_numeric(metrics_pa["epoch"], errors='coerce')
        metrics_pa["rmse_all"] = pd.to_numeric(metrics_pa["rmse_all"], errors='coerce')
        metrics_pa["F50_all"] = pd.to_numeric(metrics_pa["F50_all"], errors='coerce')

        # 排序
        metrics_pa = metrics_pa.sort_values("epoch").reset_index(drop=True)

        plt.figure(figsize=(10, 6))
        ax1 = plt.gca()

        # 折线图
        line1 = ax1.plot(metrics_pa["epoch"], metrics_pa["rmse_all"], label="RMSE", color="b", marker="o")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("RMSE", color="b")
        ax1.tick_params(axis='y', labelcolor="b")
        # 使用自动刻度，确保显示合理的数值
        ax1.yaxis.set_major_locator(plt.MaxNLocator(nbins=6))
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.0f}'))

        ax2 = ax1.twinx()
        line2 = ax2.plot(metrics_pa["epoch"], metrics_pa["F50_all"], label="F50", color="g", marker="s")
        ax2.set_ylabel("F50", color="g")
        ax2.tick_params(axis='y', labelcolor="g")
        # 使用自动刻度，确保显示合理的数值
        ax2.yaxis.set_major_locator(plt.MaxNLocator(nbins=6))
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.1f}'))

        # 合并图例
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc="upper right")

        plt.title(f"Metrics vs Epoch ({mode}_{date})")
        plt.tight_layout()
        plt.savefig(f"evaluate/{mode}_{date}/metrics/metrics_{pa}.png")
        plt.close()
        plt.clf()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="nested")
    parser.add_argument("--date", type=str, default="1208_para_ok")
    args = parser.parse_args()
    main(args)

