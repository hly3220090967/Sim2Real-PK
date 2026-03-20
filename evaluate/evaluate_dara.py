"""
评估训练结果的代码
流程：
1. 读取finetune数据集，提取每个ID的时间窗口信息
2. 读取poppk数据和神经网络验证数据
3. 根据三个时间窗口计算药代动力学指标
4. 使用metrics计算结果
5. 画图、输出结果表格
"""
import os
import pandas as pd
import numpy as np
from metrics import cal_metrics
import matplotlib.pyplot as plt
import argparse


def AUC_function(time, conc):
    """计算AUC（梯形法）"""
    # 改成单位时间内AUC，用梯形法结果除以总时长
    # 先判断时间长度，避免除以0
    time_span = np.max(time) - np.min(time)
    if time_span > 0:
        return np.trapezoid(conc, time) / time_span
    else:
        return np.nan


def load_finetune_data(drug_name="dara", num_folds=5, dose_interval=7):
    """
    读取并合并finetune数据集，提取每个ID的时间窗口信息
    
    Args:
        drug_name: 药物名称，默认"dara"
        num_folds: fold数量，默认5
    
    Returns:
        merged_df: 合并后的数据
        id_time_windows: 每个ID的时间窗口信息字典
    """
    data_dir = f"data/{drug_name}/finetune_data/fivefold_cv"
    all_folds = []
    
    # 读取所有fold的验证数据
    for i in range(num_folds):
        file_path = f"{data_dir}/valid_fold_{i}.csv"
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            df['fold'] = i
            all_folds.append(df)
        else:
            print(f"Warning: {file_path} not found")
    
    if not all_folds:
        raise FileNotFoundError(f"No valid fold files found in {data_dir}")
    
    merged_df = pd.concat(all_folds, ignore_index=True)
    merged_df = merged_df.sort_values(by=["ID", "time"]).reset_index(drop=True)
    
    # 提取每个ID的时间窗口信息
    id_time_windows = {}
    for id_val in merged_df["ID"].unique():
        id_df = merged_df[merged_df["ID"] == id_val].copy().reset_index(drop=True)
        
        # 轨迹长度
        trajectory_length = len(id_df)
        
        # 给药次数（dose不为0的行）
        dose_rows = id_df[id_df["dose"] != 0]
        num_doses = len(dose_rows)
        
        # 给药时间点
        dose_times = sorted(dose_rows["time"].unique().tolist())
        
        # 获取有Cp值的时间点
        cp_rows = id_df[id_df["Cp"].notna() & (id_df["Cp"] > 0)]
        cp_times = sorted(cp_rows["time"].unique().tolist()) if len(cp_rows) > 0 else []
        
        # ========== 第一次给药窗口 ==========
        dose_first_time_start = dose_times[0] if len(dose_times) > 0 else None
        if dose_first_time_start is not None:
            # 第二次给药时间作为结束时间，如果没有第二次给药则用第一次给药后24小时
            if len(dose_times) >= 2:
                dose_first_time_end = dose_times[1]
            else:
                dose_first_time_end = dose_first_time_start + dose_interval
        else:
            dose_first_time_end = None
        
        # ========== 稳态浓度窗口 ==========
        dose_ss_time_start = None
        dose_ss_time_end = None
        
        if len(dose_times) >= 5:  # 至少要有5次给药
            dose_5_time = dose_times[4]  # 第5次给药时间（索引4）
            
            # 从第5次给药后开始搜索第一次出现Cp测量值的时间
            cp_after_dose5 = [t for t in cp_times if t > dose_5_time]
            
            if len(cp_after_dose5) > 0:
                first_cp_after_dose5 = min(cp_after_dose5)
                
                # 找到这个测量点的上一次给药时间
                prev_doses = [d for d in dose_times if d <= first_cp_after_dose5]
                if len(prev_doses) > 0:
                    dose_ss_time_start = prev_doses[-1]  # 最后一次给药时间（在测量点之前或等于）
                
                # 找到这个测量点的下一次给药时间
                next_doses = [d for d in dose_times if d > first_cp_after_dose5]
                if len(next_doses) > 0:
                    dose_ss_time_end = next_doses[0]  # 第一次给药时间（在测量点之后）
                else:
                    # 如果没有下一次给药，使用最后一次测量时间或最后一次给药后24小时
                    if len(cp_times) > 0:
                        dose_ss_time_end = max(cp_times)
                    else:
                        dose_ss_time_end = dose_ss_time_start + 24 if dose_ss_time_start is not None else None
        
        # ========== 最后一次给药窗口（仅在给药次数>10时） ==========
        dose_last_time_start = None
        dose_last_time_end = None
        
        if num_doses > 10:
            last_dose_time = dose_times[-1] if len(dose_times) > 0 else None
            
            if last_dose_time is not None:
                # 检查last和last-1给药期间是否有真实Cp值存在
                if len(dose_times) >= 2:
                    last_minus1_dose_time = dose_times[-2]  # 倒数第二次给药时间
                    
                    # 检查在last-1和last给药期间是否有Cp值
                    cp_between = [t for t in cp_times if last_minus1_dose_time < t <= last_dose_time]
                    cp_after_last = [t for t in cp_times if t > last_dose_time]
                    
                    # 如果在这两个期间有Cp值，则设置last窗口
                    if len(cp_between) > 0 or len(cp_after_last) > 0:
                        dose_last_time_start = last_dose_time
                        # 使用最后一次测量时间作为结束时间
                        if len(cp_times) > 0:
                            dose_last_time_end = max(cp_times)
                        else:
                            dose_last_time_end = last_dose_time + 24
        
        id_time_windows[id_val] = {
            "trajectory_length": trajectory_length,
            "num_doses": num_doses,
            "dose_first_time_start": dose_first_time_start,
            "dose_first_time_end": dose_first_time_end,
            "dose_ss_time_start": dose_ss_time_start,
            "dose_ss_time_end": dose_ss_time_end,
            "dose_last_time_start": dose_last_time_start,
            "dose_last_time_end": dose_last_time_end,
            "dose_times": dose_times,
            "cp_times": cp_times
        }
    
    return merged_df, id_time_windows


def calculate_pk_metrics_for_windows(df, df_all, time_windows):
    """
    根据三个时间窗口计算药代动力学指标
    
    Args:
        df: 包含 'time', 'Cp', 'predict_ven_p' 列的DataFrame（单个ID的数据）
        time_windows: 该ID的时间窗口信息字典
    
    Returns:
        dict: 包含三个窗口的指标
            - first: 第一次给药窗口的指标
            - steady_state: 稳态浓度窗口的指标
            - last: 最后一次给药窗口的指标（仅在给药次数>10时）
    """
    metrics = {}
    
    # 获取时间窗口边界
    dose_first_time_start = time_windows.get("dose_first_time_start")
    dose_first_time_end = time_windows.get("dose_first_time_end")
    dose_ss_time_start = time_windows.get("dose_ss_time_start")
    dose_ss_time_end = time_windows.get("dose_ss_time_end")
    dose_last_time_start = time_windows.get("dose_last_time_start")
    dose_last_time_end = time_windows.get("dose_last_time_end")
    
    # ========== 第一次给药窗口 ==========
    if dose_first_time_start is not None and dose_first_time_end is not None:
        first_mask = (df["time"] >= dose_first_time_start) & (df["time"] <= dose_first_time_end)
    else:
        first_mask = pd.Series([False] * len(df), index=df.index)
    
    # 计算第一次给药窗口的指标
    metrics.update(_calculate_window_metrics(df, df_all, first_mask, "first"))
    
    # ========== 稳态浓度窗口 ==========
    if dose_ss_time_start is not None and dose_ss_time_end is not None:
        steady_state_mask = (df["time"] >= dose_ss_time_start) & (df["time"] <= dose_ss_time_end)
    else:
        steady_state_mask = pd.Series([False] * len(df), index=df.index)
    
    # 计算稳态浓度窗口的指标
    metrics.update(_calculate_window_metrics(df, df_all, steady_state_mask, "steady_state"))
    
    # ========== 最后一次给药窗口（仅在给药次数>10时） ==========
    if dose_last_time_start is not None and dose_last_time_end is not None:
        last_mask = (df["time"] >= dose_last_time_start) & (df["time"] <= dose_last_time_end)
    else:
        last_mask = pd.Series([False] * len(df), index=df.index)
    
    # 计算最后一次给药窗口的指标
    metrics.update(_calculate_window_metrics(df, df_all, last_mask, "last"))
    
    return metrics


def _calculate_window_metrics(df, df_all, mask, window_name):
    """
    计算单个窗口的药代动力学指标
    
    Args:
        df: 数据DataFrame
        mask: 时间窗口的布尔掩码
        window_name: 窗口名称（"first", "steady_state", "last"）
        dose_time: 该窗口的给药时间
    
    Returns:
        dict: 该窗口的指标
    """
    metrics = {}
    
    if not mask.any():
        # 如果没有数据，返回NaN
        for metric_name in ["auc", "cmin", "cmax", "tmax"]:
            metrics[f"{metric_name}_{window_name}_pred"] = np.nan
            metrics[f"{metric_name}_{window_name}_true"] = np.nan
        return metrics
    
    window_df = df[mask].copy()
    # 取window_df的最小最大时间，用于从df_all选取更高分辨率的时间点来计算AUC
    window_df_all = df_all[(df_all["time"] >= window_df["time"].min()) & (df_all["time"] <= window_df["time"].max())].copy()
    if len(window_df) > 1:
        # 确保时间排序
        window_df = window_df.sort_values("time")
        metrics[f"auc_{window_name}_pred"] = AUC_function(
            window_df["time"].values,
            window_df["predict_ven_p"].values
        )
        metrics[f"auc_{window_name}_true"] = AUC_function(
            window_df["time"].values,
            window_df["Cp"].values
        )
    else:
        metrics[f"auc_{window_name}_pred"] = np.nan
        metrics[f"auc_{window_name}_true"] = np.nan
    
    # Cmin: 寻找窗口内观测值非0的最小浓度
    cp_values = window_df[window_df["Cp"] != 0]["Cp"].dropna()
    pred_values = window_df_all[window_df_all["predict_ven_p"] != 0]["predict_ven_p"].dropna()
    
    if len(cp_values) > 0:
        metrics[f"cmin_{window_name}_true"] = cp_values.min()
    else:
        metrics[f"cmin_{window_name}_true"] = np.nan
    
    if len(pred_values) > 0:
        metrics[f"cmin_{window_name}_pred"] = pred_values.min()
    else:
        metrics[f"cmin_{window_name}_pred"] = np.nan
    
    # Cmax和Tmax: 窗口内的最大浓度及其对应时间
    if len(cp_values) > 0:
        idx_cmax_true = cp_values.idxmax()
        metrics[f"cmax_{window_name}_true"] = cp_values.max()
        metrics[f"tmax_{window_name}_true"] = window_df.loc[idx_cmax_true, "time"]
    else:
        metrics[f"cmax_{window_name}_true"] = np.nan
        metrics[f"tmax_{window_name}_true"] = np.nan
    
    if len(pred_values) > 0:
        idx_cmax_pred = pred_values.idxmax()
        metrics[f"cmax_{window_name}_pred"] = pred_values.max()
        metrics[f"tmax_{window_name}_pred"] = window_df_all.loc[idx_cmax_pred, "time"]
    else:
        metrics[f"cmax_{window_name}_pred"] = np.nan
        metrics[f"tmax_{window_name}_pred"] = np.nan
    
    return metrics


def load_poppk_data(poppk_dir="evaluate/dara_poppk", num_folds=5, finetune_df=None):
    """
    读取poppk数据并处理
    
    Args:
        poppk_dir: poppk数据目录
        num_folds: fold数量
        finetune_df: finetune数据集，用于修正ID（如果poppk的ID末尾被吞为0）
    
    Returns:
        poppk_df: 处理后的poppk数据
    """
    poppk_result = pd.DataFrame()
    
    for i in range(num_folds):
        table_path = f"{poppk_dir}/sim_scm_log_00{i}"
        if not os.path.exists(table_path):
            print(f"Warning: {table_path} not found")
            continue
        
        # 读取tab文件
        poppk_data = pd.read_csv(
            table_path,
            sep=r'\s+',
            skiprows=1,
            header=0,
            engine='python'
        )
        
        # 清理列名
        poppk_data.columns = poppk_data.columns.str.strip()
        
        # 转换数据类型
        for col in ['ID', 'REP', 'TIME', 'ODV', 'IPRED']:
            if col in poppk_data.columns:
                poppk_data[col] = pd.to_numeric(poppk_data[col], errors='coerce')
        
        # 过滤掉REP=0的数据
        poppk_data = poppk_data[poppk_data['REP'] > 0].copy()
        
        # 对每个ID的每个TIME，计算500个REP的IPRED中位数
        poppk_aggregated = []
        for id_val in poppk_data['ID'].unique():
            id_data = poppk_data[poppk_data['ID'] == id_val].copy()
            
            for time_val in id_data['TIME'].unique():
                time_data = id_data[id_data['TIME'] == time_val].copy()
                
                # 计算IPRED的中位数（IPRED是LOG过的值）
                ipred_median = time_data['IPRED'].median()
                ipred_exp = np.exp(ipred_median)
                
                # ODV（真实值）
                odv_values = time_data['ODV'].values
                odv_nonzero = odv_values[odv_values > 0]
                if len(odv_nonzero) > 0:
                    odv_val = odv_nonzero[0]
                else:
                    odv_val = odv_values[0] if len(odv_values) > 0 else 0.0
                
                poppk_aggregated.append({
                    'ID': int(id_val),
                    'time': time_val,
                    'predict_ven_p': ipred_exp,
                    'Cp': odv_val,
                    'fold': i
                })
        
        poppk_df = pd.DataFrame(poppk_aggregated)
        poppk_df = poppk_df.sort_values(by=["ID", "time"]).reset_index(drop=True)
        

        # time为0时指定predict_ven_p为0
        poppk_df.loc[(poppk_df['time'] == 0), 'predict_ven_p'] = 0
        poppk_result = pd.concat([poppk_result, poppk_df], axis=0)
    
    # 检查并修正ID（如果poppk的ID末尾被吞为0）
    if finetune_df is not None and len(poppk_result) > 0:
        poppk_result = _correct_poppk_ids(poppk_result, finetune_df)
    # 过滤掉ODV为0或NaN的数据点
    poppk_df_clean = poppk_result[(~poppk_result['Cp'].isna())].copy()
    # 过滤掉time不为0时Cp为0的数据点
    poppk_df_clean = poppk_df_clean[~((poppk_df_clean['time'] != 0) & (poppk_df_clean['Cp'] == -1))]
    
    return poppk_result, poppk_df_clean


def _correct_poppk_ids(poppk_df, finetune_df):
    """
    修正poppk数据中的ID（如果末尾被吞为0）
    
    Args:
        poppk_df: poppk数据DataFrame
        finetune_df: finetune数据DataFrame，包含正确的ID
    
    Returns:
        poppk_df: 修正ID后的poppk数据
    """
    # 获取poppk中所有唯一的ID
    poppk_ids = poppk_df['ID'].unique()
    
    # 将ID转换为字符串，找到最大长度
    poppk_id_strs = [str(int(id_val)) for id_val in poppk_ids]
    max_len = max(len(id_str) for id_str in poppk_id_strs) if poppk_id_strs else 0
    
    if max_len == 0:
        return poppk_df
    
    # 将所有ID补全到相同长度（在末尾补0）
    poppk_id_padded = [id_str.ljust(max_len, '0') for id_str in poppk_id_strs]
    
    # 检查补全后是否所有ID末尾都是0
    all_end_with_zero = all(id_padded.endswith('0') for id_padded in poppk_id_padded)
    
    if not all_end_with_zero:
        # 如果并非所有ID末尾都是0，则不需要修正
        return poppk_df
    
    print(f"Detected that all PopPK IDs end with 0 after padding to length {max_len}. Correcting IDs...")
    
    # 获取finetune中所有唯一的ID
    finetune_ids = finetune_df['ID'].unique()
    finetune_id_strs = [str(int(id_val)) for id_val in finetune_ids]
    
    # 创建ID映射：poppk_id -> finetune_id
    id_mapping = {}
    
    # 新逻辑：如果两个ID列表长度一样，直接按排序后的index对齐
    if len(poppk_ids) == len(finetune_ids):
        print(f"PopPK and finetune ID lists have same length ({len(poppk_ids)}). Mapping by sorting index.")
        poppk_ids_sorted = sorted(poppk_ids)
        finetune_ids_sorted = sorted(finetune_ids)
        id_mapping = {poppk_id: int(finetune_id) for poppk_id, finetune_id in zip(poppk_ids_sorted, finetune_ids_sorted)}
        for i, (src, tgt) in enumerate(zip(poppk_ids_sorted, finetune_ids_sorted)):
            print(f"  Mapping PopPK ID {src} -> Finetune ID {tgt}")
    else:
        raise ValueError("PopPK and finetune ID lists have different lengths, fallback to original PopPK IDs.")
    
    # 应用映射
    poppk_df_corrected = poppk_df.copy()
    poppk_df_corrected['ID'] = poppk_df_corrected['ID'].map(id_mapping)
    
    corrected_count = len([k for k, v in id_mapping.items() if k != v])
    print(f"Corrected {corrected_count} out of {len(id_mapping)} IDs")
    
    return poppk_df_corrected


def load_nn_validation_data(folder_template, epoch, num_folds=5):
    """
    读取神经网络验证数据
    
    Args:
        folder_template: 文件夹模板，例如 "log/finetune/RNN-linear-model_size=M-log_id=nested_cv_fold{i}"
        epoch: epoch编号
        num_folds: fold数量
    
    Returns:
        nn_df: 处理后的神经网络数据
    """
    nn_result = pd.DataFrame()
    
    for i in range(num_folds):
        folder = folder_template.format(i=i)
        file_path = f"{folder}/result/mode=valid_epoch={int(epoch)}.csv"
        
        if not os.path.exists(file_path):
            print(f"Warning: {file_path} not found")
            continue
        
        y_pred_raw = pd.read_csv(file_path)
        y_pred_raw = y_pred_raw.loc[:, ["ID", "time", "predict_ven_p", "Cp"]]
        y_pred_raw = y_pred_raw.sort_values(by=["ID", "time"]).reset_index(drop=True)
        y_pred_raw['fold'] = i
        
        nn_result = pd.concat([nn_result, y_pred_raw], axis=0)
    nn_result_clean = nn_result.dropna(subset=["Cp"])
    return nn_result, nn_result_clean


def process_data_with_time_windows(data_df_clean, data_df,id_time_windows):
    """
    为数据添加药代动力学指标
    
    Args:
        data_df: 数据DataFrame（包含ID, time, Cp, predict_ven_p等列）
        id_time_windows: 每个ID的时间窗口信息字典
    
    Returns:
        result_df: 添加了指标的数据
    """
    result_df = pd.DataFrame()
    
    for id_val in data_df_clean["ID"].unique():
        id_df_clean = data_df_clean[data_df_clean["ID"] == id_val].copy().reset_index(drop=True)
        id_df = data_df[data_df["ID"] == id_val].copy().reset_index(drop=True)
        # 获取该ID的时间窗口信息
        if id_val in id_time_windows:
            time_windows = id_time_windows[id_val]
        else:
            # 如果没有时间窗口信息，尝试从数据中推断（简化版本）
            dose_rows = id_df_clean[id_df_clean.get("dose", pd.Series([0] * len(id_df_clean))) != 0]
            dose_times = sorted(dose_rows["time"].unique().tolist()) if len(dose_rows) > 0 else []
            cp_rows = id_df_clean[id_df_clean["Cp"].notna() & (id_df_clean["Cp"] > 0)]
            cp_times = sorted(cp_rows["time"].unique().tolist()) if len(cp_rows) > 0 else []
            
            # 简化推断：只设置基本字段，不进行完整的时间窗口计算
            dose_first_time_start = dose_times[0] if len(dose_times) > 0 else None
            dose_first_time_end = dose_times[1] if len(dose_times) > 1 else (dose_first_time_start + 24 if dose_first_time_start is not None else None)
            
            time_windows = {
                "trajectory_length": len(id_df_clean),
                "num_doses": len(dose_rows),
                "dose_first_time_start": dose_first_time_start,
                "dose_first_time_end": dose_first_time_end,
                "dose_ss_time_start": None,
                "dose_ss_time_end": None,
                "dose_last_time_start": None,
                "dose_last_time_end": None,
                "dose_times": dose_times,
                "cp_times": cp_times
            }
        
        # 计算药代动力学指标
        pk_metrics = calculate_pk_metrics_for_windows(id_df_clean, id_df, time_windows)
        
        # 将指标添加到DataFrame
        for key, value in pk_metrics.items():
            id_df_clean[key] = value
        
        id_df_clean["y_true"] = id_df_clean["Cp"]
        id_df_clean["y_pred"] = id_df_clean["predict_ven_p"]
        # ss_flag: 标记是否在稳态浓度窗口内
        dose_ss_time_start = time_windows.get("dose_ss_time_start")
        id_df_clean["ss_flag"] = (id_df_clean["time"] >= dose_ss_time_start) if dose_ss_time_start is not None else False
        result_df = pd.concat([result_df, id_df_clean], axis=0)
    
    return result_df


def prepare_plot_data(pred_true_df, model_name="PopPK", epoch=None):
    """
    将pred_true格式的数据转换为画图用的长格式数据
    
    Args:
        pred_true_df: 包含ID, time, fold, ss_flag以及各种_true和_pred列的数据框
        model_name: 模型名称，如"PopPK"或"RNN"
        epoch: epoch编号（仅用于RNN模型）
    
    Returns:
        plot_df: 包含ID, fold, time, pred, true, metrics列的数据框
    """
    plot_data_list = []
    
    # 获取所有的true和pred列
    true_col = [col for col in pred_true_df.columns if "true" in col]
    pred_col = [col for col in pred_true_df.columns if "pred" in col]
    
    # 定义需要保留原始time的指标（每个ID有多个值）
    time_varying_metrics = ["y"]
    
    # 处理每个指标对
    for true_col_name in true_col:
        # 找到对应的pred列
        metric_base = true_col_name.replace("_true", "")
        pred_col_name = None
        
        # 尝试找到对应的pred列
        for pcol in pred_col:
            if pcol.replace("_pred", "") == metric_base:
                pred_col_name = pcol
                break
        
        if pred_col_name is None:
            continue
        
        # 判断这个指标是时间变化的还是固定的
        is_time_varying = any(metric_base in tvm for tvm in time_varying_metrics)
        
        if is_time_varying:
            # 对于y，保留原始time，每个ID有多个值
            # 需要包含ss_flag来区分y和y_ss
            if "ss_flag" in pred_true_df.columns:
                metric_df = pred_true_df[["ID", "time", "fold", "ss_flag", true_col_name, pred_col_name]].copy()
            else:
                metric_df = pred_true_df[["ID", "time", "fold", true_col_name, pred_col_name]].copy()
                metric_df["ss_flag"] = False
            
            metric_df = metric_df.dropna(subset=[true_col_name, pred_col_name])
            
            if len(metric_df) > 0:
                # 处理y（所有数据）
                y_df = metric_df.copy()
                y_df = y_df.rename(columns={
                    true_col_name: "true",
                    pred_col_name: "pred"
                })
                y_df["metrics"] = "y"
                y_df["model"] = model_name
                if epoch is not None:
                    y_df["epoch"] = epoch
                # 移除ss_flag列（如果存在）
                if "ss_flag" in y_df.columns:
                    y_df = y_df.drop(columns=["ss_flag"])
                plot_data_list.append(y_df)
                
                # 处理y_ss（只保留ss_flag=True的数据）
                if "ss_flag" in metric_df.columns:
                    y_ss_df = metric_df[metric_df["ss_flag"] == True].copy()
                    if len(y_ss_df) > 0:
                        y_ss_df = y_ss_df.rename(columns={
                            true_col_name: "true",
                            pred_col_name: "pred"
                        })
                        y_ss_df["metrics"] = "y_ss"
                        y_ss_df["model"] = model_name
                        if epoch is not None:
                            y_ss_df["epoch"] = epoch
                        y_ss_df = y_ss_df.drop(columns=["ss_flag"])
                        plot_data_list.append(y_ss_df)
        else:
            # 对于auc, cmax等，time置0，每个ID在每个窗口只有一个值
            # 需要按ID和fold分组，取第一个值（因为这些指标在同一个窗口内应该是相同的）
            metric_df = pred_true_df[["ID", "time", "fold", true_col_name, pred_col_name]].copy()
            metric_df = metric_df.dropna(subset=[true_col_name, pred_col_name])
            
            if len(metric_df) > 0:
                # 按ID和fold分组，取第一个值，并将time置0
                # 注意：同一个ID和fold可能有多个窗口（first, steady_state, last），
                # 但每个窗口内的值应该是相同的，所以取first()即可
                grouped = metric_df.groupby(["ID", "fold"]).first().reset_index()
                grouped["time"] = 0
                grouped = grouped.rename(columns={
                    true_col_name: "true",
                    pred_col_name: "pred"
                })
                grouped["metrics"] = metric_base
                grouped["model"] = model_name
                if epoch is not None:
                    grouped["epoch"] = epoch
                plot_data_list.append(grouped)
    
    if len(plot_data_list) == 0:
        return pd.DataFrame(columns=["ID", "fold", "time", "pred", "true", "metrics", "model"])
    
    # 合并所有数据
    plot_df = pd.concat(plot_data_list, axis=0, ignore_index=True)
    
    # 确保列的顺序
    base_cols = ["ID", "fold", "time", "pred", "true", "metrics", "model"]
    if epoch is not None:
        base_cols.insert(-1, "epoch")
    plot_df = plot_df[base_cols]
    
    return plot_df


def plot_metrics_vs_epoch(metrics_all, output_dir, mode, date):
    """
    绘制指标随epoch变化的折线图
    
    Args:
        metrics_all: 所有指标的DataFrame
        output_dir: 输出目录
        mode: 模式
        date: 日期
    """
    os.makedirs(f"{output_dir}/metrics", exist_ok=True)
    
    # 获取所有唯一的参数名称
    if "parameter" in metrics_all.columns:
        unique_params = metrics_all["parameter"].unique()
    else:
        unique_params = ["auc_first", "auc_last", "cmin_first", "cmin_last",
                        "cmax_first", "cmax_last", "tmax_first", "tmax_last",
                        "y", "y_last"]
    
    for pa in unique_params:
        metrics_pa = metrics_all[metrics_all["parameter"] == pa].copy()
        metrics_pop = metrics_pa[metrics_pa["model"] == "PopPK"].copy()
        # 过滤掉epoch <= 0的数据（如果有）
        if "epoch" in metrics_pa.columns:
            metrics_pa = metrics_pa[pd.to_numeric(metrics_pa["epoch"], errors='coerce') >= 0].copy()
        
        if len(metrics_pa) == 0:
            continue
        
        # 确保所有列都是数值类型
        metrics_pa["epoch"] = pd.to_numeric(metrics_pa["epoch"], errors='coerce')
        metrics_pa["rmse_all"] = pd.to_numeric(metrics_pa["rmse_all"], errors='coerce')
        metrics_pa["F30_all"] = pd.to_numeric(metrics_pa["F30_all"], errors='coerce')
        metrics_pop["rmse_all"] = pd.to_numeric(metrics_pop["rmse_all"], errors='coerce')
        metrics_pop["F30_all"] = pd.to_numeric(metrics_pop["F30_all"], errors='coerce')
        # 排序
        metrics_pa = metrics_pa.sort_values("epoch").reset_index(drop=True)
        
        plt.figure(figsize=(10, 6))
        ax1 = plt.gca()
        
        # 折线图
        line1 = ax1.plot(metrics_pa["epoch"], metrics_pa["rmse_all"], label="RMSE", color="b", marker="o")
        # 增加PopPK的RMSE作为基准虚线
        if not metrics_pop.empty:
            ax1.axhline(
                y=metrics_pop["rmse_all"].iloc[0],
                color="r", linestyle="--", linewidth=2, label="PopPK RMSE"
            )
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("RMSE", color="b")
        ax1.tick_params(axis='y', labelcolor="b")
        ax1.yaxis.set_major_locator(plt.MaxNLocator(nbins=6))
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.0f}'))
        
        ax2 = ax1.twinx()
        line2 = ax2.plot(metrics_pa["epoch"], metrics_pa["F30_all"], label="F30", color="g", marker="s")
        if not metrics_pop.empty:
            ax2.axhline(
                y=metrics_pop["F30_all"].iloc[0],
                color="g", linestyle="--", linewidth=2, label="PopPK F30"
            )
        ax2.set_ylabel("F30", color="g")
        ax2.tick_params(axis='y', labelcolor="g")
        ax2.yaxis.set_major_locator(plt.MaxNLocator(nbins=6))
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.1f}'))
        
        # 合并图例
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc="upper right")
        
        plt.title(f"Metrics vs Epoch - {pa} ({mode}_{date})")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/metrics/metrics_{pa}.png")
        plt.close()
        plt.clf()


def main(args):
    mode = args.mode
    date = args.date
    drug_name = args.drug_name if hasattr(args, 'drug_name') else "dara"
    dose_interval = args.dose_interval
    output_dir = f"evaluate/{mode}_{date}"
    os.makedirs(output_dir, exist_ok=True)
    
    # 步骤1: 读取finetune数据集，提取时间窗口信息
    print("Step 1: Loading finetune data and extracting time windows...")
    finetune_df, id_time_windows = load_finetune_data(drug_name=drug_name, num_folds=5, dose_interval = dose_interval)
    print(f"Loaded {len(finetune_df)} records from finetune data")
    print(f"Extracted time windows for {len(id_time_windows)} IDs")
    
    # 步骤2: 读取poppk数据
    print("\nStep 2: Loading PopPK data...")
    poppk_df, poppk_df_clean = load_poppk_data(poppk_dir=f"evaluate/{drug_name}_poppk", num_folds=5, finetune_df=finetune_df)
    print(f"Loaded {len(poppk_df)} records from PopPK data")
    
    # 为poppk数据添加指标
    poppk_result = process_data_with_time_windows(poppk_df_clean, poppk_df, id_time_windows)
    poppk_df.to_csv(f"{output_dir}/ind_curve_pop.csv", index=False)
    metrics_all = pd.DataFrame()
    plot_data_all = pd.DataFrame()
    
    # 计算poppk的metrics
    poppk_metrics = pd.DataFrame()
    poppk_plot_data = pd.DataFrame()
    if len(poppk_result) > 0:
        true_col = [col for col in poppk_result.columns if "true" in col]
        pred_col = [col for col in poppk_result.columns if "pred" in col]
        keep_col = ["ID", "time", "fold", "ss_flag"] + pred_col + true_col
        poppk_pred_true = poppk_result.loc[:, keep_col]
        
        # 计算 first 和 last 窗口的 metrics（cal_metrics 支持）
        # 自动识别有哪些成对的true和pred，传入cal_metrics计算metrics
        para = [col.replace("_true", "") for col in true_col] + ["y", "y_ss"]
        poppk_metrics = cal_metrics(poppk_pred_true, para)
        poppk_metrics["model"] = "PopPK"
        if len(poppk_metrics) > 0:
            metrics_all = pd.concat([metrics_all, poppk_metrics], axis=0)
        if len(poppk_plot_data) > 0:
            plot_data_all = pd.concat([plot_data_all, poppk_plot_data], axis=0)

        poppk_metrics_fold_set = poppk_metrics.copy()
        poppk_metrics_fold_set["fold"] = 99
        for fold in range(5):
            poppk_pred_true_single_fold = poppk_pred_true[poppk_pred_true["fold"] == fold]
            poppk_metrics_fold = cal_metrics(poppk_pred_true_single_fold, para)
            poppk_metrics_fold["model"] = "PopPK"       
            poppk_metrics_fold["fold"] = fold  
            poppk_metrics_fold_set = pd.concat([poppk_metrics_fold_set, poppk_metrics_fold], axis=0)
        poppk_metrics_fold_set.to_csv(f"{output_dir}/poppk_metrics.csv", index=False)
        print(f"PopPK metrics saved to {output_dir}/poppk_metrics.csv")
        # 生成画图数据
        poppk_plot_data = prepare_plot_data(poppk_pred_true, model_name="PopPK")
        if len(poppk_plot_data) > 0:
            poppk_plot_data.to_csv(f"{output_dir}/poppk_plot_data.csv", index=False)
            print(f"PopPK plot data saved to {output_dir}/poppk_plot_data.csv")
    
    # 步骤3: 读取神经网络验证数据并计算指标
    print("\nStep 3: Processing neural network validation data...")

    

    
    folder_template = args.folder_template if hasattr(args, 'folder_template') else \
        "log/finetune/RNN-linear-model_size=M-log_id=nested_cv_fold{i}"
    
    epochs = np.linspace(0, 300, 61) if not hasattr(args, 'epochs') else args.epochs
    
    # 用于画图的epoch列表（只处理第0轮和第300轮）
    plot_epochs = [0, 300]
    
    for epoch in epochs:
        epoch = int(epoch)
        print(f"Processing epoch {epoch}...")
        
        nn_df, nn_df_clean = load_nn_validation_data(folder_template, epoch, num_folds=5)
        
        if len(nn_df) == 0:
            continue
        
        # 为神经网络数据添加指标
        nn_result = process_data_with_time_windows(nn_df_clean, nn_df, id_time_windows)
        
        if len(nn_result) > 0:
            true_col = [col for col in nn_result.columns if "true" in col]
            pred_col = [col for col in nn_result.columns if "pred" in col]
            keep_col = ["ID", "time", "fold", "ss_flag"] + pred_col + true_col
            pred_true_id = nn_result.loc[:, keep_col]
            
            # 计算 first 和 last 窗口的 metrics（cal_metrics 支持）
            para = [col.replace("_true", "") for col in true_col] + ["y", "y_ss"]
            metrics_iso = cal_metrics(pred_true_id, para)
            metrics_iso["epoch"] = epoch
            metrics_iso["model"] = "RNN"
            metrics_all = pd.concat([metrics_all, metrics_iso], axis=0)
            metrics_fold_set = metrics_iso.copy()
            metrics_fold_set["fold"] = 99
            for fold in range(5):
                pred_true_single_fold = pred_true_id[pred_true_id["fold"] == fold]
                metrics_fold = cal_metrics(pred_true_single_fold, para)
                metrics_fold["epoch"] = epoch
                metrics_fold["model"] = "RNN"       
                metrics_fold["fold"] = fold  
                metrics_fold_set = pd.concat([metrics_fold_set, metrics_fold], axis=0)
            metrics_fold_set.to_csv(f"{output_dir}/metrics_{epoch}.csv", index=False)
            # 生成画图数据（只处理第0轮和第300轮）
            if epoch in plot_epochs:
                nn_plot_data = prepare_plot_data(pred_true_id, model_name="RNN", epoch=epoch)
                nn_df.to_csv(f"{output_dir}/ind_curve_nn_epoch_{epoch}.csv", index=False)
                if len(nn_plot_data) > 0:
                    plot_data_all = pd.concat([plot_data_all, nn_plot_data], axis=0)
                    nn_plot_data.to_csv(f"{output_dir}/nn_plot_data_epoch_{epoch}.csv", index=False)
                    print(f"Neural network plot data for epoch {epoch} saved to {output_dir}/nn_plot_data_epoch_{epoch}.csv")
    
    # 保存所有metrics
    metrics_all.to_csv(f"{output_dir}/all_metrics.csv", index=False)
    print(f"\nAll metrics saved to {output_dir}/all_metrics.csv")
    
    # 保存所有画图数据
    if len(plot_data_all) > 0:
        plot_data_all.to_csv(f"{output_dir}/all_plot_data.csv", index=False)
        print(f"All plot data saved to {output_dir}/all_plot_data.csv")
    
    # 步骤4: 画图
    print("\nStep 4: Generating plots...")
    
    # 绘制每个ID的预测vs真实值散点图
    os.makedirs(f"{output_dir}/figures", exist_ok=True)
    if len(nn_result) > 0:
        for fig_id in nn_result["ID"].unique():
            fig = plt.figure(figsize=(10, 6))
            id_df = nn_result[nn_result["ID"] == fig_id].dropna(subset=["time", "Cp", "predict_ven_p"])
            if len(id_df) > 0:
                plt.scatter(id_df["time"], id_df["Cp"], label=f"True ID: {fig_id}", color="red", alpha=0.6)
                plt.scatter(id_df["time"], id_df["predict_ven_p"], label=f"Pred ID: {fig_id}", color="blue", alpha=0.6)
                plt.xlabel("Time")
                plt.ylabel("Concentration")
                plt.legend(loc="upper right")
                plt.title(f"ID {fig_id}: True vs Predicted")
                plt.savefig(f"{output_dir}/figures/id_{fig_id}.png")
                plt.close()
                plt.clf()
    
    # 绘制指标随epoch变化的折线图
    plot_metrics_vs_epoch(metrics_all, output_dir, mode, date)
    
    print(f"\nAll results saved to {output_dir}/")
    print("Evaluation completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="outer")
    parser.add_argument("--date", type=str, default="0119_dara_pop_highdim_256_cmax0.1_lr0.0005_neweval")
    parser.add_argument("--drug_name", type=str, default="dara")
    parser.add_argument("--dose_interval", type=int, default=7)
    parser.add_argument("--folder_template", type=str, 
                       default="log/finetune/RNN-residue-model_size=M-log_id=0119_dara_pop_highdim_256_cmax0.1_lr0.0005_{i}")
    args = parser.parse_args()
    main(args)
