import pandas as pd
import numpy  as np
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity

import sys
sys.path.append('.')
import matplotlib.pyplot as plt
from data.dara.drug_config import *
from data.dara.generate_PK import *



def get_dose(id_df, time_col="TIME"):
    id_df = id_df.copy()
    dose_rows = id_df[id_df["MDV"] == 1].copy()
    if not dose_rows.empty:
        dose_rows["dose_time"] = dose_rows[time_col].apply(lambda x: float(str(x)[:-3]) if str(x).endswith(".01") else x)
        dose_rows["duration"] = dose_rows.apply(lambda x: round(x["AMT"]/x["RATE"], 2), axis=1)
        dose_rows["dose"] = dose_rows["AMT"]
    dose_time = dose_rows["dose_time"].to_list()
    # 获取协变量（每个ID的协变量值相同，取第一行即可）
    first_row = dose_rows.iloc[0]
    # 注意：这里仍然使用meal和CYP3Ai，如果dara药物需要不同的协变量，需要修改pk_params函数
    # 暂时使用默认值或从数据中读取（如果存在）
    weight = first_row.get('WEIGHT', 0)  # 如果不存在meal列，使用默认值0
    alb = first_row.get('ALB', 0)  # 如果不存在CYP3Ai列，使用默认值0
    tpmm = first_row.get('TPMM',0)
    sex = first_row.get('SEX',0)
    ID = first_row.get('ID',0)
    t, Cp, C3 = calculate_pk(dose_rows,dose_time, weight, alb, tpmm, sex, solve_interval=20)
    
    output = pd.DataFrame({"ID": np.full(len(t), ID), "time": t, "Cp": Cp})

    # 这里切换为：保留最能体现曲线形状的点，尤其是每一段的最高点、最低点、拐点等等
    # 主要方法：1. 保留每个峰值、谷值、拐点；2. 保留头/尾点；3. 依然可选等间隔点
    cp_values = output["Cp"].values
    dose_rows["dose_duration"] = dose_rows["dose_time"]+dose_rows["duration"]
    action_time = np.concatenate([dose_rows["dose_time"].values, dose_rows["dose_duration"].values])
    #根据action发生的时间点，去输出中找到每个时间点最接近的时间对应的索引
    action_indices = []
    for time in action_time:
        closest_index = np.argmin(np.abs(output["time"] - time))
        action_indices.append(closest_index)
    action_flags = np.zeros(len(output))
    action_flags[action_indices] = 1
    final_indices = extract_key_indices_adaptive(cp_values, action_flags=action_flags)
    output = output.iloc[final_indices].reset_index(drop=True)
    print(f"ID:{ID} 数据已生成，峰值：{max(cp_values)},稳态谷浓度{min(cp_values[-100:])},保留点数：{len(final_indices)}")
    padded_df = pd.merge(dose_rows[["ID","dose_time", "dose","duration"]], output[["ID","time"]], left_on=["ID","dose_time"], right_on=["ID","time"], how="right")
    return padded_df[["ID","time", "dose","duration"]]

def get_Cp(id_df, time_col="TIME"):
    id_df = id_df.copy()
    Cp_rows = id_df[id_df["MDV"] == 0].copy()
    if not Cp_rows.empty:
        Cp_rows["time"] = Cp_rows[time_col]
        Cp_rows["Cp"] = Cp_rows["DV"]
    return Cp_rows[["ID", "time", "Cp"]]


def ts_pipeline_by_id(id_df):
    dose_row = get_dose(id_df)
    Cp_row = get_Cp(id_df)
    out = pd.merge(Cp_row, dose_row, on=["ID","time"],how="outer")
    out[["dose","duration"]] = out[["dose","duration"]].fillna(0)
    return out

# =========================
# 3) 合并 + 受试者划分 + 缺失插补（fit on train → transform both）
# =========================
def merge_population_to_series(conc_df, pop_df, id_col_ts="ID", id_col_pop="ID"):
    # 避免列冲突（除了 ID）
    dup_cols = set(pop_df.columns) & set(conc_df.columns) - {id_col_ts, id_col_pop}
    if dup_cols:
        pop_df = pop_df.rename(columns={c: f"pop__{c}" for c in dup_cols})

    merged = conc_df.merge(pop_df, left_on=id_col_ts, right_on=id_col_pop, how="left")
    if id_col_pop != id_col_ts and id_col_pop in merged.columns:
        merged = merged.drop(columns=[id_col_pop])
    return merged

def split_by_subject(df, subj_col="USUBJID", test_size=0.2, random_state=2025):
    subjects = df[subj_col].dropna().unique()
    tr_subj, te_subj = train_test_split(subjects, test_size=test_size, random_state=random_state)
    train_df = df[df[subj_col].isin(tr_subj)].reset_index(drop=True)
    test_df  = df[df[subj_col].isin(te_subj)].reset_index(drop=True)
    return train_df, test_df

class TrainMedianImputer:
    """
    用训练集的中位数对数值列插补（避免信息泄漏）。
    二元列与已在读取阶段处理的列不动。
    """
    def __init__(self, numeric_cols):
        self.numeric_cols = numeric_cols
        self.medians_ = None

    def fit(self, df):
        self.medians_ = df[self.numeric_cols].median(numeric_only=True)
        return self

    def transform(self, df):
        out = df.copy()
        out[self.numeric_cols] = out[self.numeric_cols].fillna(self.medians_)
        return out

    def fit_transform(self, df):
        return self.fit(df).transform(df)

if __name__ == "__main__":
    os.makedirs(PATH_CONFIG["finetune_dir"],exist_ok=True)
    cov_lst = list(COVARIATE_CONFIG.keys())
    pc_data = pd.read_csv("data/dara/poppk_data/pop_data_KD_allfeature.csv")[['ID','TIME','AMT','MDV','CMT','DV','RATE']+cov_lst]
    feature_data = pd.read_csv("data/dara/poppk_data/pop_data_KD_allfeaturefeature_data.csv")
    '''transfer to virtualbody finetune data'''
    conc_series_data_path = PATH_CONFIG["output_files"]["test_data"].replace("test","conc_series")
    if os.path.exists(conc_series_data_path):
        conc_series = pd.read_csv(conc_series_data_path)
    else:
        conc_series = (pc_data.groupby("ID", group_keys=False)
                                            .apply(ts_pipeline_by_id)
                                            .reset_index(drop=True))
        conc_series.to_csv(conc_series_data_path, index=False)
    # 若 conc_series 中只有数值 ID 而 population 用的是 USUBJID，请先准备 ID→USUBJID 的映射表：
    # id_map: DataFrame[['ID','USUBJID']]
    # conc_series_processed = conc_series_processed.merge(id_map, on='ID', how='left')
    result = []
    for id in conc_series["ID"].unique():
        pk_cov_data_id = conc_series[conc_series['ID'] == id].reset_index(drop=True)
        # 检查相邻 time 之间距离，如果 <0.05 且 Cp==0 的点则去掉
        if len(pk_cov_data_id) > 2:
            # 计算与上一点和下一点的时间间隔
            time_arr = pk_cov_data_id["time"].values
            cp_arr = pk_cov_data_id["Cp"].values
            prev_dt = np.diff(time_arr, prepend=time_arr[0])
            next_dt = np.diff(time_arr, append=time_arr[-1])
            to_drop = []
            for i in range(1, len(pk_cov_data_id)-1):
                if next_dt[i-1] < 0.05 and np.isnan(cp_arr[i]):
                    to_drop.append(i)
                elif prev_dt[i] < 0.05 and np.isnan(cp_arr[i]):
                    to_drop.append(i)
            if to_drop:
                pk_cov_data_id = pk_cov_data_id.drop(to_drop).reset_index(drop=True)
        dose = pk_cov_data_id['dose'].values
        dose_time_pos = np.where(pk_cov_data_id['dose']!=0)[0]
        dose_cumu = np.zeros(len(pk_cov_data_id))
        for i in range(0, len(pk_cov_data_id)):
            dose_cumu[i] = dose_cumu[i-1] + dose[i]
        pk_cov_data_id.loc[:, "dose_cumu"] = dose_cumu
        dose_time = np.zeros_like(pk_cov_data_id['time'].values, dtype=float)
        time_array = pk_cov_data_id['time'].values
        if len(dose_time_pos) > 0:
            for i in range(len(dose_time_pos)):
                if i == len(dose_time_pos) - 1:
                    dose_begin_pos, dose_end_pos = dose_time_pos[i], len(time_array)
                else:
                    dose_begin_pos, dose_end_pos = dose_time_pos[i], dose_time_pos[i + 1]
                start_time = time_array[dose_begin_pos]
                dose_time[dose_begin_pos:dose_end_pos] = time_array[dose_begin_pos:dose_end_pos] - start_time
        # 对第一个窗口之前补充一个dose_time中的最大值，甚至再用最大值乘以1.5，以表示在这之前药物已经完全清除
        dose_time[0] = 100
        pk_cov_data_id.loc[:, 'dose_time'] = dose_time
        result.append(pk_cov_data_id)
    results = pd.concat(result, ignore_index=True)
    merged_df = pd.merge(results, feature_data, on="ID", how='left')     
    # 最终可选：只保留模型需要的列（population + action + obs）：
    action_columns = ["dose_time", "dose", "dose_cumu","duration"]
    observation_columns = ["Cp"]
    keep_cols = ["ID","time"] + population_columns + action_columns + observation_columns
    merged_df = merged_df[[c for c in keep_cols if c in merged_df.columns]].copy()
    # merged_df["Cp"] = merged_df["Cp"].apply(lambda x: np.log(x + 1) if x > 0 else x + 1)
    merged_df.to_csv(PATH_CONFIG["output_files"]["test_data"].replace("test","all"), index=False)

    # 受试者划分（防泄漏）
    train_df, test_df = split_by_subject(merged_df, subj_col="ID", test_size=0.2, random_state=2025)

    imputer = TrainMedianImputer(numeric_cols=[c for c in numeric_lab_cols if c in train_df.columns])
    train_df = imputer.fit_transform(train_df)
    test_df  = imputer.transform(test_df)

    # train_df["Cp"] = train_df.apply(lambda x: x["Cp"] - 1 if x["time"] == 0 else x["Cp"], axis=1)
    # test_df["Cp"] = test_df.apply(lambda x: x["Cp"] - 1 if x["time"] == 0 else x["Cp"], axis=1)
    # merged_df["Cp"] = merged_df.apply(lambda x: x["Cp"] - 1 if x["time"] == 0 else x["Cp"], axis=1)


    # 保存结果
    train_df.to_csv(PATH_CONFIG["output_files"]["train_data"], index=False)
    test_df.to_csv(PATH_CONFIG["output_files"]["test_data"], index=False)
    finetune_dir = PATH_CONFIG["finetune_dir"]
    '''对merge_df中每个ID的time和Cp画曲线图'''
    os.makedirs(f"{finetune_dir}/figures",exist_ok=True)
    for id in merged_df["ID"].unique():
        fig = plt.figure(figsize=(10, 6))
        id_df = merged_df[merged_df["ID"] == id].dropna(subset=["time", "Cp"])
        plt.scatter(id_df["time"], id_df["Cp"], label=f"ID: {id}")
        plt.legend()
        plt.savefig(f"{finetune_dir}/figures/id_{id}.png")
        plt.close()


    # 五折交叉验证（基于 POPPK crossval ID 列表）
    crossval_dir = Path(PATH_CONFIG["poppk_data_dir"]) / "crossval"
    fivefold_dir = Path(PATH_CONFIG["finetune_dir"]) / "fivefold_cv"
    fivefold_dir.mkdir(parents=True, exist_ok=True)

    if not crossval_dir.exists():
        raise FileNotFoundError(f"Cross-validation directory not found: {crossval_dir}")

    def _load_unique_ids(file_path: Path) -> np.ndarray:
        df_ids = pd.read_csv(file_path)
        if "ID" not in df_ids.columns:
            raise KeyError(f"'ID' column not found in {file_path}")
        id_series = pd.to_numeric(df_ids["ID"], errors="coerce").dropna()
        return id_series.astype(int).unique()

    pred_files = sorted(crossval_dir.glob("pred_data*.dta"))
    fold_indices = sorted(
        {int(p.stem.replace("pred_data", "")) for p in pred_files if p.stem.replace("pred_data", "").isdigit()}
    )

    if not fold_indices:
        raise ValueError(f"No validation folds detected in {crossval_dir}")

    for fold_idx in fold_indices:
        est_path = crossval_dir / f"est_data{fold_idx}.dta"
        pred_path = crossval_dir / f"pred_data{fold_idx}.dta"
        if not est_path.exists() or not pred_path.exists():
            raise FileNotFoundError(f"Missing est/pred files for fold {fold_idx} in {crossval_dir}")

        train_ids = _load_unique_ids(est_path)
        valid_ids = _load_unique_ids(pred_path)

        train_df_i = merged_df[merged_df["ID"].isin(train_ids)].reset_index(drop=True)
        valid_df_i = merged_df[merged_df["ID"].isin(valid_ids)].reset_index(drop=True)

        if train_df_i.empty or valid_df_i.empty:
            raise ValueError(f"Fold {fold_idx} produced empty train/valid split. Check ID coverage.")

        imputer = TrainMedianImputer(numeric_cols=[c for c in numeric_lab_cols if c in train_df_i.columns])
        train_df_i = imputer.fit_transform(train_df_i)
        valid_df_i = imputer.transform(valid_df_i)

        train_df_i["fold"] = fold_idx
        valid_df_i["fold"] = fold_idx

        train_df_i.to_csv(fivefold_dir / f"train_fold_{fold_idx}.csv", index=False)
        valid_df_i.to_csv(fivefold_dir / f"valid_fold_{fold_idx}.csv", index=False)