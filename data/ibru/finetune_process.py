import pandas as pd
import numpy  as np
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity

import sys
sys.path.append('.')
import matplotlib.pyplot as plt
from data.ibru.drug_config import *
from data.ibru.generate_PK import *

# =========================
# 1) 时序侧：补全时间 → 生成 dose → 生成 dose_time
# =========================
STEP = TIME_SERIES_CONFIG["step"]
TMAX = TIME_SERIES_CONFIG["time_max"]
PRE_FIRST_START = TIME_SERIES_CONFIG["pre_first_start"]
PRE_FIRST_CAP = TIME_SERIES_CONFIG["pre_first_cap"]
TIME_COL = "TIME"
def complete_time_standard(id_df, step=STEP, time_col=TIME_COL, time_max=TMAX):
    tmin = id_df[time_col].min()
    tmax = time_max
    grid = np.round(np.arange(tmin, tmax + 1e-9, step), 3)
    id_df[time_col]=id_df[time_col].astype("float")
    out = pd.DataFrame({time_col: grid}).merge(id_df, on=time_col, how="left", sort=True)
    out["ID"] = id_df["ID"].iloc[0]  # 保留 ID 列
    out.reset_index(drop=True, inplace=True)
    out.loc[0, ["ibru_conc","meta_conc"]] = 0,0
    return out
def expand_and_mark_dose(id_df, time_col=TIME_COL):
    id_df = id_df.copy()
    if "dose" not in id_df.columns:
        id_df["dose"] = 0.0

    dose_rows = id_df[id_df["MDV"] == 1].copy()
    if not dose_rows.empty:
        dose_times_all, dose_amps_all = [], []
        for _, r in dose_rows.iterrows():
            amt  = r.get("AMT", 0.0)
            addl = r.get("ADDL", 0)
            ii   = r.get("II", None)
            start_t = r.get(time_col, 0.0)

            addl = int(addl) if pd.notna(addl) else 0
            ii   = float(ii) if pd.notna(ii) else None

            if addl <= 0 or not ii:
                dose_times = [float(start_t)]
            else:
                dose_times = [float(start_t) + i * ii for i in range(addl + 1)]

            dose_times_all.extend([round(t, 3) for t in dose_times])
            dose_amps_all.extend([amt] * len(dose_times))

        dose_map = (pd.DataFrame({"_t": dose_times_all, "_a": dose_amps_all})
                      .groupby("_t")["_a"].sum())
        mask = id_df[time_col].isin(dose_map.index)
        id_df.loc[mask, "dose"] = id_df.loc[mask, time_col].map(dose_map)
    
    id_df["dose"] = id_df["dose"].fillna(0.0)  # 你要求：NaN 补 0
    return id_df

def complete_time_grid(id_df):
    id_data = id_df.copy()
    id_data["dose_time"] = id_data["time"]
    dose_rows = id_data[id_data["dose"] != 0].copy()
    dose_time = dose_rows["dose_time"].to_list()
    dose = dose_rows['dose'].tolist()
    # 获取协变量（每个ID的协变量值相同，取第一行即可）
    first_row = id_data.iloc[0]
    # 注意：这里仍然使用meal和CYP3Ai，如果ibru药物需要不同的协变量，需要修改pk_params函数
    # 暂时使用默认值或从数据中读取（如果存在）
    meal = first_row.get('meal', 0)  # 如果不存在meal列，使用默认值0
    CYP3Ai = first_row.get('CYP3Ai', 0)  # 如果不存在CYP3Ai列，使用默认值0
    id_val = first_row.get('ID', 0)

    
    t, Cp, C1, C3= calculate_pk(id_data,dose_time, meal, CYP3Ai, solve_interval=20,t_span_5=48)
    
    output = pd.DataFrame({"ID": id_val, "time": t, "Cp": Cp})
    cp_values = output["Cp"].values
    # 这里切换为：保留最能体现曲线形状的点，尤其是每一段的最高点、最低点、拐点等等
    # 主要方法：1. 保留每个峰值、谷值、拐点；2. 保留头/尾点；3. 依然可选等间隔点
    action_time = dose_rows["dose_time"].values
    #根据action发生的时间点，去输出中找到每个时间点最接近的时间对应的索引
    action_indices = []
    for time in action_time:
        closest_index = np.argmin(np.abs(output["time"] - time))
        action_indices.append(closest_index)
    action_flags = np.zeros(len(output))
    action_flags[action_indices] = 1
    final_indices = extract_key_indices_adaptive(cp_values, action_flags=action_flags)
    output = output.iloc[final_indices].reset_index(drop=True)
    print(f"ID:{id_val} 数据已生成，峰值：{max(cp_values)},稳态谷浓度{min(cp_values[-100:])},保留点数：{len(final_indices)}")
    #从id_df中搜索output中没有的列名
    #先纵向合并output和id_data的["ID","time","Cp"]
    output = pd.concat([output, id_data[["ID","time","Cp"]].loc[id_data["Cp"].notna()]], ignore_index=True)
    missing_cols = list(set(id_data.columns) - set(output.columns) - set(["dose","dose_time"]))
    output = pd.merge(id_data[missing_cols+["ID","time","Cp","dose"]], output[["ID","time"]], on=["ID","time"], how="right")
    output[missing_cols] = output[missing_cols].ffill()
    output["dose"] = output["dose"].fillna(0)
    output.loc[output["time"] == 0, "Cp"] = 0
    output.drop_duplicates(subset=["ID","time","Cp"], inplace=True)
    output.sort_values(by=["ID","time"], inplace=True)
    if len(output[~np.isnan(output["Cp"].values)]) != len(id_data[~np.isnan(id_data["Cp"].values)]):
        raise ValueError(f"ID:{id_val} 数据生成失败，真实浓度未保留")
    return output

def ts_pipeline_by_id(id_df):
    out = complete_time_standard(id_df)
    out = expand_and_mark_dose(out)
    return out



def read_and_prepare_population(
    pop_source,
    id_col_pop="USUBJID",
    ensure_columns=population_columns
):
    pop = pop_source


    # 保证所需列存在（缺的先建列，值为 NaN）
    need_cols = [id_col_pop] + ensure_columns
    for col in ensure_columns:
        if col not in pop.columns:
            pop[col] = np.nan
    pop = pop[need_cols].copy()

    # 二元药物列：缺失→0，非 0 值→1
    for c in med_binary_cols:
        if c in pop.columns:
            pop[c] = pd.to_numeric(pop[c], errors="coerce").fillna(0)
            pop[c] = (pop[c] > 0).astype(int)

    # CYP3Ai：任一并用药命中=1
    for c in CONCOMITANT_MEDICATION:
        if c not in pop.columns:
            pop[c] = 0
        else:
            pop[c] = pd.to_numeric(pop[c], errors="coerce").fillna(0).astype(int)
    pop["CYP3Ai"] = (pop[CONCOMITANT_MEDICATION].sum(axis=1) > 0).astype(int)

    # SEX：若是 M/F 映射为 1/0；缺失→众数
    if "SEX" in pop.columns:
        if pop["SEX"].dtype == object:
            pop["SEX"] = pop["SEX"].astype(str).str.upper().map({"M":1,"F":0})
        pop["SEX"] = pd.to_numeric(pop["SEX"], errors="coerce")
        mode_sex = pop["SEX"].mode().iloc[0] if not pop["SEX"].mode().empty else 0
        pop["SEX"] = pop["SEX"].fillna(mode_sex).astype(int)

    # meal：无/缺失→0
    if "meal" in pop.columns:
        pop["meal"] = pd.to_numeric(pop["meal"], errors="coerce").fillna(0).astype(int)
    else:
        pop["meal"] = 0

    # 数值实验室列：仅类型规范（不在这里做终插补，避免信息泄漏）
    for c in numeric_lab_cols:
        if c in pop.columns:
            pop[c] = pd.to_numeric(pop[c], errors="coerce")
    
    pop["ID"] = pop[id_col_pop].apply(lambda x: int(x.split("-")[3]) if pd.notna(x) else np.nan)
    pop["ID"] = pop["ID"].astype(int)
    return pop


# =========================
# 3) 合并 + 受试者划分 + 缺失插补（fit on train → transform both）
# =========================
def merge_population_to_series(conc_df, pop_df, id_col_ts="USUBJID", id_col_pop="USUBJID"):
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
    pc_data = pd.read_csv(PATH_CONFIG["input_files"]["pc_data"])
    feature_data = pd.read_csv(PATH_CONFIG["input_files"]["feature_data"])
    '''transfer to virtualbody finetune data'''
    conc_series = pc_data.pivot(index=['ID','TIME','AMT','ADDL','II','MDV'], columns='CMT', values='DV').reset_index()
    conc_series.drop(columns=[1.0], inplace=True)
    conc_series.rename(columns={2.0: "ibru_conc", 3.0: "meta_conc"}, inplace=True)
    # 先处理时序
    conc_series_processed = (conc_series.groupby("ID", group_keys=False)
                                        .apply(ts_pipeline_by_id)
                                        .reset_index(drop=True))

    # 若 conc_series 中只有数值 ID 而 population 用的是 USUBJID，请先准备 ID→USUBJID 的映射表：
    # id_map: DataFrame[['ID','USUBJID']]
    # conc_series_processed = conc_series_processed.merge(id_map, on='ID', how='left')

    # 读 population 并清洗（含 CYP3Ai）
    pop_source = feature_data
    pop_df = read_and_prepare_population(pop_source, id_col_pop="USUBJID")
    
    # 合并
    merged_df = merge_population_to_series(conc_series_processed, pop_df, id_col_ts="ID", id_col_pop="ID")
    
    #重命名
    # Excel→模型列名的映射
    rename_map = {
        "ibru_conc": "Cp",
        "TIME": "time",
    }

    # 列名映射
    for src, dst in rename_map.items():
        if src in merged_df.columns and dst not in merged_df.columns:
            merged_df = merged_df.rename(columns={src: dst})
    merged_df = (merged_df.groupby("ID", group_keys=True)
                                    .apply(complete_time_grid)
                                    .reset_index(drop=True))        
    result = []
    for id in merged_df["ID"].unique():
        pk_cov_data_id = merged_df[merged_df['ID'] == id].reset_index(drop=True)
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
    merged_df = results.copy()    
    # 最终可选：只保留模型需要的列（population + action + obs）：
    action_columns = ["dose_time", "dose", "dose_cumu"]
    observation_columns = ["Cp"]
    keep_cols = ["ID","time"] + population_columns + action_columns + observation_columns
    merged_df = merged_df[[c for c in keep_cols if c in merged_df.columns]].copy()

    # merged_df["Cp"] = merged_df["Cp"].apply(lambda x: np.log(x + 1) if x > 0 else x + 1)
    merged_df.to_csv(PATH_CONFIG["output_files"]["test_data"].replace("test","all"), index=False)

    # 受试者划分（防泄漏）
    train_df, test_df = split_by_subject(merged_df, subj_col="ID", test_size=0.2, random_state=2025)

    # 训练集统计量插补（仅对 numeric_lab_cols；药物0/1、SEX、meal、CYP3Ai 已经就位）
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