import pandas as pd
import os
import numpy as np
import random
#figure 2B
# data = pd.read_csv("data/dara/simulated_data/generate_ske_valid.csv")
# data = pd.concat([data.iloc[0:20000].reset_index(drop=True), data.iloc[-20000:].reset_index(drop=True)])
# data = data.sort_values(by=["ID", "time"]).reset_index(drop=True)
# data.to_csv("data/dara/simulated_data/generate_ske_valid_10000.csv", index=False)
# #前20000和后20000行
# data = pd.read_csv("data/ibru/simulated_data/generate_ske_valid.csv")
# data = pd.concat([data.iloc[0:20000].reset_index(drop=True), data.iloc[-20000:].reset_index(drop=True)])
# data = data.sort_values(by=["ID", "time"]).reset_index(drop=True)
# data.to_csv("data/ibru/simulated_data/generate_ske_valid_10000.csv", index=False)


def complete_time_grid(id_df):
    tmin = id_df["time"].min()
    tmax = id_df["time"].max() + (id_df["time"].max()-id_df["time"].iloc[-1])
    grid = np.round(np.arange(tmin, tmax, 1), 3)
    if "duration" in id_df.columns:
        grid = np.concatenate([grid, np.round(id_df["time"].values + id_df["duration"].unique()[0], 3)])
    id_df["time"]=id_df["time"].astype("float")
    out = pd.DataFrame({"time": grid}).merge(id_df, on="time", how="left", sort=True)
    out["ID"] = id_df["ID"].iloc[0]  # 保留 ID 列
    out.reset_index(drop=True, inplace=True)
    return out
def generate_dose_time(cov_dose_data):
    result = []
    for id in cov_dose_data["ID"].unique():
        #先做时间格的补全，保证时间格的连续性，可以用于rollout
        pk_cov_data_id = cov_dose_data[cov_dose_data['ID'] == id].reset_index(drop=True)
        pk_cov_data_id = complete_time_grid(pk_cov_data_id).reset_index(drop=True)
        cov_col = [col for col in pk_cov_data_id.columns if col not in ["ID", "time", "dose", "dose_time", "dose_cumu", "duration"]]
        pk_cov_data_id.loc[:, cov_col] = pk_cov_data_id.loc[:, cov_col].ffill()
        if "duration" in pk_cov_data_id.columns:
            pk_cov_data_id.loc[:, ['dose','duration']] = pk_cov_data_id[['dose','duration']].fillna(0)
        else:
            pk_cov_data_id.loc[:, 'dose'] = pk_cov_data_id['dose'].fillna(0)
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
        fill_value = 100
        dose_time[0] = fill_value
        pk_cov_data_id.loc[:, 'dose_time'] = dose_time
        pk_cov_data_id.loc[:, 'Cp'] = 0
        result.append(pk_cov_data_id)
    return pd.concat(result)

# #figure 2C
# # 内容：验证模型是否区分开了小分子（线性）和大分子（非线性TMDD）, 参考data/dara/generate_dose_cov.py和data/dara/generate_ske_data.py生成这两个药物单次给药不同剂量的数据集。
# # ========== 生成Dara（大分子，非线性TMDD）单次给药数据集 ==========
# print("=" * 60)
# print("生成Dara（大分子，非线性TMDD）单次给药数据集")
# print("=" * 60)

# # 选择一个典型人的协变量（固定值）
# WEIGHT = 70  # kg
# ALB = 40.0   # g/L
# TPMM = 0
# SEX = 0

# # 不同剂量水平（mg/kg）
# dose_per_kg_options = [4, 6, 8, 10, 12, 14, 16, 18, 20]

# # 生成dose_cov数据
# rows = []
# for id_counter, dose_per_kg in enumerate(dose_per_kg_options, start=1):
#     dose = round(WEIGHT * dose_per_kg)
#     duration = 7 / 24  # 7小时，固定值
#     #给药7次，间隔7天
#     for i in range(2):
#         row_data = {
#             "ID": id_counter,
#             "time": 0+i*100,
#             "dose": dose,
#             "duration": round(duration, 3),
#             "WEIGHT": WEIGHT,
#             "ALB": ALB,
#             "TPMM": TPMM,
#             "SEX": SEX
#         }
#         rows.append(row_data)
#     id_counter += 1

# dara_dose_cov_df = pd.DataFrame(rows)
# dara_dose_cov_df = generate_dose_time(dara_dose_cov_df)
# dara_dose_cov_path = "plot/figure2/C/dara_dose_escalate.csv"
# dara_dose_cov_df.to_csv(dara_dose_cov_path, index=False)
# print(f"Dara dose_cov数据已生成：{dara_dose_cov_path}，共{len(dara_dose_cov_df)}行")


# ========== 生成Ibru（小分子，线性）单次给药数据集 ==========
# print("\n" + "=" * 60)
# print("生成Ibru（小分子，线性）单次给药数据集")
# print("=" * 60)

# # 选择一个典型人的协变量（固定值）
# meal = 0
# CYP3Ai = 0

# # 不同剂量水平（mg）
# dose_values = [140, 175, 210, 245, 280, 315, 350, 385, 420]

# # 生成dose_cov数据
# rows = []
# for id_counter, dose_value in enumerate(dose_values, start=1):
#     #给药7次，间隔24h
#     for i in range(2):
#         row_data = {
#             "ID": id_counter,
#             "time": 0+i*50,
#             "dose": dose_value,
#             "meal": meal,
#             "CYP3Ai": CYP3Ai
#         }
#         rows.append(row_data)
#     id_counter += 1
# ibru_dose_cov_df = pd.DataFrame(rows)
# ibru_dose_cov_df = generate_dose_time(ibru_dose_cov_df)
# ibru_dose_cov_path = "plot/figure2/C/ibru_dose_escalate.csv"
# ibru_dose_cov_df.to_csv(ibru_dose_cov_path, index=False)
# print(f"Ibru dose_cov数据已生成：{ibru_dose_cov_path}，共{len(ibru_dose_cov_df)}行")


# figure 2D 与figure2C的逻辑差不多，但是需要固定剂量为中间值，然后改变协变量，对于分类型的尽可能取到每一种不同的组合，对于连续型的可以固定分类型变量，从最小值到最大值多取一些数值，因为我想画连续变幻的曲线

# # ========== 生成Dara（大分子，非线性TMDD）固定剂量、改变协变量数据集 ==========
# print("=" * 60)
# print("生成Dara（大分子，非线性TMDD）固定剂量、改变协变量数据集")
# print("=" * 60)

# # 固定剂量为中间值
# FIXED_DOSE_PER_KG = 12  # mg/kg
# FIXED_WEIGHT = 70  # kg，用于计算固定剂量
# FIXED_DOSE = round(FIXED_WEIGHT * FIXED_DOSE_PER_KG)
# duration = 7 / 24  # 7小时，固定值


# weight_min, weight_max = 35, 150
# alb_min, alb_max = 15.0, 55.0

# # 分类型变量：生成所有组合
# categorical_combinations = [
#     {"TPMM": 0, "SEX": 0},
#     {"TPMM": 0, "SEX": 1},
#     {"TPMM": 1, "SEX": 0},
#     {"TPMM": 1, "SEX": 1}
# ]

# # 连续型变量：固定分类型变量，从最小值到最大值取多个值
# # 对于WEIGHT：取20个值
# weight_values = np.linspace(weight_min, weight_max, 20).round(1)
# # 对于ALB：取20个值
# alb_values = np.linspace(alb_min, alb_max, 20).round(1)

# rows = []
# id_counter = 1

# # 1. 分类型变量的所有组合（固定连续型变量为中间值）
# weight_mid = (weight_min + weight_max) / 2
# alb_mid = (alb_min + alb_max) / 2
# for cat_combo in categorical_combinations:
#     for i in range(2):
#         row_data = {
#             "ID": id_counter,
#             "time": 0+i*100,
#             "dose": round(weight_mid * FIXED_DOSE_PER_KG),  # 使用中间体重计算剂量
#             "duration": round(duration, 3),
#             "WEIGHT": round(weight_mid, 1),
#             "ALB": round(alb_mid, 1),
#             "TPMM": cat_combo["TPMM"],
#             "SEX": cat_combo["SEX"],
#             "flag": "cat"  # 分类型变量变化
#         }
#         rows.append(row_data)
#     id_counter += 1

# # 2. 连续型变量WEIGHT的变化（固定其他变量）
# fixed_tpmm = 0
# fixed_sex = 0
# fixed_alb = alb_mid
# for weight in weight_values:
#     for i in range(2):
#         row_data = {
#             "ID": id_counter,
#             "time": 0+i*100,
#             "dose": round(weight * FIXED_DOSE_PER_KG),  # 根据体重计算剂量
#             "duration": round(duration, 3),
#             "WEIGHT": round(weight, 1),
#             "ALB": round(fixed_alb, 1),
#             "TPMM": fixed_tpmm,
#             "SEX": fixed_sex,
#             "flag": "WEIGHT"  # WEIGHT连续型变量变化
#         }
#         rows.append(row_data)   
#     id_counter += 1

# # 3. 连续型变量ALB的变化（固定其他变量）
# fixed_weight = weight_mid
# for alb in alb_values:
#     for i in range(2):
#         row_data = {
#             "ID": id_counter,
#             "time": 0+i*100,
#             "dose": round(fixed_weight * FIXED_DOSE_PER_KG),  # 使用固定体重计算剂量
#             "duration": round(duration, 3),
#             "WEIGHT": round(fixed_weight, 1),
#             "ALB": round(alb, 1),
#             "TPMM": fixed_tpmm,
#             "SEX": fixed_sex,
#             "flag": "ALB"  # ALB连续型变量变化
#         }
#         rows.append(row_data)
#     id_counter += 1

# dara_dose_cov_df = pd.DataFrame(rows)
# dara_dose_cov_df = generate_dose_time(dara_dose_cov_df)
# dara_dose_cov_path = "plot/figure2/D/dara_covariate_vary.csv"
# os.makedirs(os.path.dirname(dara_dose_cov_path), exist_ok=True)
# dara_dose_cov_df.to_csv(dara_dose_cov_path, index=False)
# print(f"Dara dose_cov数据已生成：{dara_dose_cov_path}，共{len(dara_dose_cov_df)}行")
# print(f"  - 分类型变量组合: {len(categorical_combinations)}个")
# print(f"  - WEIGHT变化: {len(weight_values)}个值")
# print(f"  - ALB变化: {len(alb_values)}个值")

# # ========== 生成Ibru（小分子，线性）固定剂量、改变协变量数据集 ==========
# print("\n" + "=" * 60)
# print("生成Ibru（小分子，线性）固定剂量、改变协变量数据集")
# print("=" * 60)

# # 固定剂量为中间值
# FIXED_DOSE_IBRU = 280  # mg

# # 分类型变量：生成所有组合
# categorical_combinations_ibru = [
#     {"meal": 0, "CYP3Ai": 0},
#     {"meal": 0, "CYP3Ai": 1},
#     {"meal": 0, "CYP3Ai": 2},
#     {"meal": 1, "CYP3Ai": 0},
#     {"meal": 1, "CYP3Ai": 1},
#     {"meal": 1, "CYP3Ai": 2}
# ]

# rows = []
# id_counter = 1

# # Ibru只有分类型变量，生成所有组合
# for cat_combo in categorical_combinations_ibru:
#     for i in range(2):
#         row_data = {
#             "ID": id_counter,
#             "time": 0+i*100,
#             "dose": FIXED_DOSE_IBRU,
#             "meal": cat_combo["meal"],
#             "CYP3Ai": cat_combo["CYP3Ai"],
#             "flag": "cat"  # 分类型变量变化
#         }
#         rows.append(row_data)
#     id_counter += 1

# ibru_dose_cov_df = pd.DataFrame(rows)
# ibru_dose_cov_df = generate_dose_time(ibru_dose_cov_df)
# ibru_dose_cov_path = "plot/figure2/D/ibru_covariate_vary.csv"
# os.makedirs(os.path.dirname(ibru_dose_cov_path), exist_ok=True)
# ibru_dose_cov_df.to_csv(ibru_dose_cov_path, index=False)
# print(f"Ibru dose_cov数据已生成：{ibru_dose_cov_path}，共{len(ibru_dose_cov_df)}行")
# print(f"  - 分类型变量组合: {len(categorical_combinations_ibru)}个")

# print("\n" + "=" * 60)
# print("所有固定剂量、改变协变量数据集生成完成！")
# print("=" * 60)
# print(f"Dara数据集: {dara_dose_cov_path}")
# print(f"Ibru数据集: {ibru_dose_cov_path}")

#Figure4B 读取dara交叉验证中第三折的数据，分别随机按照ID抽取训练数据中的60%和80%作为训练数据
# random.seed(42)
# dara_train_data = pd.read_csv("data/dara/finetune_data/fivefold_cv/train_fold_3.csv")
# dara_train_data = dara_train_data.sort_values(by="ID")
# id_list = dara_train_data["ID"].unique().tolist()
# train_ids_60 = random.sample(id_list, int(len(id_list) * 0.6))
# train_ids_80 = random.sample(id_list, int(len(id_list) * 0.8))
# dara_train_data_60 = dara_train_data[dara_train_data["ID"].isin(train_ids_60)]
# dara_train_data_80 = dara_train_data[dara_train_data["ID"].isin(train_ids_80)]
# dara_train_data_60.to_csv("data/dara/finetune_data/fivefold_cv/train_fold_3_60.csv", index=False)
# dara_train_data_80.to_csv("data/dara/finetune_data/fivefold_cv/train_fold_3_80.csv", index=False)
# print(f"Dara train data 60%: {dara_train_data_60.shape}")
# print(f"Dara train data 80%: {dara_train_data_80.shape}")
# print(f"Dara train data 100%: {dara_train_data.shape}")

#Figure4D
# 模拟：随机抽取一个给药策略，与所有ID的人群特征进行cross join
# def generate_simulation_data_for_figure4d():
#     """
#     为了获取更规律的人群特征与AUC之间的关系，进行模拟：
#     1. 从 generate_ske_train.csv 随机抽取一个ID的给药策略
#     2. 从 all_data.csv 获取每个ID的人群特征
#     3. 使用cross join合并
#     """
#     import sys
#     sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#     from data.dara.data_utils import population_columns
    
#     # 文件路径
#     dose_strategy_path = "data/dara/simulated_data/generate_ske_train.csv"
#     train_data_path = "data/dara/finetune_data/train_data.csv"
#     test_data_path = "data/dara/finetune_data/test_data.csv"
#     output_path = "data/dara/simulated_data/figure4d_simulation_data.csv"
    
#     print("="*60)
#     print("Generating simulation data for Figure4D")
#     print("="*60)
    
#     # 1. 读取给药策略数据
#     print("\n1. Loading dose strategy data...")
#     dose_strategy_df = pd.read_csv(dose_strategy_path)[0:10000]
#     print(f"   Dose strategy data shape: {dose_strategy_df.shape}")
#     print(f"   Available IDs: {dose_strategy_df['ID'].nunique()}")
    
#     # 随机抽取一个ID
#     available_ids = dose_strategy_df['ID'].unique()
#     selected_id = np.random.choice(available_ids)
#     print(f"   Selected ID: {selected_id}")
    
#     # 提取该ID的给药策略（只保留给药相关列）
#     dose_strategy_cols = ["time", "dose_time", "dose", "dose_cumu", "duration"]
#     selected_dose_strategy = dose_strategy_df[
#         dose_strategy_df['ID'] == selected_id
#     ][dose_strategy_cols].copy()
    
#     print(f"   Selected dose strategy shape: {selected_dose_strategy.shape}")
#     print(f"   Dose strategy time range: [{selected_dose_strategy['time'].min():.2f}, {selected_dose_strategy['time'].max():.2f}]")
    
#     # 2. 读取人群特征数据
#     print("\n2. Loading population data...")
#     population_df = pd.concat([pd.read_csv(train_data_path),pd.read_csv(test_data_path)])
#     print(f"   Population data shape: {population_df.shape}")
#     print(f"   Available IDs: {population_df['ID'].nunique()}")
    
#     # 获取每个ID在time=0时的人群特征（人群特征在time=0时应该是一致的）
#     population_at_time0 = population_df[population_df['time'] == 0.0].copy()
#     print(f"   Population at time=0 shape: {population_at_time0.shape}")
    
#     # 检查所需的人群特征列是否存在
#     missing_cols = [col for col in population_columns if col not in population_at_time0.columns]
#     if missing_cols:
#         print(f"   Warning: Missing columns in population data: {missing_cols}")
#         # 只使用存在的列
#         available_pop_cols = [col for col in population_columns if col in population_at_time0.columns]
#     else:
#         available_pop_cols = population_columns
    
#     # 提取ID和人群特征
#     pop_features = population_at_time0[['ID'] + available_pop_cols].copy()
#     print(f"   Population features shape: {pop_features.shape}")
#     print(f"   Population feature columns: {len(available_pop_cols)}")
    
#     # 3. Cross join: 将给药策略与每个ID的人群特征合并
#     print("\n3. Performing cross join...")
    
#     # 为给药策略添加一个虚拟key用于cross join
#     selected_dose_strategy['_key'] = 1
#     pop_features['_key'] = 1
    
#     # 执行cross join
#     simulation_data = selected_dose_strategy.merge(
#         pop_features,
#         on='_key',
#         how='outer'
#     )
    
#     # 删除虚拟key
#     simulation_data = simulation_data.drop(columns=['_key'])
#     simulation_data["Cp"] = 0
#     # 按ID和time排序
#     simulation_data = simulation_data.sort_values(['ID', 'time']).reset_index(drop=True)
    
#     print(f"   Simulation data shape: {simulation_data.shape}")
#     print(f"   Unique IDs in simulation data: {simulation_data['ID'].nunique()}")
#     print(f"   Time points per ID: {len(selected_dose_strategy)}")
    
#     # 4. 保存结果
#     print("\n4. Saving simulation data...")
#     os.makedirs(os.path.dirname(output_path), exist_ok=True)
#     simulation_data.to_csv(output_path, index=False)
#     print(f"   Saved to: {output_path}")
    
#     # 5. 显示统计信息
#     print("\n5. Summary:")
#     print(f"   Total rows: {len(simulation_data)}")
#     print(f"   Total IDs: {simulation_data['ID'].nunique()}")
#     print(f"   Time points: {len(selected_dose_strategy)}")
#     print(f"   Columns: {list(simulation_data.columns)}")
    
#     print("\n" + "="*60)
#     print("Simulation data generation complete!")
#     print("="*60)
    
#     return simulation_data

# # 运行模拟
# if __name__ == "__main__":
#     # 如果需要运行这个函数，取消下面的注释
#     simulation_data = generate_simulation_data_for_figure4d()
#     pass

#Figure5A
# #这里我想做一个和4d恰好相反的模拟，固定一个人的特征不动，依次尝试不同的给药策略
# #知道能寻找到最大谷浓度超过140，但是最大峰浓度不超过400的给药策略
# #可以给定一个初始的给药策略，然后在这个基础上优化
# #临床上常用的给药策略是16mg/kg, 间隔从7天逐步转向14天、21天，但是具体在给药多少次以后转没有定论
# #这就是需要搜索的部分
# #我建议这个代码从all_data.csv中随机抽取一个ID，每次赋予这个ID一个策略，生成一个用于rollout的csv
# #然后运行finetune代码的rollout过程
# #紧接着就计算输出结果中log/log_id/result/mode=valid_epoch=0.csv中的AUC0-inf和稳态谷浓度
# #然后就可以根据这个稳态谷浓度来优化给药策略
# import pandas as pd
# import numpy as np
# import os

# def generate_rollout_simulation_data_for_figure5a(
#     all_data_path: str = "data/dara/finetune_data/all_data.csv",
#     output_path: str = "data/dara/simulated_data/rollout_simulation_data.csv",
#     patient_id: float = None,
#     dose_events=None,
# ):
#     """
#     生成 Figure5A 的 roll-out 数据：
#     - 固定一个病人的人群特征（来自 all_data.csv）
#     - 根据传入的给药事件列表构造 dose_cov，再通过 generate_dose_time 补时间格

#     参数
#     ----
#     all_data_path : str
#         all_data.csv 路径。
#     output_path : str
#         roll-out CSV 输出路径，用作 finetune_linear.py 的 --valid-path。
#     patient_id : float, optional
#         固定的病人 ID。如果为 None，则随机抽取一个 ID。
#     dose_events : list[dict], optional
#         给药事件列表，每个元素形如：
#         {
#             "time": float,              # 给药开始时间（天）
#             "dose_mg_per_kg": float,    # mg/kg 剂量，例如 16
#             "duration_days": float      # 输注时长（天），例如 7/24
#         }
#         如果为 None，则默认：16 mg/kg，每 7 天给药 8 次。
#     """
#     # 读取全量数据
#     base_df = pd.read_csv(all_data_path)

#     # 只保留 time = 0 的人群特征
#     base_at_time0 = base_df[base_df["time"] == 0.0].copy()

#     # 选病人 ID
#     if patient_id is None:
#         available_ids = base_at_time0["ID"].unique()
#         patient_id = np.random.choice(available_ids)

#     base_row = base_at_time0[base_at_time0["ID"] == patient_id].iloc[0]

#     # 协变量列 = 除去给药相关列
#     exclude_cols = ["ID", "time", "dose", "dose_time", "dose_cumu", "duration", "Cp"]
#     cov_cols = [c for c in base_df.columns if c not in exclude_cols]

#     # 默认方案：16 mg/kg Q7W * 8 次
#     if dose_events is None:
#         weight = float(base_row["WEIGHT"])
#         dose_mg_per_kg = 16.0
#         duration_days = 7.0 / 24.0
#         dose_events = [
#             {
#                 "time": i * 7.0,
#                 "dose_mg_per_kg": dose_mg_per_kg,
#                 "duration_days": duration_days,
#             }
#             for i in range(8)
#         ]

#     # 构造 dose_cov（单个病人）
#     rows = []
#     weight = float(base_row["WEIGHT"])
#     for ev in dose_events:
#         dose_mg = round(weight * float(ev["dose_mg_per_kg"]))
#         row = {
#             "ID": patient_id,
#             "time": float(ev["time"]),
#             "dose": dose_mg,
#             "duration": round(float(ev["duration_days"]), 3),
#         }
#         for c in cov_cols:
#             row[c] = base_row[c]
#         rows.append(row)

#     dose_cov_df = pd.DataFrame(rows)

#     # 用你前面写好的 generate_dose_time 补时间格 / 计算 dose_time, dose_cumu, Cp=0
#     rollout_df = generate_dose_time(dose_cov_df)

#     os.makedirs(os.path.dirname(output_path), exist_ok=True)
#     rollout_df.to_csv(output_path, index=False)

#     print("=" * 60)
#     print("Generated roll-out simulation data for Figure5A")
#     print(f"  all_data_path : {all_data_path}")
#     print(f"  output_path   : {output_path}")
#     print(f"  patient_id    : {patient_id}")
#     print(f"  num_time_pts  : {len(rollout_df)}")
#     print(f"  dose_events   : {len(dose_events)}")
#     print("=" * 60)

#     return rollout_df


#Figure5B 在daratumumab这个例子里，已知的协变量有四个，分别是体重、白蛋白、性别和疾病类型，
# 针对疾病类型这个变量，过往的研究人员强硬地将其分为IgG类和非IgG类，但是这也导致模型失去了一些信息量，
# 我想通过对已知人群的特征进行重采样或根据相关变量/非相关变量的随机组合，去找到非IgG类的不同患者之间的差别，
# 比如IgA和IgD、轻链型，本质上在PK表现中应该是有区别的
#因此我构造了一个根据相关性对协变量进行采样的代码
import pandas as pd
import numpy as np
import pickle
import os
import sys
from scipy.stats import norm

# 保证可从项目根目录导入 data
_plot_dir = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_plot_dir)
if _root not in sys.path:
    sys.path.insert(0, _root)
from data.data_utils import population_columns

# 分类型变量：采样时仍用连续潜变量（多元正态），输出时按潜变量阈值归为 0/1
CATEGORICAL_POP_COLS = ["ASIAN", "BLACK", "WHITE", "CFZDEX", "KRD", "SEX", "TPMM"]


class VirtualTwinGenerator:
    def __init__(self, corr_csv_path, categorical_cols=None):
        """
        初始化生成器
        :param corr_csv_path: 相关性矩阵 CSV 文件路径
        :param categorical_cols: 分类型变量名列表，输出时从连续潜变量归为 0/1；默认用 CATEGORICAL_POP_COLS
        """
        self.categorical_cols = categorical_cols if categorical_cols is not None else CATEGORICAL_POP_COLS
        # 1. 读取相关性矩阵
        self.corr_df = pd.read_csv(corr_csv_path, index_col=0)
        self.feature_names = self.corr_df.columns.tolist()
        self.cov_matrix = self.corr_df.values
        
        # 确保矩阵是对称的（防止数值误差）
        self.cov_matrix = (self.cov_matrix + self.cov_matrix.T) / 2
        
        # 检查正定性，如果不正定则进行修补 (这是多元高斯采样的前提)
        self._ensure_positive_definite()

    def _ensure_positive_definite(self):
        """如果相关性矩阵不是正定的，添加微小扰动使其正定"""
        min_eig = np.min(np.linalg.eigvals(self.cov_matrix))
        if min_eig < 0:
            print(f"Warning: Matrix is not positive definite (min_eig={min_eig:.1e}). Adding regularization.")
            self.cov_matrix -= 10*min_eig * np.eye(*self.cov_matrix.shape)

    def sample_conditional(self, fixed_conditions=None, n_samples=5000):
        """
        核心功能：固定某些特征，采样其余特征
        :param fixed_conditions: 字典，格式 {'变量名': Z_score_value}
                                例如 {'WEIGHT': 0.5, 'SEX': 1} (0.5 代表比均值高0.5个标准差)
        :param n_samples: 采样数量
        :return: DataFrame, 包含所有特征的虚拟样本
        """
        if fixed_conditions is None:
            # 如果没有固定条件，直接采样所有特征
            virtual_z_scores = np.random.multivariate_normal(
                mean=np.zeros(len(self.feature_names)),
                cov=self.cov_matrix,
                size=n_samples
            )
            result_df = pd.DataFrame(virtual_z_scores, columns=self.feature_names)
            return result_df
        else:
            # 1. 分离已知变量 (Fixed, Set 1) 和 未知变量 (Unknown, Set 2)
            fixed_indices = [self.feature_names.index(name) for name in fixed_conditions.keys()]
            unknown_indices = [i for i in range(len(self.feature_names)) if i not in fixed_indices]
            
            unknown_names = [self.feature_names[i] for i in unknown_indices]
            
            # 2. 提取子矩阵
            # Sigma_11: 已知变量之间的协方差
            S11 = self.cov_matrix[np.ix_(fixed_indices, fixed_indices)]
            # Sigma_12: 已知变量与未知变量的协方差
            S12 = self.cov_matrix[np.ix_(fixed_indices, unknown_indices)]
            # Sigma_21: 未知变量与已知变量的协方差
            S21 = self.cov_matrix[np.ix_(unknown_indices, fixed_indices)]
            # Sigma_22: 未知变量之间的协方差
            S22 = self.cov_matrix[np.ix_(unknown_indices, unknown_indices)]
            
            # 3. 准备输入向量 a (Z-score)
            # 假设原始数据均值均为0（因为我们只用相关性矩阵，操作的是 Z-score）
            a = np.array([fixed_conditions[name] for name in fixed_conditions.keys()])
            
            # 4. 计算条件均值和条件协方差
            # mu_cond = S21 * inv(S11) * a
            # sigma_cond = S22 - S21 * inv(S11) * S12
            try:
                S11_inv = np.linalg.inv(S11)
            except np.linalg.LinAlgError:
                # 如果 S11 不可逆（完全相关），用伪逆
                S11_inv = np.linalg.pinv(S11)
                
            mu_cond = S21 @ S11_inv @ a
            sigma_cond = S22 - S21 @ S11_inv @ S12
            
            # 5. 从条件分布中采样
            # 生成的 samples 形状为 (n_samples, n_unknown)
            virtual_z_scores = np.random.multivariate_normal(mu_cond, sigma_cond, size=n_samples)
            
            # 6. 整理结果
            result_df = pd.DataFrame(virtual_z_scores, columns=unknown_names)
            
            # 把固定的列也加回去，方便后续使用
            for feature, val in fixed_conditions.items():
                result_df[feature] = val
                
            # # 7. 分类型变量：按潜变量（采样得到的连续值）归为 0 或 1（z > 0 → 1，z ≤ 0 → 0（等价于潜变量中位数为 0 时约一半为 1）。）
            # for col in self.categorical_cols:
            #     if col in result_df.columns:
            #         result_df[col] = (result_df[col].values > 0).astype(np.float64)
                
            # 调整列顺序，和原始矩阵一致
            return result_df[self.feature_names]


def denormalize_virtual_cohort(
    virtual_cohort_z,
    normalizer_path,
    result_csv_path=None,
):
    """
    将 Z-score 虚拟队列还原为真实受试者特征（物理量）。
    使用 finetune 的 normalizer 中 population 的 min/max 推导均值与标准差，
    或若提供 result_csv_path 则从该 CSV 的 time==0 行计算 mean/std（与相关性矩阵同源）。

    :param virtual_cohort_z: DataFrame，列为变量名（如 WEIGHT, ALB, IGA），值为 Z-score
    :param normalizer_path: finetune 保存的 normalizer.pkl 路径
    :param result_csv_path: 可选；与 Figure4supp 同源的 result CSV，用于从原始数据算 mean/std
    :return: DataFrame，列为 population_columns（变量名），值为物理量，可直接用于仿真/rollout
    """
    with open(normalizer_path, "rb") as f:
        normalizer = pickle.load(f)
    pop_norm = normalizer.normalizers["population"]
    mins = np.asarray(pop_norm.mins)
    maxs = np.asarray(pop_norm.maxs)

    # 均值与标准差：优先用 result CSV（与相关性矩阵同源），否则用 normalizer 的 min/max 近似
    if result_csv_path and os.path.exists(result_csv_path):
        df_src = pd.read_csv(result_csv_path)
        if "time" in df_src.columns:
            df_src = df_src[df_src["time"] == 0]
        avail = [c for c in population_columns if c in df_src.columns]
        if len(avail) == len(population_columns):
            means = df_src[population_columns].mean(axis=0).values
            stds = df_src[population_columns].std(axis=0).values
            stds = np.where(stds > 1e-8, stds, (maxs - mins) / 4.0 + 1e-8)
        else:
            means = (mins + maxs) / 2.0
            stds = (maxs - mins) / 4.0
    else:
        means = (mins + maxs) / 2.0
        stds = (maxs - mins) / 4.0

    # 虚拟队列列名已为变量名，与 population_columns 一致
    n = len(virtual_cohort_z)
    out = pd.DataFrame(index=virtual_cohort_z.index)
    for i, raw_col in enumerate(population_columns):
        if raw_col in virtual_cohort_z.columns:
            if raw_col in CATEGORICAL_POP_COLS:
                z_vals = (virtual_cohort_z[raw_col].values > 0).astype(np.float64)
                physical = z_vals
            else:
                z_vals = virtual_cohort_z[raw_col].values.astype(np.float64)
                #如果小于0就等于0
                physical = means[i] + z_vals * stds[i]
                physical = np.where(physical < 0, 0, physical)
        else:
            physical = np.zeros(n)
        out[raw_col] = physical
    # 检查分类型变量的互斥性：ASIAN, BLACK, WHITE 加起来必须为1（只能有一个为1，其它为0）
    cat_cols = ["ASIAN", "BLACK", "WHITE"]
    if all(col in out.columns for col in cat_cols):
        cat_df = out[cat_cols].copy()
        # 对每一行，若三者加和不为1，则只保留最大值，其余为0；若全为0则都为0
        sums = cat_df.sum(axis=1)
        # 只针对 sums != 1 的行处理
        for idx, s in enumerate(sums):
            if s != 1:
                vals = cat_df.iloc[idx].values
                # If all are zero, leave as is; if not, set max as 1, rest 0
                if np.any(vals > 0):
                    max_idx = np.argmax(vals)
                    new_vals = np.zeros_like(vals)
                    new_vals[max_idx] = 1.0
                    out.loc[cat_df.index[idx], cat_cols] = new_vals
    
    return out


# ==========================================
# 使用示例：生成 Non-IgG 亚型虚拟队列
# ==========================================

# 1. 初始化生成器
corr_csv = os.path.join(_plot_dir, "figure4", "Figure4supp_correlation_matrix.csv")
generator = VirtualTwinGenerator(corr_csv)

# 2. 定义一个“标准基准病人” (The Reference Patient)
# 假设我们要模拟一个体重正常、白蛋白正常的男性
# 注意：这里输入的是 Z-score (0 表示均值，1 表示标准差+1)
reference_patient = {
    'WEIGHT': 0.0,   # 平均体重
    'ALB': 0.0,      # 平均白蛋白
    'SEX': 1,      # 假设男性在 Z-score 里是正值 (具体视你原始数据编码而定)
    'TPMM':1,      # 假设TPMM为1
    # 我们不固定 IgA/IgD/轻链，让它们自由变化
}

#再生成一组不固定任何特征的受试者
virtual_cohort_z_unfixed = generator.sample_conditional({}, n_samples=5000)

# 3. 生成 2000 个虚拟孪生
virtual_cohort_z = generator.sample_conditional(reference_patient, n_samples=20000)

print("生成虚拟队列形状:", virtual_cohort_z.shape)
print("前5个虚拟病人的 IGA (Z-score):")
print(virtual_cohort_z['IGA'].head())

# 3b. 用 finetune 的 normalizer 把 Z-score 还原为真实受试者特征（物理量）
# 请按实际路径修改 normalizer_path 和 result_csv_path（可选，用于更精确的 mean/std）
normalizer_path = os.path.join(_root, "log/finetune/RNN-residue-model_size=M-log_id=0119_dara_pop_highdim_256_cmax0.1_lr0.0005_3/model/normalizer.pkl")
result_csv_path = os.path.join(_root, "data/dara/finetune_data/all_data.csv")
if os.path.exists(normalizer_path):
    virtual_cohort_physical = denormalize_virtual_cohort(
        virtual_cohort_z,
        normalizer_path=normalizer_path,
        result_csv_path=result_csv_path if os.path.exists(result_csv_path) else None,
    )
    virtual_cohort_unfixed = denormalize_virtual_cohort(
        virtual_cohort_z_unfixed,
        normalizer_path=normalizer_path,
        result_csv_path=result_csv_path if os.path.exists(result_csv_path) else None,
    )
    print("\n还原为物理量后 (前5行 WEIGHT, ALB, IGA):")
    print(virtual_cohort_physical[["WEIGHT", "ALB", "IGA"]].head())
    # 可保存供后续 rollout/仿真使用
    # out_path = os.path.join(_plot_dir, "figure5", "virtual_cohort_physical.csv")
    # os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # virtual_cohort_physical.to_csv(out_path, index=False)
else:
    virtual_cohort_physical = None
    print("\n未找到 normalizer.pkl，跳过 Z-score -> 物理量 还原。请设置 normalizer_path。")

# ==========================================
# 4. 后处理：筛选出特定的亚型用于仿真
# ==========================================

# 场景：我们想找两个极端的亚型组
# Group A: "IgA型" (IGA 特别高，轻链正常)
group_IgA_z = virtual_cohort_z[
    (virtual_cohort_z['IGA'] > 1.7) & (virtual_cohort_z['MPROTS_S'] >1.7)
].head(50) # 取前50个
print(len(group_IgA_z))


# Group B: "轻链型" (Kappa 轻链特别高，IGA 正常)
group_LC_z = virtual_cohort_z[
    (virtual_cohort_z['IGA'] < 0.3) & (virtual_cohort_z['MPROTS_S'] <0.3)
].head(50)
print(len(group_LC_z))
#增加标识符ID


print(f"\n筛选结果: 找到 {len(group_IgA_z)} 个 IgA型患者 和 {len(group_LC_z)} 个 轻链型患者")
print("注意：他们的 WEIGHT 和 ALB 是完全一样的（或极度接近）！")

# 若已还原为物理量，可得到对应物理量亚组（列名为原始名，可直接用于 dose_cov/rollout）
if virtual_cohort_physical is not None:
    group_IgA = virtual_cohort_physical.loc[group_IgA_z.index].copy()
    group_LC = virtual_cohort_physical.loc[group_LC_z.index].copy()
    print("物理量亚组 group_IgA / group_LC 已生成，列名为 population_columns。")

# 分别对这两个组别的关键特征进行描述性统计分析, 包括LDH的分析和两个组别各自的相关性分析矩阵

key_features = ['WEIGHT', 'ALB', 'IGA', 'KLCFR_S', 'LDH']

def descriptive_stats(group, group_name):
    print(f"\n==== {group_name} 组描述性统计（关键特征，前5）：====")
    display_cols = [c for c in key_features if c in group.columns]
    print(group[display_cols].describe().T)
    if 'LDH' in group.columns:
        print(f"\n{group_name}组 LDH 分布：")
        print(group['LDH'].describe())

def correlation_matrix(group, group_name):
    # 针对关键特征的相关性分析
    display_cols = [c for c in group.columns]
    corr = group[display_cols].corr(method="pearson")
    print(f"\n{group_name}组关键特征相关性矩阵:")
    print(corr)

# # 分析 group_IgA
# if virtual_cohort_physical is not None:
#     descriptive_stats(group_IgA, "IgA型")
#     correlation_matrix(group_IgA, "IgA型")
#     descriptive_stats(group_LC, "轻链型")
#     correlation_matrix(group_LC, "轻链型")
# else:
#     print("未能对物理量虚拟亚组进行描述性统计分析：virtual_cohort_physical 不可用。")




#增加标识符ID
group_IgA.reset_index(drop=True, inplace=True)
group_IgA['ID'] = group_IgA.index
group_IgA['group'] = 0
group_LC.reset_index(drop=True, inplace=True)
group_LC['ID'] = group_LC.index+len(group_IgA['ID'].unique())
group_LC['group'] = 1

pop_data = pd.concat([group_IgA, group_LC])
qw = 6
q2w = 12
q3w = 12
overall_dose = qw + q2w +q3w
duration = 7 / 24  # 7小时，固定值
#给药7次，间隔7天
rows = []
for j in range(len(pop_data['ID'].unique())):
    for i in range(overall_dose):
        if i == 0:
            time_start = -7
        else:
            time_start = row_data["time"]
        if i < qw:
            dose_interval = 7
        elif i < qw + q2w:
            dose_interval = 14
        else:
            dose_interval = 21
        row_data = {
            "ID": pop_data['ID'].iloc[j],
            "time": time_start+dose_interval,
            "dose": 16 * pop_data['WEIGHT'].iloc[j],
            "duration": round(duration, 3),
        }
        rows.append(row_data)
dose_df = pd.DataFrame(rows)
cov_dose_df = pd.merge(dose_df, pop_data, on='ID', how='left')
rollout_df = generate_dose_time(cov_dose_df)
rollout_df.to_csv(os.path.join(_root, "data/dara/simulated_data/rollout_simulation_data_nonigg.csv"), index=False)

virtual_cohort_unfixed.reset_index(drop=True, inplace=True)
virtual_cohort_unfixed['ID'] = virtual_cohort_unfixed.index

qw = 6
q2w = 12
q3w = 12
overall_dose = qw + q2w +q3w
duration = 7 / 24  # 7小时，固定值
#给药7次，间隔7天
rows = []
for j in range(len(virtual_cohort_unfixed['ID'].unique())):
    for i in range(overall_dose):
        if i == 0:
            time_start = -7
        else:
            time_start = row_data["time"]
        if i < qw:
            dose_interval = 7
        elif i < qw + q2w:
            dose_interval = 14
        else:
            dose_interval = 21
        row_data = {
            "ID": virtual_cohort_unfixed['ID'].iloc[j],
            "time": time_start+dose_interval,
            "dose": 16 * virtual_cohort_unfixed['WEIGHT'].iloc[j],
            "duration": round(duration, 3),
        }
        rows.append(row_data)
dose_df = pd.DataFrame(rows)
cov_dose_df = pd.merge(dose_df, virtual_cohort_unfixed, on='ID', how='left')
rollout_df = generate_dose_time(cov_dose_df)
rollout_df.to_csv(os.path.join(_root, "data/dara/simulated_data/rollout_simulation_random_sample.csv"), index=False)


