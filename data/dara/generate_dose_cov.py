import argparse
import pandas as pd
import itertools
import random

random.seed(42)
def generate_dose_cov(output_path: str,
                      feature_area_path: str = "data/dara/poppk_data/feature_area.xlsx",
                      n_variable_dose: int = 800,
                      n_constant_dose: int = 200,
                      dose_per_kg_options=None,
                      total_days: int = 1000,
                      first_dose_split_prob: float = 0.8) -> None:
    """生成给药-协变量组合并写入CSV（适用于Dara药物）。
    
    Dara药物的剂量按体重计算（多梯度剂量选项），协变量包括WEIGHT, ALB, TPMM, SEX。
    给药间隔为7天或8天（随机选择）。
    首次给药如果选择16mg/kg，有一定概率拆分成两天给药（第1天和第2天各8mg/kg）以避免不良反应。

    参数:
        output_path: 输出文件路径
        feature_area_path: feature_area.xlsx文件路径，用于读取WEIGHT和ALB的取值范围
        dose_per_kg_options: 每公斤体重的剂量选项列表，默认[4, 6, 8, 10, 12, 14, 16, 18, 20] mg/kg
        dosing_interval_days: 给药间隔（天），可以是7或8，如果为None则随机选择7或8天
        total_days: 总给药天数
        n_variable_dose: 可变剂量方案数量
        n_constant_dose: 恒定剂量方案数量
        first_dose_split_prob: 首次给药16mg/kg时拆分成两天的概率，默认0.8（80%）
    """
    if dose_per_kg_options is None:
        dose_per_kg_options = [0, 8, 10, 12, 14, 16, 18, 20]  # 多梯度剂量选项，覆盖4-20mg/kg范围
    weighted_dose_values = []
    zero_weight = 1  # 0的出现权重
    nonzero_weight = 5  # 非0剂量的出现权重，可根据需要调整
    for dose in dose_per_kg_options:
        if dose == 0:
            weighted_dose_values.extend([dose] * zero_weight)
        else:
            weighted_dose_values.extend([dose] * nonzero_weight)

    print(f"首次给药16mg/kg拆分概率: {first_dose_split_prob*100}%")
    
    # 从feature_area.xlsx读取WEIGHT和ALB的取值范围
    try:
        feature_df = pd.read_excel(feature_area_path)
        print(f"成功读取feature_area文件: {feature_area_path}")
        
        # 获取WEIGHT和ALB的范围
        weight_row = feature_df[feature_df['Parameter'] == 'WEIGHT']
        alb_row = feature_df[feature_df['Parameter'] == 'ALB']
        
        if weight_row.empty:
            raise ValueError("feature_area.xlsx中未找到WEIGHT参数")
        if alb_row.empty:
            raise ValueError("feature_area.xlsx中未找到ALB参数")
        
        weight_min = weight_row.iloc[0]['min']
        weight_max = weight_row.iloc[0]['max']
        alb_min = alb_row.iloc[0]['min']
        alb_max = alb_row.iloc[0]['max']
        
        print(f"WEIGHT范围: {weight_min} - {weight_max} kg")
        print(f"ALB范围: {alb_min} - {alb_max} g/L")
        
        # 生成WEIGHT和ALB的离散值（使用合理的步长）
        # WEIGHT: 步长1kg
        weight_values = list(range(int(weight_min), int(weight_max) + 1, 1))
        if weight_max not in weight_values:
            weight_values.append(weight_max)
        
        # ALB: 步长0.5 g/L
        alb_values = []
        current = alb_min
        while current <= alb_max:
            alb_values.append(round(current, 1))
            current += 0.5
        if alb_max not in alb_values:
            alb_values.append(alb_max)
        
        print(f"WEIGHT离散值数量: {len(weight_values)}")
        print(f"ALB离散值数量: {len(alb_values)}")
        
    except Exception as e:
        print(f"警告: 无法读取feature_area.xlsx: {e}")
        print("使用默认范围")
        weight_values = list(range(35, 151, 5))  # 35-150kg，步长5
        alb_values = [round(15.0 + i * 2.5, 1) for i in range(int((55.0 - 15.0) / 2.5) + 1)]  # 15-55 g/L，步长2.5
    
    # 协变量配置：WEIGHT, ALB, TPMM, SEX
    covariate_config = {
        "WEIGHT": weight_values,
        "ALB": alb_values,
        "TPMM": [0, 1],
        "SEX": [0, 1]
    }
    
    covariate_names = list(covariate_config.keys())
    covariate_values_list = list(covariate_config.values())
    
    # 生成所有协变量的组合
    cov_combinations = list(itertools.product(*covariate_values_list))
    print(f"协变量组合总数: {len(cov_combinations)}")
    
    rows = []
    id_counter = 1
    
    def generate_dosing_schedule(weight, is_variable=True, chosen_dose_per_kg=None):
        """生成给药方案
        
        参数:
            weight: 体重(kg)
            is_variable: 是否为可变剂量方案
            chosen_dose_per_kg: 恒定剂量方案的剂量水平（mg/kg），如果为None则随机选择
        
        返回:
            (dose_lst, dose_times): 剂量列表和给药时间列表
        """
        dose_lst = []
        dose_times = []
        dosing_interval_days = random.choice([7, 8, 9, 10, 11, 12, 13, 14, 15])
        # 第一次给药
        if is_variable:
            first_dose_per_kg = random.choice(dose_per_kg_options)
        else:
            first_dose_per_kg = chosen_dose_per_kg
        
        # 判断是否拆分第一次给药（仅当选择超过16mg/kg时）
        split_first_dose = (first_dose_per_kg >= 16 and random.random() < first_dose_split_prob)
        
        if split_first_dose:
            # 第一次给药拆分成两天：第0天（第一天）和第1天（第二天）各8mg/kg
            # 这样可以避免不良反应，总剂量仍为16mg/kg
            dose_day1 = round(weight * first_dose_per_kg/2)
            dose_day2 = round(weight * first_dose_per_kg/2)
            dose_lst.extend([dose_day1, dose_day2])
            dose_times.extend([0, 1])  # 第0天和第1天
            # 后续给药从第1天之后开始计算，间隔dosing_interval_days
            next_dose_day = 1 + dosing_interval_days
        else:
            # 正常第一次给药
            first_dose = round(weight * first_dose_per_kg)
            dose_lst.append(first_dose)
            dose_times.append(0)  # 第0天
            next_dose_day = dosing_interval_days
        
        # 后续给药
        while next_dose_day < total_days:
            if next_dose_day < 49:
                dosing_interval_days = random.choice([6, 7, 8, 9])
            elif next_dose_day < 167:
                dosing_interval_days = random.choice([13, 14, 15, 16])
            else:
                dosing_interval_days = random.choice([20, 21, 22, 23, 24])
            if is_variable:
                # 可变剂量：随机选择剂量水平
                dose_per_kg = random.choice(weighted_dose_values)
            else:
                # 恒定剂量：使用相同的剂量水平
                dose_per_kg = chosen_dose_per_kg
            
            actual_dose = round(weight * dose_per_kg)
            dose_lst.append(actual_dose)
            dose_times.append(next_dose_day)
            next_dose_day += dosing_interval_days
        
        return dose_lst, dose_times
    
    # 可变剂量方案
    while id_counter <= n_variable_dose:
        # 随机选择一个协变量组合
        cov_combo = random.choice(cov_combinations)
        weight = cov_combo[0]  # WEIGHT是第一个协变量
        
        dose_lst, dose_times = generate_dosing_schedule(weight, is_variable=True)
        
        # 将每次给药展开为单独的行（长格式）
        for dose_idx, (dose, dose_time) in enumerate(zip(dose_lst, dose_times)):
            # 计算与上次给药的间隔（第一次给药间隔为0或None）
            if dose_idx == 0:
                interval = None  # 第一次给药没有间隔
                # 第一次注射中位时间为7/24h，上下浮动20%，可以随机选择一个时间
                median_duration = 7 / 24  # 7小时，单位为天
                fluctuation = median_duration * 0.2
                duration = random.uniform(median_duration - fluctuation, median_duration + fluctuation)
            else:
                interval = dose_time - dose_times[dose_idx - 1]
                if dose_idx == 1:
                    # 第二次注射中位时间为7/24h，上下浮动20%，可以随机选择一个时间
                    median_duration = 4.3 / 24  # 4.3小时，单位为天
                    fluctuation = median_duration * 0.2
                    duration = random.uniform(median_duration - fluctuation, median_duration + fluctuation)
                else:
                    median_duration = 3.4 / 24  # 3.4小时，单位为天
                    fluctuation = median_duration * 0.2
                    duration = random.uniform(median_duration - fluctuation, median_duration + fluctuation)
            
            row_data = {
                "ID": id_counter,
                "dose_number": dose_idx + 1,  # 第几次给药（从1开始）
                "dose": dose,
                "dose_time": dose_time,
                "interval": interval,  # 与上次给药的间隔（天）
                "duration": duration
            }
            # 添加协变量列
            for idx, cov_name in enumerate(covariate_names):
                row_data[cov_name] = cov_combo[idx]
            
            rows.append(row_data)
        
        id_counter += 1
    
    # 恒定剂量方案
    end_id = n_variable_dose + n_constant_dose
    while id_counter <= end_id:
        # 随机选择一个协变量组合
        cov_combo = random.choice(cov_combinations)
        weight = cov_combo[0]  # WEIGHT是第一个协变量
        
        # 随机选择一个固定的剂量水平
        chosen_dose_per_kg = random.choice(weighted_dose_values)
        
        dose_lst, dose_times = generate_dosing_schedule(weight, is_variable=False, 
                                                       chosen_dose_per_kg=chosen_dose_per_kg)
        
        # 将每次给药展开为单独的行（长格式）
        for dose_idx, (dose, dose_time) in enumerate(zip(dose_lst, dose_times)):
            # 计算与上次给药的间隔（第一次给药间隔为0或None）
            if dose_idx == 0:
                interval = None  # 第一次给药没有间隔
                # 第一次注射中位时间为7/24h，上下浮动20%，可以随机选择一个时间
                median_duration = 7 / 24  # 7小时，单位为天
                fluctuation = median_duration * 0.2
                duration = random.uniform(median_duration - fluctuation, median_duration + fluctuation)
            else:
                interval = dose_time - dose_times[dose_idx - 1]
                if dose_idx == 1:
                    # 第二次注射中位时间为7/24h，上下浮动20%，可以随机选择一个时间
                    median_duration = 4.3 / 24  # 4.3小时，单位为天
                    fluctuation = median_duration * 0.2
                    duration = random.uniform(median_duration - fluctuation, median_duration + fluctuation)
                else:
                    median_duration = 3.4 / 24  # 3.4小时，单位为天
                    fluctuation = median_duration * 0.2
                    duration = random.uniform(median_duration - fluctuation, median_duration + fluctuation)
            
            row_data = {
                "ID": id_counter,
                "dose_number": dose_idx + 1,  # 第几次给药（从1开始）
                "dose": dose,
                "dose_time": dose_time,
                "interval": interval,  # 与上次给药的间隔（天）
                "duration": duration
            }
            # 添加协变量列
            for idx, cov_name in enumerate(covariate_names):
                row_data[cov_name] = cov_combo[idx]
            
            rows.append(row_data)
        
        id_counter += 1
    
    df = pd.DataFrame(rows)
    df = df[df["dose"]!=0]
    # 调整列顺序：ID, dose_number, dose, dose_time, interval, 协变量
    column_order = ["ID", "dose_number", "dose", "dose_time", "interval", "duration"] + covariate_names
    df = df[column_order]
    df.to_csv(output_path, index=False)
    print(f"CSV文件已生成：{output_path}，共{len(df)}行（长格式，每行代表一次给药）")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="data/dara/simulated_data/generate_dose_cov.csv")
    parser.add_argument("--feature-area", type=str, default="data/dara/poppk_data/feature_area.xlsx",
                       help="feature_area.xlsx文件路径，用于读取WEIGHT和ALB的取值范围")
    parser.add_argument("--n_variable_dose", type=int, default=3000)
    parser.add_argument("--n_constant_dose", type=int, default=1000)
    args = parser.parse_args()
    generate_dose_cov(output_path=args.output, feature_area_path=args.feature_area, n_variable_dose=args.n_variable_dose, n_constant_dose=args.n_constant_dose)
