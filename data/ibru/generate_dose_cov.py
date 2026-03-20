import argparse
import pandas as pd
import itertools
import random

random.seed(42)
def generate_dose_cov(output_path: str,
                      feature_area_path: str = "data/ibru/poppk_data/feature_area.xlsx",
                      n_variable_dose: int = 2000,
                      n_constant_dose: int = 500,
                      dose_values=None,
                      total_days: int = 240
) -> None:
    """生成给药-协变量组合并写入CSV（适用于ibru药物）。
    
    ibru药物的剂量按照片剂规格计算，通常为0，140，280，420，协变量包括meal和CYP3Ai。
    其中meal为0和1，表示是否在给药前进餐，CYP3Ai为0，1，2，表示CYP3Ai的基因型。
    给药间隔通常为24小时，给药次数为6-10次（随机选择）。
    """
    if dose_values is None:
        dose_values = [0, 140, 280, 420]
    weighted_dose_values = []
    zero_weight = 1  # 0的出现权重
    nonzero_weight = 9  # 非0剂量的出现权重，可根据需要调整
    for dose in dose_values:
        if dose == 0:
            weighted_dose_values.extend([dose] * zero_weight)
        else:
            weighted_dose_values.extend([dose] * nonzero_weight)
    first_dose_values = [dose for dose in dose_values if dose != 0]
    # 协变量配置：WEIGHT, ALB, TPMM, SEX
    covariate_config = {
            "meal": [0, 1],
            "CYP3Ai":  [0, 1, 2]
    }
    
    covariate_names = list(covariate_config.keys())
    covariate_values_list = list(covariate_config.values())
    
    # 生成所有协变量的组合
    cov_combinations = list(itertools.product(*covariate_values_list))
    print(f"协变量组合总数: {len(cov_combinations)}")
    
    rows = []
    id_counter = 1
    
    def generate_dosing_schedule(is_variable=True, chosen_dose_value=None, weight=None):
        """生成给药方案
        
        参数:
            weight: 体重(kg)
            is_variable: 是否为可变剂量方案
            chosen_dose_per_kg: 恒定剂量方案的剂量水平（mg/kg），如果为None则随机选择
        
        返回:
            (dose_lst, dose_times): 剂量列表和给药时间列表
        """
        if weight is None:
            weight = 1
        dose_lst = []
        dose_times = []
        dosing_interval = random.choice([24, 48, 72, 96])
        # 第一次给药(不应该是0)

        if is_variable:
            first_dose_value = weight * random.choice(first_dose_values)
        else:
            first_dose_value = weight * chosen_dose_value
        
        # 正常第一次给药
        first_dose = first_dose_value
        dose_lst.append(first_dose)
        dose_times.append(0)  # 第0天
        next_dose_time = dosing_interval
        
        # 后续给药
        while next_dose_time < total_days:
            if is_variable:
                # 可变剂量：随机选择剂量水平
                # INSERT_YOUR_CODE
                # 为了降低0出现的概率，可以人为加权，把非0的剂量多复制几遍后再random.choice
                # 例如，对dose_values，通常0可能出现频率较高。我们可以把非0剂量各复制几遍，0只放一遍。
                dose_value = weight * random.choice(weighted_dose_values)
            else:
                # 恒定剂量：使用相同的剂量水平
                dose_value = weight * chosen_dose_value
            actual_dose = dose_value
            dose_lst.append(actual_dose)
            dose_times.append(next_dose_time)
            next_dose_time += dosing_interval
        
        return dose_lst, dose_times
    
    # 可变剂量方案
    while id_counter <= n_variable_dose:
        # 随机选择一个协变量组合
        cov_combo = random.choice(cov_combinations)
        
        dose_lst, dose_times = generate_dosing_schedule(is_variable=True, chosen_dose_value=None, weight=None)
        
        # 将每次给药展开为单独的行（长格式）
        for dose_idx, (dose, dose_time) in enumerate(zip(dose_lst, dose_times)):
            
            row_data = {
                "ID": id_counter,
                "dose_number": dose_idx + 1,  # 第几次给药（从1开始）
                "dose": dose,
                "dose_time": dose_time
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
        
        # 随机选择一个固定的剂量水平
        chosen_dose_value = random.choice(first_dose_values)
        
        dose_lst, dose_times = generate_dosing_schedule(is_variable=False, 
                                                       chosen_dose_value=chosen_dose_value, weight=None)
        
        # 将每次给药展开为单独的行（长格式）
        for dose_idx, (dose, dose_time) in enumerate(zip(dose_lst, dose_times)):
            
            row_data = {
                "ID": id_counter,
                "dose_number": dose_idx + 1,  # 第几次给药（从1开始）
                "dose": dose,
                "dose_time": dose_time
            }
            # 添加协变量列
            for idx, cov_name in enumerate(covariate_names):
                row_data[cov_name] = cov_combo[idx]
            
            rows.append(row_data)
        
        id_counter += 1
    
    df = pd.DataFrame(rows)
    df = df[df["dose"]!=0]
    # 调整列顺序：ID, dose_number, dose, dose_time, interval, 协变量
    column_order = ["ID", "dose_number", "dose", "dose_time"] + covariate_names
    df = df[column_order]
    df.to_csv(output_path, index=False)
    print(f"CSV文件已生成：{output_path}，共{len(df)}行（长格式，每行代表一次给药）")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="data/ibru/simulated_data/generate_dose_cov.csv")
    parser.add_argument("--feature-area", type=str, default="data/ibru/poppk_data/feature_area.xlsx",
                       help="feature_area.xlsx文件路径，用于读取WEIGHT和ALB的取值范围")
    parser.add_argument("--n_variable_dose", type=int, default=2000)
    parser.add_argument("--n_constant_dose", type=int, default=500)
    args = parser.parse_args()
    generate_dose_cov(output_path=args.output, feature_area_path=args.feature_area, n_variable_dose=args.n_variable_dose, n_constant_dose=args.n_constant_dose)
