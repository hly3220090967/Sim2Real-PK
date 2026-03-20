#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
为 pred_data*.dta 文件补全时间步
参考 process_poppk_data.py 中的时间补全逻辑
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path

def impute_time_steps(input_file, ref_time_path, output_file=None):
    """
    为 dta 文件补全缺失的时间步
    
    Parameters:
    -----------
    input_file : str
        输入的 dta 文件路径
    ref_time_path : str
        参考时间序列文件路径（CSV格式，包含ID和time列）
    output_file : str, optional
        输出文件路径，如果为None则覆盖原文件
    """
    print(f"\n处理文件: {input_file}")
    
    # 读取输入文件（虽然是.dta扩展名，但实际是CSV格式）
    try:
        df = pd.read_csv(input_file)
    except Exception as e:
        print(f"读取文件失败: {e}")
        return False
    
    print(f"原始数据形状: {df.shape}")
    print(f"原始数据列: {df.columns.tolist()[:10]}")
    
    # 检查必要的列
    if "ID" not in df.columns:
        print("错误: 数据中缺少 ID 列")
        return False
    if "TIME" not in df.columns:
        print("错误: 数据中缺少 TIME 列")
        return False
    
    # 读取参考时间序列
    if not os.path.exists(ref_time_path):
        print(f"警告: 参考时间序列文件不存在: {ref_time_path}，跳过时间补全")
        return False
    
    print(f"读取参考时间序列: {ref_time_path}")
    df_time_ref = pd.read_csv(ref_time_path, usecols=["ID", "time"])
    
    # 保证ID类型一致，防止合并失败
    df_time_ref["ID"] = df_time_ref["ID"].astype(df["ID"].dtype)
    
    # 为每个ID补全时间
    df_ids = df["ID"].unique()
    new_rows = []
    
    for id_ in df_ids:
        # 获取当前ID在数据中的时间点
        data_times = set(df.loc[df["ID"] == id_, "TIME"])
        
        # 获取参考时间序列中该ID应该有的时间点
        ref_times = set(df_time_ref.loc[df_time_ref["ID"] == id_, "time"])
        
        # 检查哪些时间点丢失
        missing_times = sorted(ref_times - data_times)
        
        if missing_times:
            # 获取该ID的一个样本行（优先选择MDV==0的行，如果没有则选择第一行）
            id_data = df[df["ID"] == id_]
            if "MDV" in df.columns:
                sample_rows = id_data[id_data["MDV"] == 0]
                if len(sample_rows) > 0:
                    sample_row = sample_rows.reset_index(drop=True).iloc[0]
                else:
                    sample_row = id_data.reset_index(drop=True).iloc[0]
            else:
                sample_row = id_data.reset_index(drop=True).iloc[0]
            
            # 为每个缺失的时间点创建新行
            for t in missing_times:
                new_row = sample_row.copy()
                new_row["TIME"] = t
                new_row["DV"] = -1
                # 其余指标至此点未知，保持原值（或设为NaN，根据需求调整）
                # 如果需要将其他列设为NaN，可以取消下面的注释
                # for col in new_row.index:
                #     if col not in ["ID", "TIME"]:
                #         new_row[col] = np.nan
                new_rows.append(new_row)
    
    # 如果有新行，合并到原数据
    if new_rows:
        print(f"补全数据：补充了 {len(new_rows)} 条缺失时间点数据")
        df_imputed = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
        df_imputed.sort_values(by=["ID", "TIME"], inplace=True)
        df_imputed.reset_index(drop=True, inplace=True)
    else:
        print("无需补全数据的时间，所有ID已包含所有时间点")
        df_imputed = df.copy()
    
    # 确定输出文件路径
    if output_file is None:
        output_file = input_file.replace(".dta","impute.dta")
    
    # 保存文件（保持CSV格式，但使用.dta扩展名）
    # 注意：由于原文件是CSV格式，我们保存为CSV格式以保持兼容性
    df_imputed.to_csv(output_file, index=False)
    print(f"已保存补全后的数据到: {output_file}")
    print(f"补全后数据形状: {df_imputed.shape}")
    
    return True


def main():
    """主函数：处理所有 pred_data*.dta 文件"""
    # 设置路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    crossval_dir = os.path.join(script_dir, "poppk_data", "crossval")
    ref_time_path = os.path.join(script_dir, "finetune_data", "all_data.csv")
    
    # 检查目录是否存在
    if not os.path.exists(crossval_dir):
        print(f"错误: 目录不存在: {crossval_dir}")
        return
    
    # 处理 pred_data0.dta 到 pred_data4.dta
    for i in range(5):
        input_file = os.path.join(crossval_dir, f"pred_data{i}.dta")
        
        if not os.path.exists(input_file):
            print(f"警告: 文件不存在，跳过: {input_file}")
            continue
        
        # 补全时间步（覆盖原文件）
        success = impute_time_steps(input_file, ref_time_path, output_file=None)
        
        if success:
            print(f"✓ 成功处理 pred_data{i}.dta")
        else:
            print(f"✗ 处理 pred_data{i}.dta 失败")
    
    print("\n所有文件处理完成！")


if __name__ == "__main__":
    main()
