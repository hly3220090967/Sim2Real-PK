#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
描述性统计分析脚本
对feature_data.csv进行描述性统计分析，在忽略TIME列的情况下进行去重
并将统计结果合并到变量解释表中
"""

import pandas as pd
import numpy as np
import os

# 设置文件路径
base_dir = '/home/ubuntu/hanluyao/ibrutinib/new_pretrain/data/dara/poppk_data'
data_file = os.path.join(base_dir, 'pop_data_KD_allfeaturefeature_data.csv')
variable_explain_file = os.path.join(base_dir, 'variable_explain.csv')

# 可选：是否保存中间文件（设为False则不保存单独的统计文件）
SAVE_INTERMEDIATE_FILES = False

def main():
    print("=" * 80)
    print("开始进行描述性统计分析")
    print("=" * 80)
    
    # 第一步：读取数据
    print("\n【步骤1】读取数据...")
    try:
        df = pd.read_csv(data_file)
        print(f"原始数据形状: {df.shape[0]} 行 × {df.shape[1]} 列")
        print(f"原始数据列名: {list(df.columns[:5])}... (共{len(df.columns)}列)")
    except Exception as e:
        print(f"读取数据时出错: {e}")
        return
    
    # 第二步：在忽略TIME列的情况下删除重复行
    #对于每一个特征分别去重后再合并
    # df_new = df[["ID","TIME"]]
    # cols_except_time = [col for col in df.columns if col.upper() != 'TIME']
    # for feat in cols_except_time:
    #     if feat!= "ID":
    #         cols = df[["ID","TIME",feat]]
    #         cols_deduplicated = cols.drop_duplicates(subset=[feat], keep='first')
    #         df_new = pd.merge(df_new, cols_deduplicated, how="left", on=["ID","TIME"])
            
    print("\n【步骤2】在忽略TIME列的情况下删除重复行...")
    # 获取除TIME列外的所有列
    df_deduplicated = df
    print(f"去重后数据形状: {df_deduplicated.shape[0]} 行 × {df_deduplicated.shape[1]} 列")
    print(f"删除了 {df.shape[0] - df_deduplicated.shape[0]} 行重复数据")
    df_deduplicated.to_csv(f"{base_dir}/feature_data_dedup.csv")
    # 第三步：描述性统计分析
    print("\n【步骤3】进行描述性统计分析...")
    
    # 选择数值型列进行统计分析（排除ID和TIME）
    numeric_cols = df_deduplicated.select_dtypes(include=[np.number]).columns.tolist()
    if 'ID' in numeric_cols:
        numeric_cols.remove('ID')
    if 'TIME' in numeric_cols:
        numeric_cols.remove('TIME')
    
    print(f"\n数值型特征数量: {len(numeric_cols)}")
    
    # 基本描述性统计
    print("\n" + "=" * 80)
    print("基本描述性统计")
    print("=" * 80)
    desc_stats = df_deduplicated[numeric_cols].describe()
    print(desc_stats)
    
    # 额外统计信息
    print("\n" + "=" * 80)
    print("额外统计信息")
    print("=" * 80)
    
    # 计算缺失值统计
    missing_stats = df_deduplicated[numeric_cols].isnull().sum()
    missing_pct = (missing_stats / len(df_deduplicated)) * 100
    
    additional_stats = pd.DataFrame({
        '缺失值数量': missing_stats,
        '缺失值百分比(%)': missing_pct.round(2),
        '非缺失值数量': len(df_deduplicated) - missing_stats,
        '唯一值数量': [df_deduplicated[col].nunique() for col in numeric_cols],
        '偏度': [df_deduplicated[col].skew() for col in numeric_cols],
        '峰度': [df_deduplicated[col].kurtosis() for col in numeric_cols]
    }, index=numeric_cols)
    
    print(additional_stats)
    
    # 合并基本统计量和额外统计信息
    # 转置desc_stats使其成为特征为行、统计量为列的格式
    desc_stats_t = desc_stats.T
    # 合并两个DataFrame
    combined_stats = pd.concat([desc_stats_t, additional_stats], axis=1)
    
    # 保存统计结果到文件（可选）
    output_dir = base_dir
    os.makedirs(output_dir, exist_ok=True)
    
    if SAVE_INTERMEDIATE_FILES:
        combined_stats_file = os.path.join(output_dir, 'descriptive_statistics.csv')
        combined_stats.to_csv(combined_stats_file, encoding='utf-8-sig')
        print(f"\n描述性统计结果已保存至: {combined_stats_file}")
        
        deduplicated_file = os.path.join(output_dir, 'feature_data_deduplicated.csv')
        df_deduplicated.to_csv(deduplicated_file, index=False, encoding='utf-8-sig')
        print(f"去重后的数据已保存至: {deduplicated_file}")
    
    # 第四步：基线信息（TIME=0）的描述性统计分析
    print("\n" + "=" * 80)
    print("【步骤4】计算基线信息（TIME=0）的描述性统计")
    print("=" * 80)
    
    baseline_combined_stats = None
    
    # 筛选TIME=0的数据（基线数据）
    if 'TIME' in df.columns:
        df_baseline = df[df['TIME'] == 0].copy()
        print(f"\n基线数据（TIME=0）形状: {df_baseline.shape[0]} 行 × {df_baseline.shape[1]} 列")
        print(f"基线受试者数量: {df_baseline['ID'].nunique() if 'ID' in df_baseline.columns else 'N/A'}")
        
        if len(df_baseline) > 0:
            # 如果同一个ID有多个TIME=0的记录，需要进一步处理
            # 通常基线数据每个ID应该只有一条记录，但为了保险起见，如果有多条则保留第一条
            if 'ID' in df_baseline.columns:
                duplicate_ids = df_baseline[df_baseline.duplicated(subset=['ID'], keep=False)]
                if len(duplicate_ids) > 0:
                    print(f"警告：发现 {len(duplicate_ids)} 条记录存在重复的ID，将保留每个ID的第一条记录")
                    df_baseline = df_baseline.drop_duplicates(subset=['ID'], keep='first')
                    print(f"去重后基线数据形状: {df_baseline.shape[0]} 行 × {df_baseline.shape[1]} 列")
            
            # 选择数值型列进行统计分析（排除ID和TIME）
            baseline_numeric_cols = df_baseline.select_dtypes(include=[np.number]).columns.tolist()
            if 'ID' in baseline_numeric_cols:
                baseline_numeric_cols.remove('ID')
            if 'TIME' in baseline_numeric_cols:
                baseline_numeric_cols.remove('TIME')
            
            print(f"\n基线数据数值型特征数量: {len(baseline_numeric_cols)}")
            
            # 基线数据基本描述性统计
            print("\n" + "-" * 80)
            print("基线数据基本描述性统计")
            print("-" * 80)
            baseline_desc_stats = df_baseline[baseline_numeric_cols].describe()
            print(baseline_desc_stats)
            
            # 基线数据额外统计信息
            print("\n" + "-" * 80)
            print("基线数据额外统计信息")
            print("-" * 80)
            
            baseline_missing_stats = df_baseline[baseline_numeric_cols].isnull().sum()
            baseline_missing_pct = (baseline_missing_stats / len(df_baseline)) * 100
            
            baseline_additional_stats = pd.DataFrame({
                '缺失值数量': baseline_missing_stats,
                '缺失值百分比(%)': baseline_missing_pct.round(2),
                '非缺失值数量': len(df_baseline) - baseline_missing_stats,
                '唯一值数量': [df_baseline[col].nunique() for col in baseline_numeric_cols],
                '偏度': [df_baseline[col].skew() for col in baseline_numeric_cols],
                '峰度': [df_baseline[col].kurtosis() for col in baseline_numeric_cols]
            }, index=baseline_numeric_cols)
            
            print(baseline_additional_stats)
            
            # 合并基线基本统计量和额外统计信息
            # 转置baseline_desc_stats使其成为特征为行、统计量为列的格式
            baseline_desc_stats_t = baseline_desc_stats.T
            # 合并两个DataFrame
            baseline_combined_stats = pd.concat([baseline_desc_stats_t, baseline_additional_stats], axis=1)
            
            if SAVE_INTERMEDIATE_FILES:
                baseline_combined_stats_file = os.path.join(output_dir, 'baseline_descriptive_statistics.csv')
                baseline_combined_stats.to_csv(baseline_combined_stats_file, encoding='utf-8-sig')
                print(f"\n基线描述性统计结果已保存至: {baseline_combined_stats_file}")
                
                baseline_data_file = os.path.join(output_dir, 'baseline_feature_data.csv')
                df_baseline.to_csv(baseline_data_file, index=False, encoding='utf-8-sig')
                print(f"基线数据已保存至: {baseline_data_file}")
        else:
            print("警告：未找到TIME=0的基线数据")
    else:
        print("警告：数据中未找到TIME列，无法进行基线分析")
    
    # 第五步：合并统计结果到变量解释表
    print("\n" + "=" * 80)
    print("【步骤5】合并统计结果到变量解释表")
    print("=" * 80)
    
    try:
        # 读取变量解释表（GBK编码）
        print("\n读取变量解释表...")
        df_explain = pd.read_csv(variable_explain_file)
        print(f"变量解释表形状: {df_explain.shape[0]} 行 × {df_explain.shape[1]} 列")
        
        # 设置索引为变量名
        if '变量名' in df_explain.columns:
            df_explain_indexed = df_explain.set_index('变量名')
        else:
            first_col = df_explain.columns[0]
            df_explain_indexed = df_explain.set_index(first_col)
        
        # 重命名统计结果的列，添加前缀以区分
        df_desc_stats = combined_stats.copy()
        df_desc_stats.columns = [f'全部数据_{col}' for col in df_desc_stats.columns]
        
        # 合并全部数据统计
        df_merged = df_desc_stats.join(df_explain_indexed, how='left')
        
        # 合并基线数据统计（如果有）
        if baseline_combined_stats is not None:
            df_baseline_stats = baseline_combined_stats.copy()
            df_baseline_stats.columns = [f'基线数据_{col}' for col in df_baseline_stats.columns]
            df_merged = df_merged.join(df_baseline_stats, how='inner')
        
        # 重置索引，使变量名成为一列
        df_merged = df_merged.reset_index()
        if '变量名' not in df_merged.columns:
            df_merged = df_merged.rename(columns={df_merged.columns[0]: '变量名'})
        
        print(f"合并后数据形状: {df_merged.shape[0]} 行 × {df_merged.shape[1]} 列")
        print(f"新增列数: {df_merged.shape[1] - df_explain.shape[1]}")
        
        # 保存合并结果
        output_file = os.path.join(output_dir, 'variable_explain_with_statistics_KD.csv')
        df_merged.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"\n合并结果已保存至: {output_file}")
        
    except Exception as e:
        print(f"合并统计结果到变量解释表时出错: {e}")
        print("将跳过合并步骤，统计结果已保存（如果启用了中间文件保存）")
    
    print("\n" + "=" * 80)
    print("分析完成！")
    print("=" * 80)

if __name__ == '__main__':
    main()
