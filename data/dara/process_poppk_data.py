#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
处理PopPK数据脚本
- 读取pc_data.csv, lb_screen.xlsx, dm_handle.xlsx
- 合并数据并筛选KD组患者（ARMCD包含KRD或CFZDEX）
- 计算协变量：CLWEIGHT, CLALB, CLTPMM, V1WEIGHT, V1SEX
- 使用classify_myeloma函数判断TPMM（IGGTYPE）
"""

import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns

def clean_clinical_data(df):
    # 创建副本以避免修改原始数据
    df_out = df.copy()
    
    # ---------------------------------------------------------
    # 1. 免疫球蛋白 IGD, IGE, IGM 缺失值填充为 0
    # ---------------------------------------------------------
    for col in ['IGD', 'IGE', 'IGM', 'IGA', 'IGG','KLCFR_S', 'LLCFR_S']:
        if col in df_out.columns:
            # 将 NaN 填充为 0
            df_out[col] = df_out[col].fillna(0)
            
    # ---------------------------------------------------------
    # 2. 定义处理比值和成分互推的通用函数
    # ---------------------------------------------------------
    def process_ratio_group(row, num_col, den_col, ratio_col, max_val):
        """
        处理一组 分子(num), 分母(den), 比值(ratio) 的逻辑
        """
        # 获取当前行的值
        num = row.get(num_col)
        den = row.get(den_col)
        rat = row.get(ratio_col)
        
        # --- 情况 A: 比值缺失，尝试计算 ---
        if pd.isna(rat):
            if pd.notna(num) and pd.notna(den):
                if den == 0:
                    # 分母为0，比值趋于无穷大，取统计最大值
                    rat = max_val
                elif num == 0:
                    # 分子为0，比值为0，取极小值 0.000001
                    rat = 0.000001
                else:
                    # 正常计算
                    rat = num / den
        
        # --- 情况 B: 比值已知 (或刚计算出)，反推缺失的分子/分母 ---
        if pd.notna(rat):
            # 反推分子: Num = Ratio * Den
            if pd.isna(num) and pd.notna(den):
                num = rat * den
            
            # 反推分母: Den = Num / Ratio
            if pd.isna(den) and pd.notna(num):
                if rat != 0:
                    den = num / rat
                else:
                    # 如果比值是0，分母无法确切反推，通常保持 NaN 或需特殊处理
                    pass 

        # 返回处理后的三个值
        return pd.Series([num, den, rat], index=[num_col, den_col, ratio_col])

    # ---------------------------------------------------------
    # 3. 应用逻辑到具体变量组
    # ---------------------------------------------------------

    # 第二组: KLCLLCFR_S (比值) = KLCFR_S (分子) / LLCFR_S (分母)
    # 统计最大值: 2256.85
    if set(['KLCFR_S', 'LLCFR_S', 'KLCLLCFR_S']).issubset(df_out.columns):
        df_out[['KLCFR_S', 'LLCFR_S', 'KLCLLCFR_S']] = df_out.apply(
            lambda row: process_ratio_group(row, 'KLCFR_S', 'LLCFR_S', 'KLCLLCFR_S', 2256.85), 
            axis=1
        )
        
    return df_out

def classify_myeloma(row):
    """
    根据患者的实验室数据判断多发性骨髓瘤类型（四分类）
    
    Parameters:
    row: pandas Series, 包含所需变量的一行数据
    
    Returns:
    str: 骨髓瘤类型（IgG型, IgA型, IgD型, 轻链型, 其他型, 无法确定）
    """
    
    # 提取关键变量值
    mcprot = row['MCPROT_S']  # 血清单克隆蛋白
    iga = row['IGA']  # 免疫球蛋白A
    igg = row['IGG']  # 免疫球蛋白G
    igm = row['IGM']  # 免疫球蛋白M
    igd = row['IGD']  # 免疫球蛋白D
    
    # 定义阈值（根据实际情况调整）
    IGG_HIGH = 7.6
    
    # 检查是否有单克隆免疫球蛋白病
    if mcprot < 0:  # 假设0或负值表示无
        return "无单克隆免疫球蛋白病证据"
    
    try:
        # 1. 首先检查轻链型（最高优先级）
        # 轻链型特征：血清M蛋白低，轻链比值异常，骨髓仅轻链阳性
        if (mcprot == 0) and (igg < IGG_HIGH):
            return "lightchain"
        else:
            if (mcprot >0): 
                if igd > 80:
                    return "IgD"
                else:
                    if igg < 8:
                        return "IgA"
                    else:
                        return "IgG"

    except (TypeError, ValueError, KeyError) as e:
        return f"数据错误: {str(e)}"


def process_poppk_data(pc_data_path, pop_feature_path, lb_screen_path, dm_handle_path, ref_time_path, output_path=None, 
                       theta9=None, theta10=None, theta11=None, theta12=None, theta13=None):
    """
    处理PopPK数据
    
    Parameters:
    -----------
    pc_data_path : str
        pc_data.csv文件路径
    pop_feature_path : str
        其他特征from cx
    lb_screen_path : str
        lb_screen.xlsx文件路径
    dm_handle_path : str
        dm_handle.xlsx文件路径
    output_path : str, optional
        输出文件路径，如果为None则不保存
    theta9-13 : float, optional
        协变量公式中的THETA参数
    
    Returns:
    --------
    df_KD : pandas DataFrame
        处理后的KD组数据
    """
    # 读取数据
    print("读取数据文件...")
    df_pc = pd.read_csv(pc_data_path)
    df_other = pd.read_csv(pop_feature_path)
    #按照id分组进行backfill
    df_other = df_other.groupby("ID").apply(lambda x: x.fillna(method="backfill")).reset_index(drop=True)
    df_other = df_other[df_other["TIME"]==0]
    df_lb = pd.read_excel(lb_screen_path)
    df_dm = pd.read_excel(dm_handle_path)
    
    print(f"pc_data形状: {df_pc.shape}")
    print(f"lb_screen形状: {df_lb.shape}")
    print(f"dm_handle形状: {df_dm.shape}")
    
    # 合并lb_screen和dm_handle（基于USUBJID）
    print("\n合并lb_screen和dm_handle...")
    df_feature = pd.merge(df_lb, df_dm, on='USUBJID', how='outer')
    print(f"合并后feature数据形状: {df_feature.shape}")
    print(f"feature数据患者数量: {df_feature['USUBJID'].nunique()}")
    # 寻找那些在df_other中但不在df_feature中的列
    # 寻找那些在df_other中但不在df_feature中的列
    cols_only_in_other = [col for col in df_other.columns[3:-2] if col not in df_feature.columns]
    if cols_only_in_other:
        print(f"在df_other中但不在df_feature中的列有: {cols_only_in_other}")
    else:
        print("df_other中的所有列在df_feature中都存在")

    # 把这些列的结果也根据ID合并进df_feature中
    # 将df_other中的cols_only_in_other列和['ID']合并到df_feature，避免重复
    if cols_only_in_other:
        # 保留df_other的ID列和要补充的列（去重, 避免冗余）
        df_other_add = df_other[['ID'] + cols_only_in_other].drop_duplicates(subset=['ID'])
        df_other_add["ID"] = df_other_add["ID"].astype(int)
        # 先确保df_feature存在ID列
        if 'ID' not in df_feature.columns:
            # 提取ID
            try:
                df_feature['ID'] = df_feature['USUBJID'].str.split("-").str[-1].astype(int)
            except Exception:
                df_feature['ID'] = df_feature['USUBJID']
        # 合并进df_feature
        df_feature = pd.merge(df_feature, df_other_add, on='ID', how='left')
        print(f"已将df_other中 {cols_only_in_other} 列合并进df_feature。")

    # 检查pc_data中的ID格式
    print(f"\npc_data中ID类型: {df_pc['ID'].dtype}")
    print(f"pc_data中ID示例: {df_pc['ID'].head().tolist()}")
    print(f"feature中ID类型: {df_feature['ID'].dtype}")
    print(f"feature中ID示例: {df_feature['ID'].head().tolist()}")


    # 显示ARMCD分布（如果存在）
    if 'ARMCD' in df_feature.columns:
        print(f"\nARMCD分布:")
        print(df_feature['ARMCD'].value_counts())
    else:
        print("\n警告: 未找到ARMCD列")
    
    # 筛选KD组患者
    print("\n筛选KD组患者...")
    if 'ARMCD' in df_feature.columns:
        df_KD = df_feature[df_feature['ARMCD'].str.contains('KRD', na=False) | 
                          df_feature['ARMCD'].str.contains('CFZDEX', na=False)].copy()

    else:
        print("错误: 未找到ARMCD列，无法筛选KD组患者")
        raise ValueError("未找到ARMCD列，无法筛选KD组患者")

    # 对KD组增加KRD和CFZDEX变量，初始值为0，根据ARMCD补充
    df_KD['KRD'] = 0
    df_KD['CFZDEX'] = 0
    if 'ARMCD' in df_KD.columns:
        df_KD.loc[df_KD['ARMCD'].str.contains('KRD', na=False), 'KRD'] = 1
        df_KD.loc[df_KD['ARMCD'].str.contains('CFZDEX', na=False), 'CFZDEX'] = 1

    # 检查KRD和CFZDEX两个变量的和是否为1（互斥关系）
    if 'KRD' in df_KD.columns and 'CFZDEX' in df_KD.columns:
        sum_krd_cfzdex = df_KD['KRD'] + df_KD['CFZDEX']
        unique_sums = sum_krd_cfzdex.unique()
        print(f"KRD+CFZDEX组合唯一值: {unique_sums}; 应为[1]")
        if set(unique_sums) == {1}:
            print("验证通过: KRD和CFZDEX是互斥的，每一行其和为1")
        else:
            wrong_rows = df_KD.loc[~sum_krd_cfzdex.isin([1])]
            print(f"存在{len(wrong_rows)}行KRD+CFZDEX不为1，请检查：")
            print(wrong_rows[['ID','ARMCD','KRD','CFZDEX']])
    else:
        print("未找到KRD或CFZDEX列，无法验证互斥性")
    
    # 根据BLACK WHITE ASIAN等三列的结果(0/1)增加一列"OTHER_RACE"
    # 只有当这三列都为0才判为OTHER_RACE，其余情况为0
    race_cols = ['BLACK', 'WHITE', 'ASIAN']
    # 如果缺少这些列，先警告
    missing_race_cols = [col for col in race_cols if col not in df_KD.columns]
    if missing_race_cols:
        print(f"警告: 缺少以下种族列: {missing_race_cols}，无法生成OTHER_RACE")
        df_KD['OTHER_RACE'] = None
    else:
        # 确保三列都是0/1，若不是则先填充缺失为0
        df_KD[race_cols] = df_KD[race_cols].fillna(0)
        # 自动转为int（部分表格有可能是float）
        df_KD[race_cols] = df_KD[race_cols].astype(int)
        # 只有全为0才other
        df_KD['OTHER_RACE'] = ((df_KD[race_cols].sum(axis=1) == 0)).astype(int)
        print(f"\nRACE分布:")
        print(df_KD['OTHER_RACE'].value_counts())
    # 检查BLACK WHITE ASIAN OTHER_RACE四个变量的和是否为1（互斥关系）
    race_check_cols = ['BLACK', 'WHITE', 'ASIAN', 'OTHER_RACE']
    missing_race_check_cols = [col for col in race_check_cols if col not in df_KD.columns]
    if missing_race_check_cols:
        print(f"警告: 缺少以下用于互斥性检查的种族列: {missing_race_check_cols}，跳过互斥性检查")
    else:
        # 填充可能的缺失值为0并转换类型
        df_KD[race_check_cols] = df_KD[race_check_cols].fillna(0).astype(int)
        sum_race_vars = df_KD[race_check_cols].sum(axis=1)
        unique_race_sums = sum_race_vars.unique()
        print(f"BLACK+WHITE+ASIAN+OTHER_RACE组合唯一值: {unique_race_sums}; 应为[1]")
        if set(unique_race_sums) == {1}:
            print("验证通过: BLACK/WHITE/ASIAN/OTHER_RACE 是互斥关系，每一行其和为1")
        else:
            wrong_race_rows = df_KD.loc[~sum_race_vars.isin([1])]
            print(f"存在{len(wrong_race_rows)}行BLACK+WHITE+ASIAN+OTHER_RACE不为1，请检查：")
            print(wrong_race_rows[['ID'] + race_check_cols])
    
    print(f"KD组数据形状: {df_KD.shape}")
    n_subjects_kd = df_KD['ID'].nunique()
    print(f"KD组患者数量: {n_subjects_kd}")
    
    if n_subjects_kd != 107:
        print(f"警告: 期望107个患者，实际找到{n_subjects_kd}个患者")
    
    # 显示KD组ARMCD分布
    if 'ARMCD' in df_KD.columns:
        print(f"\nKD组ARMCD分布:")
        print(df_KD['ARMCD'].value_counts())
    
    # 计算Myeloma_Type（需要确保有必要的列）
    required_cols = ['MCPROT_S', 'IGA', 'IGG', 'IGM', 'IGD']
    missing_cols = [col for col in required_cols if col not in df_KD.columns]
    
    if missing_cols:
        print(f"\n警告: 缺少以下列用于分类: {missing_cols}")
        if missing_cols:
            print("将跳过Myeloma_Type计算")
            df_KD['Myeloma_Type'] = 'Unknown'
            df_KD['TPMM'] = 0
    else:
        print("\n计算Myeloma_Type...")
        df_KD['Myeloma_Type'] = df_KD.apply(classify_myeloma, axis=1)
        print(f"Myeloma_Type分布:")
        print(df_KD['Myeloma_Type'].value_counts())
        
        # 创建IGGTYPE: 如果Myeloma_Type == "IgG"则IGGTYPE=1，否则为0
        df_KD['TPMM'] = (df_KD['Myeloma_Type'] == 'IgG').astype(int)
        print(f"\nIGGTYPE分布:")
        print(df_KD['TPMM'].value_counts())
    
    # 将SEX列转换为0/1: M -> 1, F -> 0
    if 'SEX' in df_KD.columns:
        df_KD['SEX'] = df_KD['SEX'].map({'M': 1, 'F': 0})
        if df_KD['SEX'].isnull().any():
            print("警告: SEX列存在非'M'或'F'的值，已被处理为NaN")
    else:
        print("警告: 未找到SEX列，无法处理SEX为0/1")
    # 检查必要的协变量列
    required_cov_cols = ['WEIGHT', 'ALB', 'SEX']
    missing_cov_cols = [col for col in required_cov_cols if col not in df_KD.columns]
    if missing_cov_cols:
        print(f"\n错误: 缺少以下协变量列: {missing_cov_cols}")
        print("可用列:", df_KD.columns.tolist())
        raise ValueError(f"缺少必要的协变量列: {missing_cov_cols}")
    
    # 检查其他变量
    required_cols  = ["WEIGHT","HEIGHT","AGE",
                      "ALT", "ALP", "AST", "LDH","BILI",  "CREAT", "URATE_S", "BUN", "ALB",
                       "CA", "GLUC_S", "CL", "K", "SODIUM", "MG","PHOS",	"BICARB",	
                      "NEUT","MONO","HGB", "PLAT", "LYM", "WBC",	
                      "DIABP","SYSBP", "TEMP", "PULSE",	
                      "IGG", "IGA", "IGM", "IGD", "IGE",
                      "MCPROT_S", "MPROTS_S", "PROT", "MPROTSPT_S","PROT_U",
                      "PLSCECE_BMA","KLCFR_S",	"LLCFR_S",	"KLCLLCFR_S",
                      "CFZDEX",	"KRD", "TPMM",
                      "SEX", "ASIAN", "BLACK", "WHITE", "OTHER_RACE",	
                 	]
    df_KD = df_KD[["ID"]+required_cols]
    
    df_cleaned_KD = clean_clinical_data(df_KD)
        #检查df_feature中缺失的值，如有缺失就从df_other中补充
    for col in df_cleaned_KD.columns:
        if df_cleaned_KD[col].isnull().any():
            # print(f"列{col}存在缺失值")
            #按行循环，根据ID索引
            for index in df_cleaned_KD[df_cleaned_KD[col].isnull()].index:
                id = df_cleaned_KD.loc[index,"ID"]
                if not np.isnan(df_other[df_other["ID"]==id][col].values):
                    df_cleaned_KD.loc[index,col] = df_other[df_other["ID"]==id][col].values
                    # print(f"ID{id}的{col}特征已补全")
                else:
                    print(f"ID{id}仍缺失{col}")
    for col in ['MG', 'MCPROT_S', 'IGA', 'IGG', 'IGM', 'IGD','IGE', 'KLCFR_S', 'KLCLLCFR_S']:
        plt.figure(figsize=(8, 8))
        # sns.kdeplot(df[col].values, shade=True, label='real data', color='g')
        #加一个柱状图
        sns.histplot(df_cleaned_KD[col].values, bins=20, alpha=0.5, color='b')
        plt.title(col)
        plt.xlabel(col)
        plt.savefig(os.path.join(script_dir, "feature_data", "distribution_" + col + ".png"))
        plt.cla()
    
    # 合并pc_data和feature_data（基于ID）
    # 注意：pc_data可能有多个时间点，feature_data可能每个患者只有一行
    print("\n合并pc_data和feature_data...")
    # 确保ID类型一致
    df_pc['ID'] = df_pc['ID'].astype(int).astype(str)
    df_cleaned_KD['ID'] = df_cleaned_KD['ID'].astype(str)
    # 如果feature_data中没有TIME列，我们需要将特征数据合并到每个时间点
    if 'TIME' not in df_cleaned_KD.columns:
        # 为每个ID保留一行特征数据（去重）
        df_KD_unique = df_cleaned_KD.drop_duplicates(subset=['ID']).copy()
        print(f"去重后feature数据形状: {df_KD_unique.shape}")
        
        # 合并到pc_data的每一行
        df_merged = pd.merge(df_pc, df_KD_unique, on='ID', how='inner')
    else:
        # 如果有TIME列，基于ID和TIME合并
        df_merged = pd.merge(df_pc, df_feature, on=['ID', 'TIME'], how='left')
    
    print(f"合并后数据形状: {df_merged.shape}")
    print(f"合并后患者数量: {df_merged['ID'].nunique()}")
    print(df_merged.columns)
    dara_pop = df_merged[df_pc.columns.tolist()+["WEIGHT","ALB","TPMM","SEX"]]
    # 保存结果
    if output_path:
        print(f"\n保存结果到: {output_path}")
        df_merged.to_csv(output_path, index=False)
        df_KD_unique.to_csv(output_path.replace(".csv","feature_data.csv"),index=False)
        dara_pop.to_csv(output_path.replace(output_path.split("/")[-1],"poppk_data_dara.csv"),index=False)
        print("保存完成！")
    
    
    return df_merged


if __name__ == "__main__":
    # 获取脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 文件路径
    pc_data_path = os.path.join(script_dir, "poppk_data", "pc_data.csv")
    pop_feature_path =  os.path.join(script_dir, "poppk_data", "feature_data.csv")
    lb_screen_path = os.path.join(script_dir, "feature_data", "lb_screen.xlsx")
    dm_handle_path = os.path.join(script_dir, "feature_data", "dm_handle.xlsx")
    ref_time_path = os.path.join(script_dir, "finetune_data", "all_data.csv")
    output_path = os.path.join(script_dir, "poppk_data", "pop_data_KD_allfeature.csv")
    
    
    # 检查文件是否存在
    print("检查文件是否存在...")
    for path, name in [(pc_data_path, "pc_data.csv"), 
                       (pop_feature_path, "feature_data.csv"), 
                       (lb_screen_path, "lb_screen.xlsx"), 
                       (dm_handle_path, "dm_handle.xlsx")]:
        if os.path.exists(path):
            print(f"✓ {name} 存在")
        else:
            print(f"✗ {name} 不存在: {path}")
    
    # 处理数据
    # 注意: THETA参数可以根据实际模型估计值设置
    # 这里先不设置，使用默认值（指数为1，THETA(11)和THETA(13)为0）
    df_KD = process_poppk_data(
        pc_data_path=pc_data_path,
        pop_feature_path=pop_feature_path,
        lb_screen_path=lb_screen_path,
        dm_handle_path=dm_handle_path,
        ref_time_path=ref_time_path,
        output_path=output_path,
    )
    
    print(f"\n处理完成！最终KD组患者数量: {df_KD['ID'].nunique()}")
