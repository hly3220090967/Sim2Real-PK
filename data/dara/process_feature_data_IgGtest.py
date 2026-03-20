#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
处理特征数据脚本
- 只保留每个受试者0和0.01时刻的数据
- 有0则用0，0是空的则用0.01补全
- 每个受试者只有一行特征
- 根据IGA, IGE, IGG, IGM区分患者类型
"""

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

def classify_myeloma(row):
    """
    根据患者的实验室数据判断多发性骨髓瘤类型（四分类）
    
    Parameters:
    row: pandas Series, 包含所需变量的一行数据
    
    Returns:
    str: 骨髓瘤类型（IgG型, IgA型, IgD型, 轻链型, 其他型, 无法确定）
    """
    
    # 提取关键变量值
    mg = row['MG']  # 单克隆免疫球蛋白病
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




# ------------------------------------------
# 应用到 pandas DataFrame
# ------------------------------------------

# df = pd.read_csv("your_data.csv")


def process_feature_data(df, output_file=None):
    """
    处理特征数据
    
    Parameters:
    -----------
    input_file : str
        输入CSV文件路径
    output_file : str, optional
        输出CSV文件路径，如果为None则自动生成
    """
    

    return df

if __name__ == "__main__":
    # 输入文件路径
    input_file1 = "feature_data/lb_screen.xlsx"
    input_file2 = "feature_data/dm_handle.xlsx"
    conc_file = "feature_data/pc_dose_dara_raw.xlsx"
    mannual_file = "feature_data/dara_feature_data_103_mannual.csv"
    # 获取脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_path1 = os.path.join(script_dir, input_file1)
    input_path2 = os.path.join(script_dir, input_file2)
    df1 = pd.read_excel(input_path1)
    df2 = pd.read_excel(input_path2)
    df_conc = pd.read_excel(os.path.join(script_dir, conc_file))
    df_conc["ID"] = df_conc["USUBJID"].str.split("-").str[-1].astype(int)
    df_mannual = pd.read_csv(os.path.join(script_dir, mannual_file))
    df_mannual["ID"] = df_mannual["USUBJID"].str.split("-").str[-1].astype(int)
    df_conc_mannual = pd.merge(df_conc, df_mannual, on='ID', how='inner')
    df_conc_mannual = df_conc_mannual[["ID", "Myeloma_Type", "ARMCD"]].drop_duplicates()
    print(f"df_conc_mannual分布: {df_conc_mannual['Myeloma_Type'].value_counts()}")
    print(f"df_conc_mannual给药分组:  {df_conc_mannual['ARMCD'].value_counts()}")
    df = pd.merge(df1, df2, on='USUBJID', how='inner')
    df_unique = df.drop_duplicates(subset=['USUBJID','ARMCD'])
    print(f"df_unique患者数量: {df_unique['USUBJID'].nunique()}")
    print(f"df_unique给药分组:  {df_unique['ARMCD'].value_counts()}")
    # 处理数据
    print(f"原始数据形状: {df.shape}")
    print(f"受试者数量: {df['USUBJID'].nunique()}")
    #pd组：根据ARMCD列筛选出受试者，筛选出字符串中包含POMDEX或者PMDEXPA的受试者
    df_pd = df[df['ARMCD'].str.contains('POMDEX') | df['ARMCD'].str.contains('PMDEXPA')]
    # df_pd_vtd_vmp = df[df["ARMCD"].str.contains('VD') | df["ARMCD"].str.contains('VMP')| df["ARMCD"].str.contains('VTD')| df['ARMCD'].str.contains('POMDEX') | df['ARMCD'].str.contains('PMDEXPA')]
    #kd组：根据ARMCD列筛选出受试者，筛选出字符串中包含KRD或者CFZDEX的受试者
    df_KD = df[df['ARMCD'].str.contains('KRD') | df['ARMCD'].str.contains('CFZDEX')]
    #other组：根据ARMCD列筛选出受试者，筛选出字符串中包含VTD或者VMP或者VD的受试者
    df_other= df[df['ARMCD'].str.contains('VTD') | df['ARMCD'].str.contains('VMP')| df['ARMCD'].str.contains('VD')]
    #上述三组与浓度数据分别取交集，统计患者数量与给药分组分布
    df_pd_conc = pd.merge(df_pd, df_conc, on='USUBJID', how='inner')
    df_pd_conc_unique = df_pd_conc.drop_duplicates(subset=['USUBJID','ARMCD'])
    n_subj_pd=df_pd_conc_unique['USUBJID'].nunique()
    print(f"PD患者数量: {n_subj_pd}")
    print(f"PD给药分组:  {df_pd_conc_unique['ARMCD'].value_counts()}")
    df_KD_conc = pd.merge(df_KD, df_conc, on='USUBJID', how='inner')
    df_KD_conc_unique = df_KD_conc.drop_duplicates(subset=['USUBJID','ARMCD'])
    n_subj_kd=df_KD_conc_unique['USUBJID'].nunique()
    print(f"KD患者数量: {n_subj_kd}")
    print(f"KD给药分组:  {df_KD_conc_unique['ARMCD'].value_counts()}")
    df_other_conc = pd.merge(df_other, df_conc, on='USUBJID', how='inner')
    df_other_conc_unique = df_other_conc.drop_duplicates(subset=['USUBJID','ARMCD'])
    n_subj_other=df_other_conc_unique['USUBJID'].nunique()
    print(f"Other患者数量: {n_subj_other}")
    print(f"Other给药分组:  {df_other_conc_unique['ARMCD'].value_counts()}")
    # for col in ['MG', 'MCPROT_S', 'IGA', 'IGG', 'IGM', 'KLCFR_S', 'KLCLLCFR_S', 'IGALEBMCC', 'IGGLE_BMCC', 'KLCFRLE_BMCC', 'LLCFRLE_BMCC']:
    #     plt.figure(figsize=(8, 8))
    #     # sns.kdeplot(df[col].values, shade=True, label='real data', color='g')
    #     #加一个柱状图
    #     sns.histplot(df[col].values, bins=20, alpha=0.5, color='b')
    #     plt.title(col)
    #     plt.xlabel(col)
    #     plt.legend()
    #     plt.savefig(os.path.join(script_dir, "feature_data", "distribution_" + col + ".png"))
    #     plt.cla()
    print(f"筛选后数据形状: {df.shape}")
    print(f"筛选后受试者数量: {df['USUBJID'].nunique()}")
    df["Myeloma_Type"] = df.apply(classify_myeloma, axis=1)
    df.to_csv(os.path.join(script_dir, "feature_data", "dara_feature_data_103.csv"), index=False)
    print(f"Myeloma_Type分布: {df['Myeloma_Type'].value_counts()}")
    
    df_KD_conc_unique["Myeloma_Type"] = df_KD_conc_unique.apply(classify_myeloma, axis=1)
    print(f"KD 组 Myeloma_Type分布: {df_KD_conc_unique['Myeloma_Type'].value_counts()}")
    
    # for col in ['MG', 'MCPROT_S', 'IGA', 'IGG', 'IGM', 'KLCFR_S', 'KLCLLCFR_S', 'IGALEBMCC', 'IGGLE_BMCC', 'KLCFRLE_BMCC', 'LLCFRLE_BMCC']:
    #     plt.figure(figsize=(8, 8))
    #     # sns.kdeplot(df[col].values, shade=True, label='real data', color='g')
    #     #加一个柱状图
    #     #按照myeloma_type分组
    #     sns.histplot(data=df, x=col, hue='Myeloma_Type', bins=20, alpha=0.5, color='b')
    #     plt.title(col)
    #     plt.xlabel(col)
    #     plt.legend()
    #     plt.savefig(os.path.join(script_dir, "feature_data", "distribution_" + col + "_by_myeloma_type.png"))
    #     plt.cla()
    
    print("\n处理完成！")

