"""
将 dara 的 pc_feature.csv 拆分为 pc_data.csv 和 feature_data.csv
参照 ibru 的数据结构

pc_data: 包含 PK 相关列（ID, TIME, DV, AMT, MDV, CMT, RATE, EVID）
feature_data: 包含协变量特征，保留 TIME（因为 feature_data 是时序的）
"""

import pandas as pd
import os
from pathlib import Path

def split_pc_feature(input_file: str, 
                     output_pc_file: str = None,
                     output_feature_file: str = None):
    """
    将 pc_feature.csv 拆分为 pc_data.csv 和 feature_data.csv
    
    参数:
        input_file: 输入的 pc_feature.csv 文件路径
        output_pc_file: 输出的 pc_data.csv 文件路径（默认：同目录下）
        output_feature_file: 输出的 feature_data.csv 文件路径（默认：同目录下）
    """
    # 读取数据
    print(f"读取文件: {input_file}")
    df = pd.read_csv(input_file)
    
    print(f"总行数: {len(df)}")
    print(f"总列数: {len(df.columns)}")
    
    # 定义 PK 相关列（必须包含的列）
    pk_columns = ["ID", "TIME", "DV", "AMT", "MDV", "CMT", "RATE", "EVID"]
    
    # 检查哪些 PK 列存在
    existing_pk_columns = [col for col in pk_columns if col in df.columns]
    missing_pk_columns = [col for col in pk_columns if col not in df.columns]
    
    if missing_pk_columns:
        print(f"警告: 以下 PK 列不存在: {missing_pk_columns}")
        print(f"将使用现有列: {existing_pk_columns}")
    
    # 定义所有列
    all_columns = df.columns.tolist()
    
    # PK 列：只保留实际存在的
    pc_columns = [col for col in existing_pk_columns]
    
    # 特征列：除了 PK 列之外的所有列
    # 但保留 TIME 和 ID（因为 feature_data 是时序的）
    feature_columns = [col for col in all_columns if col not in existing_pk_columns]
    
    # 如果 feature_columns 中没有 TIME 和 ID，需要添加（从 PK 列中获取）
    if "TIME" not in feature_columns and "TIME" in df.columns:
        feature_columns.insert(0, "TIME")
    if "ID" not in feature_columns and "ID" in df.columns:
        feature_columns.insert(0, "ID")
    
    print(f"\nPK 列 ({len(pc_columns)} 个):")
    print(pc_columns)
    
    print(f"\n特征列 ({len(feature_columns)} 个):")
    print(feature_columns[:10], "..." if len(feature_columns) > 10 else "")
    
    # 提取数据
    pc_data = df[pc_columns].copy()
    feature_data = df[feature_columns].copy()
    
    # 设置输出路径
    if output_pc_file is None:
        output_pc_file = str(Path(input_file).parent / "pc_data.csv")
    if output_feature_file is None:
        output_feature_file = str(Path(input_file).parent / "feature_data.csv")
    
    # 保存文件
    print(f"\n保存 pc_data 到: {output_pc_file}")
    pc_data.to_csv(output_pc_file, index=False)
    print(f"  - 行数: {len(pc_data)}")
    print(f"  - 列数: {len(pc_data.columns)}")
    
    print(f"\n保存 feature_data 到: {output_feature_file}")
    feature_data.to_csv(output_feature_file, index=False)
    print(f"  - 行数: {len(feature_data)}")
    print(f"  - 列数: {len(feature_data.columns)}")
    
    # 统计信息
    unique_ids = pc_data['ID'].nunique() if 'ID' in pc_data.columns else 0
    print(f"\n✓ 拆分完成!")
    print(f"  - 唯一 ID 数量: {unique_ids}")
    print(f"  - pc_data: {output_pc_file}")
    print(f"  - feature_data: {output_feature_file}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="将 pc_feature.csv 拆分为 pc_data.csv 和 feature_data.csv")
    parser.add_argument("--input", type=str, 
                       default="data/dara/poppk_data/pc_feature.csv",
                       help="输入的 pc_feature.csv 文件路径")
    parser.add_argument("--output-pc", type=str, default=None,
                       help="输出的 pc_data.csv 文件路径（默认：与输入同目录）")
    parser.add_argument("--output-feature", type=str, default=None,
                       help="输出的 feature_data.csv 文件路径（默认：与输入同目录）")
    
    args = parser.parse_args()
    
    split_pc_feature(args.input, args.output_pc, args.output_feature)

