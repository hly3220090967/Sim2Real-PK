"""
Figure 4D: Extract Population and HighDim encoder representations with AUC0-∞
1. Calculate AUC0-∞ from predict_ven_p in result CSV
2. Extract population and highdim embeddings using model
3. Output two CSV files: one for population embed + AUC, one for highdim embed + AUC

Usage:
    python plot/Figure4D.py
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dynamics import WORLD_MODEL
from data.dataset import load_data


def calculate_auc0_inf(time, conc):
    """
    计算AUC0-∞（从0到无穷的曲线下面积）
    使用梯形法计算到最后一个时间点，然后外推到无穷
    
    Args:
        time: 时间数组
        conc: 浓度数组（predict_ven_p）
        
    Returns:
        float: AUC0-∞值
    """
    if len(time) < 2:
        return np.nan
    
    # 确保时间排序
    sorted_indices = np.argsort(time)
    time_sorted = time[sorted_indices]
    conc_sorted = conc[sorted_indices]
    
    # 移除NaN值
    valid_mask = ~(np.isnan(time_sorted) | np.isnan(conc_sorted))
    time_sorted = time_sorted[valid_mask]
    conc_sorted = conc_sorted[valid_mask]
    
    if len(time_sorted) < 2:
        return np.nan
    
    # 计算AUC0-tlast（梯形法）
    auc_0_tlast = np.trapezoid(conc_sorted, time_sorted)
    
    # 外推到无穷：使用最后两个点的斜率
    # AUC_tlast-∞ = Clast / kel，其中 kel = -slope
    if len(time_sorted) >= 2:
        # 使用最后两个点计算消除速率常数
        t_last = time_sorted[-1]
        t_prev = time_sorted[-2]
        c_last = conc_sorted[-1]
        c_prev = conc_sorted[-2]
        
        # 计算斜率（对数线性回归更准确，但这里简化处理）
        if t_last > t_prev and c_last > 0 and c_prev > 0:
            # 使用对数线性回归计算kel
            log_c_last = np.log(c_last)
            log_c_prev = np.log(c_prev)
            kel = -(log_c_last - log_c_prev) / (t_last - t_prev)
            
            if kel > 0:
                auc_tlast_inf = c_last / kel
            else:
                # 如果kel <= 0，说明浓度没有下降，使用简单的线性外推
                auc_tlast_inf = c_last * (t_last - t_prev)  # 假设保持最后浓度
        else:
            auc_tlast_inf = 0
    else:
        auc_tlast_inf = 0
    
    auc_0_inf = auc_0_tlast + auc_tlast_inf
    return auc_0_inf


def calculate_steady_state_trough(time, conc, dose):
    """
    计算稳态谷浓度（近似Cmin,ss）
    这里简单取该ID全程预测浓度中dose不为0时的最大值作为最大谷浓度，然后取该ID全程预测浓度中dose不为0时的最小值作为最小谷浓度
    计算id_min_trough_time_dict
    """
    if len(conc) == 0:
        return np.nan
    min_trough_time = np.nan
    conc = np.asarray(conc)
    time = np.asarray(time)
    # 只考虑time大于35的时候大于0且非NaN的浓度
    valid_mask = (~np.isnan(conc)) & (conc > 0) & (dose != 0) & (time > 35)
    conc_valid = conc[valid_mask]
    time_valid = time[valid_mask]
    if conc_valid.size == 0:
        return np.nan, np.nan, np.nan
    max_trough = float(conc_valid.max())
    min_trough = float(conc_valid.min())
    #第一个大于236的谷浓度对应的时间
    min_trough_time = float(time_valid[np.argmin(conc_valid > 236)])
    # print(f"min_trough_time: {min_trough_time}")
    return max_trough, min_trough, min_trough_time


def extract_auc0_inf_from_result(result_csv_path):
    """
    从result CSV中提取每个ID的AUC0-∞值
    
    Args:
        result_csv_path: result CSV文件路径
        
    Returns:
        tuple:
            id_auc_dict: {ID: auc0_inf_value}
            id_trough_dict: {ID: steady_state_trough_value}            
            id_min_trough_time_dict: {ID: first_reach_min_trough_time}
    """
    print(f"Reading result CSV from {result_csv_path}...")
    df = pd.read_csv(result_csv_path)
    
    print(f"Result CSV shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # 检查必要的列
    required_cols = ['ID', 'time', 'predict_ven_p', 'dose']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    id_auc_dict = {}
    id_max_trough_dict = {}
    id_min_trough_dict = {}
    id_min_trough_time_dict = {}
    print("Calculating AUC0-∞ and steady-state trough for each ID...")
    for patient_id in tqdm(df['ID'].unique()):
        patient_df = df[df['ID'] == patient_id].copy()
        patient_df = patient_df.sort_values('time')
        
        time_values = patient_df['time'].values
        predict_values = patient_df['predict_ven_p'].values
        dose_values = patient_df['dose'].values
        
        # 计算AUC0-∞
        auc0_inf = calculate_auc0_inf(time_values, predict_values)
        id_auc_dict[float(patient_id)] = auc0_inf
        
        # 计算稳态谷浓度（Cmin,ss近似）
        max_trough, min_trough, min_trough_time = calculate_steady_state_trough(time_values, predict_values, dose_values)
        id_max_trough_dict[float(patient_id)] = max_trough
        id_min_trough_dict[float(patient_id)] = min_trough
        id_min_trough_time_dict[float(patient_id)] = min_trough_time
    print(f"Calculated AUC0-∞ and trough for {len(id_auc_dict)} patients")
    return id_auc_dict, id_max_trough_dict, id_min_trough_dict, id_min_trough_time_dict


def extract_embeddings(model, data_path, normalizer_path=None, 
                       base_pop_dim=4, device='cuda'):
    """
    提取每个ID的Population和HighDim encoder表征
    
    Args:
        model: 训练好的模型
        data_path: 数据文件路径（用于获取population特征）
        normalizer_path: 归一化器路径
        base_pop_dim: 基础population维度
        device: 设备
        
    Returns:
        tuple: (id_pop_embeds_dict, id_highdim_embeds_dict)
            - id_pop_embeds_dict: {ID: population_embed} 字典
            - id_highdim_embeds_dict: {ID: highdim_embed} 字典
    """
    # 首先从原始CSV中读取ID信息
    df_original = pd.read_csv(data_path)
    unique_ids = df_original['ID'].unique()
    id_to_episode_idx = {float(id_val): idx for idx, id_val in enumerate(unique_ids)}
    
    # 加载数据集
    dataset = load_data(
        data_path,
        seq_len=-1,
        mode='ven',
        device='cpu',
        normalizer_path=normalizer_path,
        use_full_episodes=True
    )
    
    model.eval()
    id_pop_embeds = {}
    id_highdim_embeds = {}
    
    print(f"Extracting embeddings for {len(dataset.episodes)} patients...")
    
    with torch.no_grad():
        for episode_idx, episode in enumerate(tqdm(dataset.episodes)):
            # 获取对应的ID
            if episode_idx < len(unique_ids):
                patient_id = float(unique_ids[episode_idx])
            else:
                continue
            
            # 获取population特征
            pop = episode['population']  # (T, pop_dim)
            
            # 分离base population和highdim特征
            if pop.shape[1] > base_pop_dim:
                base_pop = pop[:, :base_pop_dim]  # (T, base_pop_dim)
                highdim_feats = pop[:, base_pop_dim:]  # (T, high_dim_size)
                
                # 使用第一个时间步的特征
                base_pop_feat = base_pop[0:1]  # (1, base_pop_dim)
                highdim_feat = highdim_feats[0:1]  # (1, high_dim_size)
            else:
                # 只有基础特征
                base_pop_feat = pop[0:1]  # (1, pop_dim)
                highdim_feat = None
            
            # 转换为tensor并添加batch维度
            base_pop_tensor = torch.FloatTensor(base_pop_feat).unsqueeze(0).to(device)  # (1, 1, base_pop_dim)
            
            # 通过PopulationEncoder编码
            if model.PopulationEncoder is not None:
                pop_embed = model.PopulationEncoder(base_pop_tensor)  # (1, 1, embed_dim)
                # 取第一个时间步，去掉batch维度
                pop_representation = pop_embed[0, 0, :].cpu().numpy()  # (embed_dim,)
                id_pop_embeds[patient_id] = pop_representation
            else:
                print("Warning: PopulationEncoder is None. Skipping.")
                continue
            
            # 通过HighDimEncoder编码（如果有）
            if highdim_feat is not None and model.HighDimEncoder is not None:
                highdim_tensor = torch.FloatTensor(highdim_feat).unsqueeze(0).to(device)  # (1, 1, high_dim_size)
                highdim_embed = model.HighDimEncoder(highdim_tensor)  # (1, 1, embed_dim)
                # 取第一个时间步，去掉batch维度
                highdim_representation = highdim_embed[0, 0, :].cpu().numpy()  # (embed_dim,)
                id_highdim_embeds[patient_id] = highdim_representation
    
    print(f"Extracted population embeddings for {len(id_pop_embeds)} patients")
    print(f"Extracted highdim embeddings for {len(id_highdim_embeds)} patients")
    return id_pop_embeds, id_highdim_embeds


def load_model_and_config(model_dir, model_epoch=0, device='cuda'):
    """加载模型和配置"""
    # 加载超参数
    hyper_param_path = os.path.join(model_dir, 'record', 'hyper_param.json')
    if not os.path.exists(hyper_param_path):
        raise FileNotFoundError(f"Hyper parameter file not found: {hyper_param_path}")
    
    with open(hyper_param_path, 'r') as f:
        config = json.load(f)
    
    # 创建args对象
    class Args:
        pass
    args = Args()
    for k, v in config.items():
        setattr(args, k, v)
    args.device = device
    
    # 初始化模型
    model_type = config.get('model_type', 'RNN-residue')
    if f"{model_type}_{config.get('task', 'finetune')}" in WORLD_MODEL:
        world_model_class = WORLD_MODEL[f"{model_type}_{config.get('task', 'finetune')}"]
    elif model_type in WORLD_MODEL:
        world_model_class = WORLD_MODEL[model_type]
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    model = world_model_class(args)
    
    # 加载模型权重
    model_dir_model = os.path.join(model_dir, 'model')
    if os.path.exists(model_dir_model):
        model_file = f'models_{model_epoch}.pth'
        model_path = os.path.join(model_dir_model, model_file)
        if os.path.exists(model_path):
            print(f"Loading model from {model_path}")
            model.load_model(model_path)
        else:
            raise FileNotFoundError(f"Model file {model_path} not found.")
    else:
        raise FileNotFoundError(f"Model directory {model_dir_model} not found.")
    
    return model, args


def main():
    # 配置参数
    model_dir = "log/finetune/RNN-residue-model_size=M-log_id=0130_dara_save_model_4"
    model_epoch = 300
    result_csv_path = "log/rollout/RNN-residue-model_size=M-log_id=0129_highdim_heatmap_test/result/predicted.csv"
    # 使用模拟数据作为输入（从get_valid.py生成的数据）
    data_path = "data/dara/simulated_data/rollout_simulation_random_sample.csv"
    output_dir = "plot/figure4"
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("="*60)
    print("Extract Population and HighDim Encoder Representations with AUC0-∞")
    print("="*60)
    
    # 1. 从result CSV计算AUC0-∞和稳态谷浓度
    print("\n1. Calculating AUC0-∞ and steady-state trough from result CSV...")
    id_auc_dict, id_max_trough_dict, id_min_trough_dict, id_min_trough_time_dict = extract_auc0_inf_from_result(result_csv_path)
    
    # 2. 加载模型
    print("\n2. Loading model...")
    model, config = load_model_and_config(model_dir, model_epoch, device)
    base_pop_dim = getattr(config, 'base_pop_dim', 4)
    
    # 3. 提取embeddings
    print("\n3. Extracting embeddings...")
    normalizer_path = os.path.join(model_dir, "model", "normalizer.pkl")
    if not os.path.exists(normalizer_path):
        normalizer_path = getattr(config, 'normalizer_path', None)
    
    id_pop_embeds, id_highdim_embeds = extract_embeddings(
        model, data_path, normalizer_path, base_pop_dim, device
    )
    
    # 4. 匹配ID并创建输出表格
    print("\n4. Creating output tables...")
    
    # 找到同时有AUC、population embed和highdim embed的ID
    common_ids = set(id_auc_dict.keys()) & set(id_pop_embeds.keys()) & set(id_highdim_embeds.keys())
    print(f"Matched {len(common_ids)} patients with AUC, population embed, and highdim embed")
    
    if len(common_ids) == 0:
        raise ValueError("No matched patients found!")
    
    # 创建Population embed表格
    pop_representations = []
    pop_auc_values = []
    pop_max_trough_values = []
    pop_min_trough_values = []
    pop_matched_ids = []
    
    for patient_id in common_ids:
        pop_representations.append(id_pop_embeds[patient_id])
        pop_auc_values.append(id_auc_dict[patient_id])
        pop_max_trough_values.append(id_max_trough_dict[patient_id])
        pop_min_trough_values.append(id_min_trough_dict[patient_id])
        pop_matched_ids.append(patient_id)
    
    pop_representations = np.array(pop_representations)
    pop_auc_values = np.array(pop_auc_values)
    pop_max_trough_values = np.array(pop_max_trough_values)
    pop_min_trough_values = np.array(pop_min_trough_values)
    
    n_pop_features = pop_representations.shape[1]
    pop_feature_columns = [f"Dim_{i+1}" for i in range(n_pop_features)]
    
    pop_result_df = pd.DataFrame(
        pop_representations,
        index=pop_matched_ids,
        columns=pop_feature_columns
    )
    pop_result_df['AUC0_inf'] = pop_auc_values
    pop_result_df['Cmax_ss'] = pop_max_trough_values
    pop_result_df['Cmin_ss'] = pop_min_trough_values
    pop_result_df = pop_result_df.reset_index()
    pop_result_df.rename(columns={'index': 'ID'}, inplace=True)
    pop_result_df = pop_result_df.sort_values('AUC0_inf', ascending=False).reset_index(drop=True)
    
    # 创建HighDim embed表格
    highdim_representations = []
    highdim_auc_values = []
    highdim_max_trough_values = []
    highdim_min_trough_values = []
    highdim_matched_ids = []
    
    for patient_id in common_ids:
        highdim_representations.append(id_highdim_embeds[patient_id])
        highdim_auc_values.append(id_auc_dict[patient_id])
        highdim_max_trough_values.append(id_max_trough_dict[patient_id])
        highdim_min_trough_values.append(id_min_trough_dict[patient_id])
        highdim_matched_ids.append(patient_id)
    
    highdim_representations = np.array(highdim_representations)
    highdim_auc_values = np.array(highdim_auc_values)
    highdim_max_trough_values = np.array(highdim_max_trough_values)
    highdim_min_trough_values = np.array(highdim_min_trough_values)
    
    n_highdim_features = highdim_representations.shape[1]
    highdim_feature_columns = [f"Dim_{i+1}" for i in range(n_highdim_features)]
    
    highdim_result_df = pd.DataFrame(
        highdim_representations,
        index=highdim_matched_ids,
        columns=highdim_feature_columns
    )
    highdim_result_df['AUC0_inf'] = highdim_auc_values
    highdim_result_df['Cmax_ss'] = highdim_max_trough_values
    highdim_result_df['Cmin_ss'] = highdim_min_trough_values
    highdim_result_df = highdim_result_df.reset_index()
    highdim_result_df.rename(columns={'index': 'ID'}, inplace=True)
    highdim_result_df = highdim_result_df.sort_values('AUC0_inf', ascending=False).reset_index(drop=True)
    
    # 合并Population和HighDim表格（同时匹配ID、AUC和Cmin_ss以保证一致）
    merge_df = pd.merge(
        pop_result_df,
        highdim_result_df,
        on=["ID", "AUC0_inf", "Cmax_ss", "Cmin_ss"],
        how="left"
    )
    # 5. 保存CSV文件
    print("\n5. Saving output files...")
    os.makedirs(output_dir, exist_ok=True)
    
    pop_output_path = os.path.join(output_dir, "Figure4D_population_embed.csv")
    highdim_output_path = os.path.join(output_dir, "Figure4D_highdim_embed.csv")
    merge_output_path = os.path.join(output_dir, "Figure4D_merge_embed.csv")
    pop_result_df.to_csv(pop_output_path, index=False)
    highdim_result_df.to_csv(highdim_output_path, index=False)
    merge_df.to_csv(merge_output_path, index=False)
    print(f"\nSaved population embed table to {pop_output_path}")
    print(f"  Shape: {pop_result_df.shape}")
    print(f"  AUC0-∞ range: [{pop_auc_values.min():.4f}, {pop_auc_values.max():.4f}]")
    
    print(f"\nSaved highdim embed table to {highdim_output_path}")
    print(f"  Shape: {highdim_result_df.shape}")
    print(f"  AUC0-∞ range: [{highdim_auc_values.min():.4f}, {highdim_auc_values.max():.4f}]")
    
    print("\n" + "="*60)
    print("Extraction Complete!")
    print("="*60)


if __name__ == '__main__':
    main()
