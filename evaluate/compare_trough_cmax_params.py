"""
评估不同trough_loss_coef和cmax_loss_coef参数组合的效果
生成rollout loss对比图和稳定loss平均值对比表
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import re

# 设置matplotlib中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置图表样式
sns.set_style("whitegrid")
sns.set_palette("husl")


def extract_params_from_dirname(dirname):
    """
    从目录名中提取cmax和trough参数
    例如: RNN_linear-model_size=M-log_id=1027_leaveone_finetune_log_linearrnn_cmax2_trough3
    返回: (2, 3)
    """
    cmax_match = re.search(r'cmax(\d+)', dirname)
    trough_match = re.search(r'trough(\d+)', dirname)
    
    if cmax_match and trough_match:
        cmax = int(cmax_match.group(1))
        trough = int(trough_match.group(1))
        return cmax, trough
    return None, None


def load_training_progress(log_dir):
    """
    读取训练进度CSV文件
    """
    csv_path = os.path.join(log_dir, 'record', 'model_training_progress.csv')
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            return df
        except Exception as e:
            print(f"Error reading {csv_path}: {e}")
            return None
    return None


def collect_all_experiments(base_dir, pattern_prefix='1027_leaveone_finetune_log_linearrnn'):
    """
    收集所有符合条件的实验数据
    """
    experiments = []
    
    if not os.path.exists(base_dir):
        print(f"Directory {base_dir} does not exist!")
        return experiments
    
    # 遍历所有子目录
    for dirname in os.listdir(base_dir):
        if pattern_prefix in dirname:
            cmax, trough = extract_params_from_dirname(dirname)
            
            if cmax is not None and trough is not None:
                log_dir = os.path.join(base_dir, dirname)
                df = load_training_progress(log_dir)
                
                if df is not None and 'rollout_loss' in df.columns:
                    experiments.append({
                        'cmax': cmax,
                        'trough': trough,
                        'dirname': dirname,
                        'data': df
                    })
                    print(f"Loaded: cmax={cmax}, trough={trough}, epochs={len(df)}")
    
    return experiments


def plot_rollout_loss_curves(experiments, output_dir='evaluate/param_comparison'):
    """
    绘制所有实验的rollout loss曲线
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 绘制所有曲线在一张图上
    plt.figure(figsize=(14, 8))
    
    for exp in experiments:
        df = exp['data']
        label = f"cmax={exp['cmax']}, trough={exp['trough']}"
        plt.plot(df['epoch'], df['rollout_loss'], label=label, alpha=0.7, linewidth=2)
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Rollout Loss', fontsize=12)
    plt.title('Rollout Loss Comparison: Different cmax_loss_coef & trough_loss_coef', fontsize=14)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'all_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir}/all_curves.png")
    
    # 2. 按trough分组，绘制不同cmax的对比
    trough_values = sorted(set(exp['trough'] for exp in experiments))
    
    n_plots = len(trough_values)
    n_cols = 3
    n_rows = (n_plots + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5*n_rows))
    if n_plots == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for idx, trough in enumerate(trough_values):
        ax = axes[idx]
        trough_exps = [exp for exp in experiments if exp['trough'] == trough]
        
        for exp in sorted(trough_exps, key=lambda x: x['cmax']):
            df = exp['data']
            ax.plot(df['epoch'], df['rollout_loss'], 
                   label=f"cmax={exp['cmax']}", alpha=0.8, linewidth=2)
        
        ax.set_xlabel('Epoch', fontsize=10)
        ax.set_ylabel('Rollout Loss', fontsize=10)
        ax.set_title(f'trough_loss_coef = {trough}', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    
    # 隐藏多余的子图
    for idx in range(n_plots, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'curves_by_trough.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir}/curves_by_trough.png")
    
    # 3. 按cmax分组，绘制不同trough的对比
    cmax_values = sorted(set(exp['cmax'] for exp in experiments))
    
    n_plots = len(cmax_values)
    n_rows = (n_plots + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5*n_rows))
    if n_plots == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for idx, cmax in enumerate(cmax_values):
        ax = axes[idx]
        cmax_exps = [exp for exp in experiments if exp['cmax'] == cmax]
        
        for exp in sorted(cmax_exps, key=lambda x: x['trough']):
            df = exp['data']
            ax.plot(df['epoch'], df['rollout_loss'], 
                   label=f"trough={exp['trough']}", alpha=0.8, linewidth=2)
        
        ax.set_xlabel('Epoch', fontsize=10)
        ax.set_ylabel('Rollout Loss', fontsize=10)
        ax.set_title(f'cmax_loss_coef = {cmax}', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    
    # 隐藏多余的子图
    for idx in range(n_plots, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'curves_by_cmax.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir}/curves_by_cmax.png")


def calculate_stable_loss_stats(experiments, stable_window=10):
    """
    计算稳定期（最后N个epoch）的rollout loss统计信息
    """
    results = []
    
    for exp in experiments:
        df = exp['data']
        
        # 去除NaN值
        valid_losses = df['rollout_loss'].dropna()
        
        if len(valid_losses) > 0:
            # 最后N个epoch的loss
            stable_losses = valid_losses.iloc[-stable_window:] if len(valid_losses) >= stable_window else valid_losses
            
            results.append({
                'cmax_loss_coef': exp['cmax'],
                'trough_loss_coef': exp['trough'],
                'total_epochs': len(df),
                'final_loss': valid_losses.iloc[-1] if len(valid_losses) > 0 else np.nan,
                f'avg_last_{stable_window}_epochs': stable_losses.mean(),
                f'std_last_{stable_window}_epochs': stable_losses.std(),
                f'min_last_{stable_window}_epochs': stable_losses.min(),
                f'max_last_{stable_window}_epochs': stable_losses.max(),
                'best_loss_overall': valid_losses.min(),
                'best_loss_epoch': valid_losses.idxmin() if len(valid_losses) > 0 else np.nan,
            })
    
    return pd.DataFrame(results)


def create_heatmap(experiments, output_dir='evaluate/param_comparison', stable_window=10):
    """
    创建热力图展示不同参数组合的平均稳定loss
    """
    # 准备数据
    data_dict = {}
    for exp in experiments:
        df = exp['data']
        valid_losses = df['rollout_loss'].dropna()
        
        if len(valid_losses) > 0:
            stable_losses = valid_losses.iloc[-stable_window:] if len(valid_losses) >= stable_window else valid_losses
            avg_loss = stable_losses.mean()
            
            cmax, trough = exp['cmax'], exp['trough']
            if cmax not in data_dict:
                data_dict[cmax] = {}
            data_dict[cmax][trough] = avg_loss
    
    # 转换为DataFrame
    cmax_values = sorted(data_dict.keys())
    trough_values = sorted(set(t for cmax_data in data_dict.values() for t in cmax_data.keys()))
    
    heatmap_data = np.zeros((len(cmax_values), len(trough_values)))
    
    for i, cmax in enumerate(cmax_values):
        for j, trough in enumerate(trough_values):
            heatmap_data[i, j] = data_dict[cmax].get(trough, np.nan)
    
    # 绘制热力图
    plt.figure(figsize=(12, 8))
    
    im = plt.imshow(heatmap_data, cmap='RdYlGn_r', aspect='auto', interpolation='nearest')
    
    # 设置坐标轴
    plt.xticks(range(len(trough_values)), [f'{t}' for t in trough_values])
    plt.yticks(range(len(cmax_values)), [f'{c}' for c in cmax_values])
    plt.xlabel('trough_loss_coef', fontsize=12)
    plt.ylabel('cmax_loss_coef', fontsize=12)
    plt.title(f'Average Rollout Loss (Last {stable_window} Epochs)\nLower is Better', fontsize=14)
    
    # 添加颜色条
    cbar = plt.colorbar(im)
    cbar.set_label('Rollout Loss', fontsize=11)
    
    # 在每个格子中显示数值
    for i in range(len(cmax_values)):
        for j in range(len(trough_values)):
            value = heatmap_data[i, j]
            if not np.isnan(value):
                color = 'white' if value > np.nanmean(heatmap_data) else 'black'
                plt.text(j, i, f'{value:.4f}', ha='center', va='center', 
                        color=color, fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'heatmap_avg_loss.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir}/heatmap_avg_loss.png")


def main():
    # 配置
    base_dir = 'log/finetune'
    output_dir = 'evaluate/param_comparison'
    stable_window = 10  # 计算最后N个epoch的平均值
    
    print("="*70)
    print("Comparing trough_loss_coef and cmax_loss_coef parameters")
    print("="*70)
    
    # 收集所有实验数据
    print("\nCollecting experiments...")
    experiments = collect_all_experiments(base_dir)
    
    if not experiments:
        print("No experiments found!")
        return
    
    print(f"\nFound {len(experiments)} experiments")
    
    # 绘制rollout loss曲线
    print("\nGenerating rollout loss curves...")
    plot_rollout_loss_curves(experiments, output_dir)
    
    # 计算稳定loss统计信息
    print("\nCalculating stable loss statistics...")
    stats_df = calculate_stable_loss_stats(experiments, stable_window)
    
    # 按平均loss排序
    stats_df = stats_df.sort_values(f'avg_last_{stable_window}_epochs')
    
    # 保存统计表
    os.makedirs(output_dir, exist_ok=True)
    stats_df.to_csv(os.path.join(output_dir, 'stable_loss_comparison.csv'), index=False)
    print(f"Saved: {output_dir}/stable_loss_comparison.csv")
    
    # 创建热力图
    print("\nGenerating heatmap...")
    create_heatmap(experiments, output_dir, stable_window)
    
    # 打印前10个最佳参数组合
    print("\n" + "="*70)
    print(f"Top 10 Best Parameter Combinations (by avg last {stable_window} epochs):")
    print("="*70)
    print(stats_df.head(10)[['cmax_loss_coef', 'trough_loss_coef', 
                             f'avg_last_{stable_window}_epochs', 'final_loss', 'best_loss_overall']].to_string(index=False))
    
    # 打印完整统计信息到文本文件
    with open(os.path.join(output_dir, 'summary.txt'), 'w') as f:
        f.write("="*70 + "\n")
        f.write("Parameter Comparison Summary\n")
        f.write("="*70 + "\n\n")
        f.write(f"Total experiments: {len(experiments)}\n")
        f.write(f"Stable window: last {stable_window} epochs\n\n")
        
        f.write("="*70 + "\n")
        f.write(f"Top 10 Best Parameter Combinations (by avg last {stable_window} epochs):\n")
        f.write("="*70 + "\n")
        f.write(stats_df.head(10).to_string(index=False))
        f.write("\n\n")
        
        f.write("="*70 + "\n")
        f.write("Full Statistics:\n")
        f.write("="*70 + "\n")
        f.write(stats_df.to_string(index=False))
    
    print(f"\nSaved: {output_dir}/summary.txt")
    
    print("\n" + "="*70)
    print("Evaluation complete!")
    print(f"Results saved to: {output_dir}/")
    print("="*70)


if __name__ == '__main__':
    main()


