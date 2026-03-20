import os
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

def feature_distribution(args, epoch, axis=0):
    input_dataframes = [pd.read_csv(os.path.join(args.data_dir, 'datasets', dataset_name), index_col=None).dropna(axis=1, how='all') for dataset_name in args.datasets]
    generated_data = pd.read_csv(os.path.join(args.log_path, 'ddpm_generate_tmp.csv'), index_col=None).dropna(axis=1, how='all')
    filled_data = pd.read_csv(os.path.join(args.log_path, 'ddpm_filled.csv'), index_col=None).dropna(axis=1, how='all')
    
    if axis == 0:
        features = sorted(generated_data.columns.tolist())
        
        # 每列有所有数据集，共属性数列
        fig, axes = plt.subplots(nrows=len(features), ncols=len(args.datasets)+2, figsize=(6*len(args.datasets)+1, min((len(features)) * 6, 2**16)))

        # 设置整体标题
        fig.suptitle("Feature distributions for datasets: " + ', '.join(args.datasets))
        
        # 分表作图
        if len(features) > 1:
            for idx, feature in enumerate(features):
                axes[idx, 0].set_ylabel(feature) # 设置列属性名
                
                for dataset_id, dataset_name in enumerate(args.datasets):
                    tmp_df = input_dataframes[dataset_id]
                    axes[idx, dataset_id].set_title(dataset_name.replace('.csv', ''))
                    if feature in tmp_df.columns:
                        axes[idx, dataset_id].hist(tmp_df[feature], bins=20, alpha=0.5, color='blue')

                axes[idx, len(args.datasets)].hist(generated_data[feature], bins=20, alpha=0.5, color='green')
                axes[idx, len(args.datasets)].set_title("Generated")
                axes[idx, len(args.datasets)+1].hist(filled_data[feature], bins=20, alpha=0.5, color='red')
                axes[idx, len(args.datasets)+1].set_title("Filled")
        else: # 考虑仅有单个属性的情况
            feature = features[0]
            axes[0].set_ylabel(feature) 
            
            for dataset_id, dataset_name in enumerate(args.datasets):
                tmp_df = input_dataframes[dataset_id]
                axes[dataset_id].set_title(dataset_name.replace('.csv', ''))
                if feature in tmp_df.columns:
                    axes[dataset_id].hist(tmp_df[feature], bins=20, alpha=0.5, color='blue')

            axes[len(args.datasets)].hist(generated_data[feature], bins=20, alpha=0.5, color='green')
            axes[len(args.datasets)].set_title("Generated")
            axes[len(args.datasets)+1].hist(filled_data[feature], bins=20, alpha=0.5, color='red')
            axes[len(args.datasets)+1].set_title("Filled")

        # 保存合并后的图像
        plt.subplots_adjust(top=0.95, hspace=0.3)
        plt.savefig(os.path.join(args.figure_path, f'epoch[{epoch}]-features.png'))
        plt.close()
        
    if axis == 1:
        features = input_dataframes[0].columns
        # 每行有1个属性，共数据集数张图
        start = 0
        for dataset_id, dataset_name in enumerate(args.datasets):
            fig, axes = plt.subplots(nrows=len(features), ncols=2, figsize=(12,6*len(features)))
            
            raw_df = input_dataframes[dataset_id]
            data_len = raw_df.shape[0]
            fill_df = filled_data[start:start+data_len]
            start += data_len

            if len(features) > 1 :
                for idx, feature in enumerate(features):
                    axes[idx, 0].set_title("Raw - " + feature)
                    if feature in raw_df.columns:
                        axes[idx, 0].hist(raw_df[feature], bins=20, alpha=0.5, color='blue')
                        
                    axes[idx, 1].set_title("filled - " + feature)
                    if feature in fill_df.columns:
                        axes[idx, 1].hist(fill_df[feature], bins=20, alpha=0.5, color='red')
            else: # 考虑单个属性
                feature = features[0]
                axes[0].set_title("Raw - " + feature)
                if feature in raw_df.columns:
                    axes[0].hist(raw_df[feature], bins=20, alpha=0.5, color='blue')
                    
                axes[1].set_title("filled - " + feature)
                if feature in fill_df.columns:
                    axes[1].hist(fill_df[feature], bins=20, alpha=0.5, color='red')
        
            # 保存合并后的图像
            plt.subplots_adjust(top=0.95, hspace=0.3)
            name = dataset_name.replace('.csv', '')
            plt.savefig(os.path.join(args.figure_path, f'epoch[{epoch}]-{name}.png'))
            plt.close()
            


def visual_correlation(args, epoch):
    # input_data = pd.read_csv(os.path.join(args.log_path, 'input.csv'), index_col=None)
    input_dataframes = [pd.read_csv(os.path.join(args.data_dir, 'datasets', dataset_name), index_col=None) for dataset_name in args.datasets]
    # input_data.fillna(0, inplace=True)
    input_dataframes = [df.fillna(0) for df in input_dataframes]
    generate_data = pd.read_csv(os.path.join(args.log_path, 'ddpm_generate_tmp.csv'), index_col=None)
    # input_corr = input_data.corr(min_periods=1)
    # generate_corr = generate_data.corr()
    
    fig, axes = plt.subplots(nrows=len(args.datasets), ncols=2, figsize=(20, 10*len(args.datasets)))
    fig.suptitle("Correlations")
    
    for dataset_id, dataset_name in enumerate(args.datasets):
        raw_df = input_dataframes[dataset_id]
        gen_df = generate_data[raw_df.columns]

        raw_corr = raw_df.corr(min_periods=1)
        gen_corr = gen_df.corr(min_periods=1)
        if len(args.datasets) <= 1:
            sns.heatmap(data=raw_corr, ax=axes[0], annot=False, vmin=0, vmax=1)
            axes[0].set_title(dataset_name.replace('.csv', ''))
            sns.heatmap(data=gen_corr, ax=axes[1], annot=False, vmin=0, vmax=1)
            axes[1].set_title("Generated")
        else:
            sns.heatmap(data=raw_corr, ax=axes[dataset_id, 0], annot=False, vmin=0, vmax=1)
            axes[dataset_id, 0].set_title(dataset_name.replace('.csv', ''))
            sns.heatmap(data=gen_corr, ax=axes[dataset_id, 1], annot=False, vmin=0, vmax=1)
            axes[dataset_id, 1].set_title("Generated")
    
    plt.savefig(os.path.join(args.figure_path, f'epoch[{epoch}]-correlations.png'))
    plt.close()

import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
def plot_heatmaps(raw, filled, names=['Raw', 'Filled'], path=''):
    raw_df = raw
    gen_df = filled

    raw_corr = raw_df.corr(min_periods=1)
    gen_corr = gen_df.corr(min_periods=1)
    
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(20, 10))
    fig.suptitle("Correlations")
    
    sns.heatmap(data=raw_corr, ax=axes[0], annot=False, vmin=0, vmax=1)
    axes[0].set_title(names[0])
    sns.heatmap(data=gen_corr, ax=axes[1], annot=False, vmin=0, vmax=1)
    axes[1].set_title(names[1])

    plt.savefig(path)
    plt.close()

def plot_distributions(raw : pd.DataFrame, filled : pd.DataFrame, names=['Raw', 'Filled'], path=''):
    features = sorted(raw.columns.tolist())
    fig, axes = plt.subplots(nrows=len(features), ncols=2, figsize=(12, 6*len(features)))
    if len(features) > 1:
        for idx, feature in enumerate(features):
            axes[idx, 0].set_ylabel(feature)
            
            axes[idx, 0].set_title(names[0])
            axes[idx, 0].hist(raw[feature], bins=20, alpha=0.5, color='blue')

            axes[idx, 1].hist(filled[feature], bins=20, alpha=0.5, color='green')
            axes[idx, 1].set_title("Generated")

    else: 
        feature = features[0]
        axes[0].set_ylabel(feature) 
        
        axes[0].set_title(names[0])
        axes[0].hist(raw[feature], bins=20, alpha=0.5, color='blue')

        axes[1].hist(filled[feature], bins=20, alpha=0.5, color='green')
        axes[1].set_title(names[1])

    # 保存合并后的图像
    plt.subplots_adjust(top=0.95, hspace=0.3)
    plt.savefig(path)
    plt.close()

if __name__ == '__main__':
    feature_distribution('data')
