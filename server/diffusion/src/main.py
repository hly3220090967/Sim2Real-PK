import numpy as np
import pandas as pd
import torch
from torch.utils.tensorboard import SummaryWriter

from config import *
from common.data_utils import get_data, load_k_fold_datasets
from module.ensemble import EnsembleModels
from algorithm.baselines import *

from matplotlib import pyplot as plt
import seaborn as sns
from common.visual_utils import plot_heatmaps, plot_distributions

if __name__ == "__main__":
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)

    # 5-fold validation
    
    # max_k = 5
    # rates = [0.25, 0.50, 0.75]
    # baselines = ['DDPM', 'KNN', 'MEAN', 'RandomForest']
    # MAEs = np.zeros((len(baselines), len(rates)))    
    # for id in range(len(rates)):
    #     mask_rate = rates[id]
    #     _, normalizer = get_data(args, k=5, mask_rate=mask_rate, create=True) # create为true时k为整数，否则为数组，标记此时取哪些数据集
    #     args.features = normalizer.columns_after
    #     logger = SummaryWriter(args.log_path)
    #     for k in range(max_k):
    #         args.fold = k
    #         args.mask_rate = mask_rate
    #         # get datasets
    #         train_data, _ = get_data(args, k=[i for i in range(max_k) if not i == k]) # 除i号数据集的其他数据集为训练集
    #         train_data_np = load_k_fold_datasets(args, k=[i for i in range(max_k) if not i == k], masked=True).values
    #         test_data = load_k_fold_datasets(args, k=[k], masked=True) 
    #         test_data_raw = load_k_fold_datasets(args, k=[k]) 
            
    #         # fill na
    #         model = EnsembleModels(args, normalizer, args.device)
    #         model.train(train_data, logger)
    #         fill_data = model.infer(test_data)
    #         fill_data.to_csv(os.path.join(args.log_path, 'results', 'data',f'{mask_rate*100}%-{k}-infer_filled.csv'), index=None)
            
    #         # compute baselines 
    #         # test_normalized = model.normalizer.normalize(test_data)
    #         test_raw_normalized = model.normalizer.normalize(test_data_raw)
    #         fill_baselines = [None for i in range(len(baselines))]
    #         fill_baselines[0] = fill_data
    #         fill_baselines[1] = KNNBaseline(n_neighbors=10, train_data=train_data_np).fill(test_data.values)
    #         fill_baselines[2] = MeanBaseline(train_data=train_data_np).fill(test_data.values)
    #         fill_baselines[3] = RandomForestBaseline(n_estimators=50, train_data=train_data_np).fill(test_data.values)
                        
    #         for alg_id in range(len(fill_baselines)):
    #             fill_baselines[alg_id] = pd.DataFrame(fill_baselines[alg_id], columns=test_data.columns)
    #             fill_data = model.normalizer.normalize(fill_baselines[alg_id])
    #             # fill_df = pd.DataFrame(data=fill_data, columns=test_raw_normalized.columns)
    #             # save_data = model.normalizer.unnormalize(fill_data)
    #             # save_data.to_csv(os.path.join(args.log_path, 'results', 'data',f'{mask_rate*100}%-{k}-{baselines[alg_id]}_filled.csv'), index=None)
    #             if k == 0:
    #                 plot_heatmaps(test_raw_normalized, fill_data, 
    #                             names=[f'Raw test-{mask_rate*100}%-{k}', 'Fill-'+baselines[alg_id]], 
    #                             path=os.path.join(args.log_path, 'results', 'figures', f'{mask_rate*100}%-{k}-{baselines[alg_id]}--correlations.png'))
    #             MAEs[alg_id, id] += np.abs(test_raw_normalized - fill_data[test_raw_normalized.columns]).mean().mean()
    #             mae_df = pd.DataFrame(data=MAEs / max_k, columns=[f'{str(i*100)}%-missing' for i in rates], index=baselines)
    #             mae_df.to_csv(os.path.join(args.log_path, 'results', 'data', 'MAEs.csv'))
    
    
    # for single form generate experiment
    # n_samples=10000
    # train_data, normalizer = get_data(args)
    # dataset_raw = pd.read_csv(os.path.join(args.data_dir, 'datasets', args.datasets[0]), index_col=None)
    # dataset_normalized = normalizer.normalize(dataset_raw)
    # args.features = normalizer.columns_after
    # logger = SummaryWriter(args.log_path)
    # baselines = ['DDPM', 'GMM', 'VAE', 'GAN'] # TODO : GAN
    # model = EnsembleModels(args, normalizer, args.device)
    # model.train(train_data, logger)
    # baseline_data = [None for i in range(len(baselines))]
    # # baseline_data[0] = pd.read_csv(os.path.join(args.log_path, 'ddpm_generate_tmp.csv'), index_col=None)
    # baseline_data[0] = model.generate_single(n_samples=n_samples)
    # baseline_data[1] = pd.DataFrame(data=GMMBaseline(n_components=25, 
    #                                                  train_data=dataset_raw.values,
    #                                                  max_epoch=10000).infer(n_samples=n_samples),
    #                                 columns=dataset_raw.columns)
    # baseline_data[2] = model.normalizer.unnormalize(pd.DataFrame(data=VAEBaseline(train_data=dataset_normalized, 
    #                                                                               max_epoch=0, 
    #                                                                               log_path=args.log_path,
    #                                                                               # load_path=None).infer(n_samples=n_samples), 
    #                                                                               # load_path='logs/ddpm/0906_1_VAE_chns_20000').infer(n_samples=n_samples), 
    #                                                                               # load_path='logs/ddpm/0907_1_VAE_lab_10000').infer(n_samples=n_samples), 
    #                                                                               load_path=os.path.join('models', 'VAE', args.datasets[0].replace('.csv', ''))).infer(n_samples=n_samples), 
    #                                                              columns=dataset_normalized.columns))
    # baseline_data[3] = model.normalizer.unnormalize(pd.DataFrame(data=GANBaseline(train_data=dataset_normalized,
    #                                                                               max_epoch=200000,
    #                                                                               log_path=args.log_path,
    #                                                                               logger=logger).infer(n_samples=n_samples),
    #                                                              columns=dataset_normalized.columns))
    # evals = EvaluationMetrics()
    # real = dataset_raw.sample(n=n_samples, replace=True)
    # for id in range(len(baselines)):
    #     gen_data = baseline_data[id]
    #     dataset_name = args.datasets[0].replace('.csv', '')
    #     plot_heatmaps(raw=dataset_raw, filled=gen_data[dataset_raw.columns], 
    #                 names=['Raw', f'{baselines[id]} Gen'], 
    #                 path=os.path.join(args.log_path, 'results', 'figures', f'{baselines[id]}-{dataset_name}-correlations.png'))
    #     gen_data.to_csv(os.path.join(args.log_path, 'results', 'data',f'{baselines[id]}-{dataset_name}-infer.csv'), index=None)
    #     evals.calculate(real_data=real.values, 
    #                     generate_data=gen_data[dataset_raw.columns].values, 
    #                     csv_path=os.path.join(args.log_path, 'results', 'data', 'Evals.csv'),
    #                     cover=False,
    #                     name=baselines[id])
    
    # for multi-forms
    n_samples=10000
    train_data, normalizer = get_data(args)
    args.features = normalizer.columns_after
    logger = SummaryWriter(args.log_path) 
    model = EnsembleModels(args, normalizer, args.device)
    model.train(train_data, logger)
    data_to_fill = pd.read_csv(args.fill_path, index_col=None)
    columns = normalizer.columns_before
    data_to_fill[columns] = model.fill(data_to_fill[columns])
    data_to_fill.to_csv(os.path.join(args.fill_path.replace('.csv', '') + '-DDPM-fill.csv'), index=None)
    
    # raw_data = pd.read_csv('logs/ddpm/test8/input.csv', index_col=None)
    # gen_data = pd.read_csv('logs/ddpm/test8/results/data/DDPM-pksimlab-infer.csv', index_col=None)
    # plot_distributions(raw=raw_data, filled=gen_data, path='logs/ddpm/test8/results/dist.png')
    
    