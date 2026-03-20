import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import sys 
sys.path.append('.')
from module.config import *
from module.data_utils import PopulationDataset
from module.ddpm import DDPM
from module.normalizer import MinMaxNormalizer, StandardNormalizer
from module.visual_utils import visual_distribution, visual_correlation


if __name__ == "__main__":
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)

    train_dfs = [pd.read_csv(path, index_col=None) for path in args.train_paths]
    joint_columns = []
    for df in train_dfs:
        joint_columns += df.columns.tolist()
    joint_columns = list(set(joint_columns))
    train_df = pd.concat([df.reindex(columns=joint_columns) for df in train_dfs], axis=0)
    cat_cols = []
    for dataset in args.datasets:
        cat_cols += CAT_COL_MAP[dataset]
    cat_cols = list(set(cat_cols))
    
    normalizer = MinMaxNormalizer(train_df, cat_cols=cat_cols)
    # normalizer = StandardNormalizer(train_df, cat_cols=cat_cols)
    train_df_normed, mask = normalizer.normalize(x_num=train_df[normalizer.num_cols].values,
                                                 x_cat=train_df[normalizer.cat_cols].values, 
                                                 concat=True)
    train_loader = DataLoader(PopulationDataset(train_df_normed, mask), batch_size=256)
    
    logger = SummaryWriter(args.log_path) 
    model = DDPM(input_dim=normalizer.normed_len,  
                 hidden_dim=args.hidden_dim,
                 n_steps=args.n_steps,
                 extra_steps=args.extra_steps,
                 device=args.device,)
    model.ddpm_train(num_epochs=args.num_epoch, 
                     train_loader=train_loader, 
                     save_path=args.save_model_path, 
                     device=args.device, 
                     logger=logger,
                     reset_epoch=args.reset_epoch, 
                     reset_beta=args.reset_beta)

    # generate test
    gen_normed = model.generate(n_samples=5000)
    gen = normalizer.unnormalize(x_num=gen_normed[:, :len(normalizer.num_cols)],
                                 x_cat=gen_normed[:, len(normalizer.num_cols):],
                                 concat=True)
    gen_df = pd.DataFrame(data=gen, columns=normalizer.num_cols+normalizer.cat_cols)
    gen_df.to_csv(os.path.join(args.save_data_path, 'test_generate.csv'), index=None)
    print(((gen_df.values.mean(axis=0)[:-1] - normalizer.means) / normalizer.means).mean())
    print(f'File saved at {args.save_data_path}')
    
    visual_correlation(data={
        'Raw': train_df, 
        'Gen': gen_df[train_df.columns],  
    }, path=os.path.join(args.figure_path, 'correlation.png'))
    visual_distribution(data={
        'Raw': train_df, 
        'Gen': gen_df[train_df.columns],  
    }, path=os.path.join(args.figure_path, 'distribution.png'), cat_cols=cat_cols)
    
    # # fill test
    # df2fill = pd.read_csv(args.fill_path, index_col=None)
    # df2fill_normed, mask = normalizer.normalize(x_num=df2fill[normalizer.num_cols].values,
    #                                             x_cat=df2fill[normalizer.cat_cols].values, 
    #                                             concat=True)
    # fill_normed = model.fill(df2fill_normed, mask=mask)
    # fill = normalizer.unnormalize(x_num=fill_normed[:, :len(normalizer.num_cols)],
    #                               x_cat=fill_normed[:, len(normalizer.num_cols):],
    #                               concat=True)
    # fill_df = pd.DataFrame(data=fill, columns=normalizer.num_cols+normalizer.cat_cols)
    # fill_df.to_csv(os.path.join(args.save_data_path, 'test_filled.csv'), index=None)
    # plot_distributions(raw=train_df, filled=fill_df, path=os.path.join(args.figure_path, 'corr.png'))