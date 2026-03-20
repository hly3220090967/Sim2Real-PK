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
        
    # raw_data_path = 'data/valid_1016.csv'
        
    np.random.seed(args.seed)
    args.datasets = ['pksim_5000.csv', 'lab_726.csv']
    args.predict = True
    args.pretrain = True
    args.model_path = os.path.join('models', 'DDPM')
    # args.fill_path = raw_data_path
    train_data, normalizer = get_data(args)
    logger = SummaryWriter(args.log_path) 
    model = EnsembleModels(args, normalizer, args.device)
    for id in range(model.model_num):
        dataset_name = model.args.datasets[id].replace('.csv', '')
        save_path = os.path.join('models', 'DDPM', f'ddpm_{dataset_name}.pt')
        torch.save(model.diffusers[id].state_dict(), save_path)
        print(f'model saved at {save_path}')
    
