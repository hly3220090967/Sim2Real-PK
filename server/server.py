import os
from tqdm import tqdm
import torch
import argparse
import random

import numpy as np
import matplotlib.pyplot as plt 
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
import sys
sys.path.append('.')

from dynamics import WORLD_MODEL
from data.dataset import load_data
from utils.trainer import Trainer
from utils.logger import Logger, make_log_dirs
from configs import CONFIG


def set_seed_everywhere(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-type', type=str, default='RNN')
    parser.add_argument('--model-size', type=str, default='XS')
    parser.add_argument('--task', type=str, default='finetune')
    parser.add_argument('--obs-mode', type=str, default='ven')
    parser.add_argument('--log-id', type=str, default="0819_skin_simul_tbst")
    parser.add_argument('--train-path', type=str, default='data/TBST_train_dose.csv')
    parser.add_argument('--valid-path', type=str, default='data/TBST_valid_dose_simul.csv')
    parser.add_argument('--normalizer-path', type=str, default='log/pretrain/RNN&model_size=XS&log_id=0427/model/normalizer.pkl')
    parser.add_argument('--model-path', type=str, default='log/pretrain/RNN&model_size=XS&log_id=0427/model/models_60.pth')
    # log/pretrain/RNN&model_size=XS&log_id=0427/model/normalizer.pkl
    # log/pretrain/RNN&model_size=XS&log_id=0427/model/models_60.pth    
                                                                                     
    parser.add_argument('--output-epoch', type=int, default=-1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--info', type=str, default=None)

    known_args, _ = parser.parse_known_args()
    for arg_key, default_value in CONFIG[known_args.task + '-' + known_args.model_type + '-' + known_args.model_size].items():
        parser.add_argument(f'--{arg_key}', default=default_value, type=type(default_value))
    
    args = parser.parse_args()

    return args


def main(args=get_args()):
    # set seed
    set_seed_everywhere(args.seed)    
    
    # init dataset
    train_dataset = load_data(args.train_path, args.train_seq_len, args.obs_mode, args.device)
    valid_dataset = load_data(args.valid_path, args.valid_seq_len, args.obs_mode, args.device)
    valid_dataset.set_normalizer(train_dataset.get_normalizer())
    args.max_ep_len = train_dataset._max_ep_len
    if args.normalizer_path is not None:
        train_dataset.load_normalizer(args.normalizer_path)
        valid_dataset.load_normalizer(args.normalizer_path)
    
    for k, v in train_dataset.feature_dims.items():
        args.__dict__[k] = v
    
    # init logger
    log_dirs = make_log_dirs(args.task, args.model_type, args.seed, vars(args), record_params=['model_size', 'log_id'])
    # key: output file name, value: output handler type
    output_config = {
        "consoleout_backup": "stdout",
        "model_training_progress": "csv",
        "tb": "tensorboard"
    }
    logger = Logger(log_dirs, output_config)
    logger.log_hyperparameters(vars(args))
    
    # init model
    world_model = WORLD_MODEL[args.model_type](args)
    # if args.model_path is not None:
    if args.model_path is not None:
        world_model.load_model(args.model_path)
    
    # init trainer
    # trainer = Trainer(train_dataset, valid_dataset, logger, world_model)
    # trainer.train(
    #     train_mode=args.train_mode,
    #     train_epoch=args.train_epochs, 
    #     log_interval=args.log_interval, 
    #     plot_interval=args.plot_interval, 
    #     save_interval=args.save_interval,
    #     batch_size=args.batch_size,
    #     output_epoch=args.output_epoch,)
    # def evaluate(self, batch_size, plot_interval, epoch, rollout_mode="all"):
    results = {}
    eval_step = 0
    world_model._torch_train(False) 
    valid_loader = torch.utils.data.DataLoader(valid_dataset, batch_size=256, shuffle=True)
    
    for observations, actions, populations, compounds, organs, timesteps in tqdm(valid_loader):
        obs, organ = world_model.rollout_batch(observations, actions, populations, compounds, organs, timesteps)
        
        # if epoch % plot_interval == 0:
        #     obs_preds, organ_preds = self.world_model.rollout_batch(observations, actions, populations, compounds, organs, timesteps, rollout_mode=rollout_mode)
        #     observations = self.train_dataset.get_normalizer().unnormalize(observations, "observation").clip(min=0).cpu().numpy()
        #     obs_preds = self.train_dataset.get_normalizer().unnormalize(obs_preds, "observation").clip(min=0).cpu().numpy()
        #     organs = self.train_dataset.get_normalizer().unnormalize(organs, "organ").clip(min=0).cpu().numpy()
        #     organ_preds = self.train_dataset.get_normalizer().unnormalize(organ_preds, "organ").clip(min=0).cpu().numpy()
            
        #     self.plot(observations, obs_preds, "ven_p", epoch)
            
        #     for i, k in enumerate(organ_columns):
        #         self.plot(organs[..., i], organ_preds[..., i], k, epoch)
            
        # return results
    

if __name__ == '__main__':
    main()