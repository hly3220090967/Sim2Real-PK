"""
Rollout script for finetuned RNN-residue model.
Uses the same simplified format as rollout_origin.py, but loads finetuned checkpoint
and calls rollout_batch from dynamics/rnn_world_model_time_aware_residue.py (observations, actions, populations, timesteps, time_h).
"""
from tqdm import tqdm
import pandas as pd
import torch
import argparse
import random
import os

import numpy as np
import sys
sys.path.append('.')

from dynamics import WORLD_MODEL
from utils.logger import Logger, make_log_dirs
from utils.trainer import collate_fn_variable_length
from configs import CONFIG


@torch.no_grad()
def save_predict_csv(world_model, dataset, save_path):
    world_model._torch_train(False) 
    dataloader = torch.utils.data.DataLoader(
        dataset, 
        batch_size=256, 
        shuffle=False,
        collate_fn=collate_fn_variable_length
    )
    obs_preds_list = []  # 存储每个样本的有效预测值（展平后）
    total_samples = 0
    for observations, actions, populations, timesteps, time_h, mask in tqdm(dataloader):
        obs_pred = world_model.rollout_batch(observations, actions, populations, timesteps, time_h=time_h, rollout_mode="all")
        # rollout_batch返回(B, T-1, obs_dim)，需要拼接第一个观测值
        obs_pred = torch.cat([observations[:, 0: 1, :], obs_pred], dim=1)  # (B, T, obs_dim)
        
        # 反归一化
        obs_pred_norm = dataset.get_normalizer().unnormalize(obs_pred, "observation").clip(min=0).cpu()
        mask_np = mask.cpu()  # (B, T)
        
        # 对每个样本，根据mask提取有效预测值
        batch_size = obs_pred_norm.shape[0]
        for b in range(batch_size):
            # 获取该样本的有效长度（mask中1的个数）
            zeros_from_end = 0
            time_np = time_h[b].cpu().numpy()
            for t in reversed(time_np):
                if t == 0:
                    zeros_from_end += 1
                else:
                    break
            valid_length = len(time_np) - zeros_from_end
            if valid_length > 0:
                # 提取有效部分的预测值
                valid_pred = obs_pred_norm[b, :valid_length]  # (valid_length, obs_dim)
                # 展平为一维数组，确保可以拼接
                # 注意：如果obs_dim=1，flatten后是(valid_length,)，否则是(valid_length * obs_dim,)
                valid_pred = valid_pred.numpy().flatten()  # (valid_length * obs_dim,)
                obs_preds_list.append(valid_pred)
                total_samples += valid_length
    
    # 将所有样本的预测值拼接成一维数组
    if obs_preds_list:
        obs_preds = np.concatenate(obs_preds_list)
    else:
        obs_preds = np.array([])
    print(f"Total predictions shape: {obs_preds.shape}, total time points: {total_samples}, number of batches processed: {len(obs_preds_list)}")
    
    data = pd.read_csv(dataset._data_path)
    print(data.shape, obs_preds.shape)
    if data.shape[0] == obs_preds.shape[0]:
        data['predict_ven_p'] = obs_preds

    data.to_csv(f"{save_path}")  


def set_seed_everywhere(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-type', type=str, default='RNN-residue')
    parser.add_argument('--model-size', type=str, default='M')
    parser.add_argument('--task', type=str, default='rollout')
    parser.add_argument('--obs-mode', type=str, default='ven')
    parser.add_argument('--log-id', type=str, default="0129_rollout_test_dara_pop_simulation")
    parser.add_argument('--data-path', type=str, default='data/dara/simulated_data/rollout_simulation_data_nonigg.csv')
    parser.add_argument('--normalizer-path', type=str,
                        default='log/finetune/RNN-residue-model_size=M-log_id=0130_dara_save_model_0/model/normalizer.pkl')
    parser.add_argument('--model-path', type=str,
                        default='log/finetune/RNN-residue-model_size=M-log_id=0130_dara_save_model_0/model/models_300.pth')

    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--info', type=str, default=None)
    parser.add_argument('--drug_name', type=str, default='dara')

    known_args, _ = parser.parse_known_args()
    config_key = 'finetune-' + known_args.model_type + '-' + known_args.model_size
    for arg_key, default_value in CONFIG[config_key].items():
        if isinstance(default_value, list):
            parser.add_argument(f'--{arg_key}', default=default_value, nargs='+')
        else:
            parser.add_argument(f'--{arg_key}', default=default_value, type=type(default_value))

    args = parser.parse_args()
    return args


def main(args=get_args()):
    set_seed_everywhere(args.seed)
    os.environ["DRUG_NAME"] = getattr(args, 'drug_name', 'dara')
    from data.dataset import load_data

    # init dataset: seq_len=-1 + use_full_episodes 表示完整 episode；normalizer_path 由 load_data 加载
    rollout_dataset = load_data(
        args.data_path,
        args.train_seq_len,
        args.obs_mode,
        args.device,
        normalizer_path=args.normalizer_path,
        use_full_episodes=True,
    )

    for k, v in rollout_dataset.feature_dims.items():
        setattr(args, k, v)

    # init logger
    log_dirs = make_log_dirs(args.task, args.model_type, args.seed, vars(args), record_params=['model_size', 'log_id'])
    output_config = {
        "consoleout_backup": "stdout",
        "model_training_progress": "csv",
        "tb": "tensorboard"
    }
    logger = Logger(log_dirs, output_config)
    logger.log_hyperparameters(vars(args))

    # init finetuned model (RNN-residue) and load checkpoint
    world_model = WORLD_MODEL[args.model_type](args)
    world_model.load_model(args.model_path)
    save_path = os.path.join(log_dirs,"result","predicted.csv")
    save_predict_csv(world_model, rollout_dataset, save_path)



if __name__ == '__main__':
    main()
