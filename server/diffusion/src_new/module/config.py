import argparse
import os
import torch
from datetime import datetime

parser = argparse.ArgumentParser()

parser.add_argument('--seed',  type=int, default=43)
parser.add_argument('--use_gpu',  type=bool, default=True)
parser.add_argument('--latent_dim', type=int, default=4)
parser.add_argument('--num_epoch', type=int, default=3000)
parser.add_argument('--batch_size', type=int, default=256)
parser.add_argument('--hidden_dim', type=int, default=1024)
parser.add_argument('--n_steps', type=int, default=1000)
parser.add_argument('--reset_epoch', type=int, default=200)
parser.add_argument('--reset_beta', type=int, default=0) # 重新补全缺失时保留原始补全的比例
parser.add_argument('--extra_steps', type=int, default=10) # 生成数据时额外的时间步
parser.add_argument('--guidance_w', type=int, default=0.5)
parser.add_argument('--log_interval', type=int, default=200)
parser.add_argument('--save_model_epoch', type=int, help='epoch when model is saved, set negative for not saving', default=1000)
parser.add_argument('--data_dir', type=str,help='Path to the datasets.', default='data')  # 数据集目录
parser.add_argument('--log_dir', type=str, default='logs')
parser.add_argument('--log_name', type=str, default=datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
parser.add_argument('--model_path', type = str, default = os.path.join('model'))
parser.add_argument('--datasets', type=str, default=['NHANES_train_500_nan30.csv'])
# parser.add_argument('--datasets', nargs='+', type=str, default=(['pksim_5000.csv', 'lab_726.csv']))
parser.add_argument('--fill_path', type=str, default=None) # 要补全的文件地址
args = parser.parse_args()

args.algo='ddpm'
args.log_interval = min(args.log_interval, args.num_epoch)
args.features = []
args.log_path = os.path.join(args.log_dir, args.algo, args.log_name)
args.figure_path = os.path.join(args.log_path, 'figures')
args.save_data_path = os.path.join(args.log_path, 'results', 'data')
args.save_model_path = os.path.join(args.log_path, 'model')
args.train_paths = [os.path.join(args.data_dir, 'datasets', dataset) for dataset in args.datasets]
if args.fill_path is None:
    args.fill_path = os.path.join(args.data_dir, 'datasets', args.datasets[0])  # .replace('.csv', '_missing.csv')
 
if not os.path.exists(args.save_data_path):
    os.makedirs(args.save_data_path)
    os.makedirs(os.path.join(args.log_path, 'results', 'figures'))
    os.makedirs(args.save_model_path)
    os.makedirs(args.figure_path)
    
args.device = torch.device("cuda" if torch.cuda.is_available() and args.use_gpu else "cpu")

CAT_COL_MAP = {
    'pksim_5000.csv':['human_sex', 'organ_lung_blood'],
    'lab_726.csv':['human_sex'],
    'NHANES_train_nonan_500.csv':['human_sex'],
    'NHANES_train_nonan_500_missing.csv':['human_sex'],
    'NHANES_train_500_nan.csv':['human_sex'],
    'NHANES_train_500_nan30.csv':['human_sex']
}
EXTRA_MAP = {
    'pksim_5000.csv': 0,
    'lab_726.csv': -150,
}

# 清理服务器内存：fuser -vk /dev/nvidia*