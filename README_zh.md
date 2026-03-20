# Sim2Real-PK：机理先验预训练的深度学习，用于稀疏临床精确给药

![Overview of Sim2Real-PK](./Overview%20of%20Sim2Real-PK.jpg)

Sim2Real-PK 是一个端到端工作流，包含以下步骤：

1. 用机理药代动力学（PK）生成用于预训练的合成轨迹
2. 预训练时间感知的 RNN world model（`main.py --task pretrain`）
3. 通过“残差式微调”适配到稀疏临床观测，并进行外层交叉验证（CV）（`finetune_linear.py` + `run_cv_*.sh`）
4. 使用微调后的模型进行 rollout / 给药方案模拟（`rollout.py` / `rollout_finetune.py`）

## 快速复现（以 ibru 为例）

请在 `Sim2Real-PK/` 目录下运行（脚本使用相对路径）：

```bash
conda env create -f environment.yaml
conda activate vb

bash pretrain_ibru.sh
bash run_cv_ibru.sh
# 可选
bash rollout_plot.sh
```

dara（daratumumab）对应：

```bash
bash pretrain_dara.sh
bash run_cv_dara.sh
```

## 目录结构与主要脚本

* `pretrain_ibru.sh` / `pretrain_dara.sh`：生成模拟数据 + 启动预训练
* `run_cv_ibru.sh` / `run_cv_dara.sh`：交叉验证微调 + 评估
* `main.py`：统一入口（`--task pretrain` / `--task finetune`）
* `finetune_linear.py`：由 CV 脚本调用的微调入口
* `rollout.py`：基于 `(train-path, valid-path)` 成对数据集格式的 rollout
* `rollout_finetune.py`：基于 `--data-path` 单文件格式的 rollout
* `rollout_plot.sh`：面向论文图表的 rollout 命令集合（编辑/选择你需要的块）
* `data/<drug>/generate_*.py`：模拟数据生成（剂量协变量、PK 仿真、skeleton 数据、CSV 切分）
* `configs/rnn_config.py`：RNN 相关超参数预设（由 `main.py/finetune_linear.py/rollout*.py` 自动加载）

## 环境准备

提供了 `environment.yaml`，用于创建 Conda 环境 `vb`：

```bash
conda env create -f environment.yaml
conda activate vb
```

注意：`pretrain_ibru.sh` 里还会额外通过 `pip install seaborn` 安装 `seaborn`。

## 总体流程

### 1）生成用于预训练的模拟数据

ibru 的预训练脚本默认会运行：

```bash
python data/ibru/generate_dose_cov.py --n_variable_dose 2000 --n_constant_dose 1000
python data/ibru/generate_PK.py
python data/ibru/generate_ske_data.py
```

这些脚本输出的 CSV（默认路径）通常落在：

* `data/<drug>/simulated_data/generate_dose_cov.csv`
* `data/<drug>/simulated_data/generate_PK.csv`
* `data/<drug>/simulated_data/generate_ske_data.csv`
* `data/<drug>/simulated_data/generate_ske_pk_cov.csv`
* `data/<drug>/simulated_data/generate_ske_train.csv` 和 `data/<drug>/simulated_data/generate_ske_valid.csv`

#### 需要定制化的点（对应你提到的“前两个代码”）

用于适配新的药物/新场景时，一般需要定制：

* `data/<drug>/generate_dose_cov.py`：给药方案生成、剂量相关协变量组合
* `data/<drug>/generate_PK.py`：机理 PK 参数化（ODE 系统与 dose-to-concentration 仿真）

改完后请确保 `generate_ske_data.py` 产出的训练/验证 CSV 与 `main.py --task pretrain` 里使用的
`--train-path/--valid-path` 对齐。

> 说明：`generate_ske_data.py` 支持 `--out-train/--out-valid`，如果你希望输出文件名不同，
> 可以通过命令行传参，或让 shell 脚本对齐这些文件路径。

### 2）预训练（pretrain）

预训练由 `main.py` 启动（`--task pretrain`）。

以 `pretrain_ibru.sh` 中的用法为例（核心参数对齐）：

```bash
python main.py \
  --model-size M \
  --task pretrain \
  --model-type RNN \
  --train-path data/ibru/simulated_data/generate_ske_train.csv \
  --valid-path data/ibru/simulated_data/generate_ske_valid.csv \
  --log-id 0115_pretrain_M_ibru_schedule \
  --train_mode schedule \
  --drug_name ibru \
  --train_seq_len -1 \
  --valid_seq_len -1 \
  --segment_len 64 \
  --warmup_len 10
```

#### 超参数从哪里来

`main.py` 会从 `configs/rnn_config.py` 读取预设，并根据命令行参数进行覆盖。预训练对应的 key：

* `pretrain-RNN-XS`
* `pretrain-RNN-S`
* `pretrain-RNN-M`

预设里定义例如：`train_mode/train_seq_len/valid_seq_len/segment_len/warmup_len`、
优化器相关 `model_lr`、训练轮数 `train_epochs`、日志/保存频率，以及模块更新策略
`update_obs/update_organ/update_list` 等。

### 3）微调 + 外层交叉验证（finetune）

CV 脚本使用 `finetune_linear.py` 完成外层循环训练，并在每个设置后调用 `evaluate/evaluate_*.py`。

以 `run_cv_ibru.sh` 为例，关键配置：

* `OUTER_FOLDS=5`
* `MODEL_TYPE="RNN-residue"`
* `cmax_scale in {0.02, 0.5}`
* `--normalizer-path` 与 `--model-path` 指向预训练产物

每个外层 fold 内部训练命令形如：

```bash
python finetune_linear.py \
  --model-type RNN-residue \
  --drug_name ibru \
  --task finetune \
  --log-id <FINAL_LOG_ID> \
  --train-path data/ibru/finetune_data/fivefold_cv/train_fold_<i>.csv \
  --valid-path data/ibru/finetune_data/fivefold_cv/valid_fold_<i>.csv \
  --normalizer-path <NORMALIZER_PATH> \
  --model-path <MODEL_PATH> \
  --base_pop_dim 2 \
  --device cuda \
  --train_epochs 301 \
  --model_lr 0.0005 \
  --high_dim_embed_dim 256 \
  --cmax_scale <...>
```

随后调用：

* `python evaluate/evaluate_ibru.py --mode outer ...`

### 4）rollout / 给药方案模拟

rollout 会生成预测轨迹并保存到对应 logger 目录下的 `result/`。

* `rollout.py`：需要 `--train-path` + `--valid-path`
* `rollout_finetune.py`：需要 `--data-path`

`rollout_plot.sh` 里包含多种与论文图表对应的 rollout 命令块（剂量变化、协变量变化、热图/模拟策略等）。
你可以按需取消注释后直接运行。

## 输出（你会在跑完后看到什么）

常见输出路径：

* `log/`
  * 预训练检查点：`log/pretrain/.../model/models_*.pth`
  * 微调检查点：`log/finetune/.../model/models_*.pth`
  * tensorboard / csv 训练日志
* `log/.../result/`
  * rollout 预测结果 CSV（例如 `predicted.csv`）

## 适配新药物 / 新场景的快速检查单

1. 修改 `data/<drug>/generate_dose_cov.py`（给药方案与剂量协变量）。
2. 修改 `data/<drug>/generate_PK.py`（机理 PK 参数化与 ODE 系统）。
3. 确保 `data/<drug>/simulated_data/` 中包含与你 `pretrain_*.sh` 对齐的文件名
   （`--train-path/--valid-path`）。
4. 如有需要，给 `generate_ske_data.py` 增加 `--out-train/--out-valid` 以匹配 shell 脚本中引用的文件路径。

