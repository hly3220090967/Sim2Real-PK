# ----------------------------------------- Pretrain Config -----------------------------------------
pretrain_rnn_config_xs = {
    'rnn_size': 'XS',
    'modelstate_size': 256,
    'dynamic_model': {'hidden_dim': 512, 'rnn_num_layers': 4, 'layer_norm': True},
    # 'organ_dynamic_model': {'hidden_dim': 256, 'rnn_num_layers': 1, 'layer_norm': True},
    # 'compound_encoder': {'activation': 'silu', 'layers': 1, 'dist': None, 'node_size': 256, 'dropout': 0.1},
    'population_encoder': {'activation': 'silu', 'layers': 1, 'dist': None, 'node_size': 256, 'dropout': 0.1},
    'action_encoder': {'activation': 'silu', 'layers': 1, 'dist': None, 'node_size': 256, 'dropout': 0.1},
    'obs_encoder': {'activation': 'silu', 'layers': 1, 'dist': None, 'node_size': 256, 'dropout': 0.1},
    'obs_decoder': {'activation': 'silu', 'layers': 1, 'dist': None, 'node_size': 256, 'dropout': 0.1},
    # 'organ_encoder': {'activation': 'silu', 'layers': 1, 'dist': None, 'node_size': 256, 'dropout': 0.1},
    # 'organ_decoder': {'activation': 'silu', 'layers': 1, 'dist': None, 'node_size': 256, 'dropout': 0.1},
    'loss_scale': {'reconstruction': 1.0, 'consistency': 1.0, 'auc': 0, 'cmax': 0.5},
    'train_mode': 'schedule',
    'train_seq_len': -1,
    'valid_seq_len': -1,
    'grad_clip_norm': 1000,
    'model_lr': 1e-4,
    'log_interval': 100,
    'save_interval': 5,
    'plot_interval': 5,
    'batch_size': 64,
    'train_epochs': 51,
    'update_obs': True,
    'update_organ': False,
    'update_list': None,
    # 内存优化参数
    'gradient_accumulation_steps': 4,  # 梯度累积步数，有效batch_size = batch_size * gradient_accumulation_steps
    'use_amp': True,  # 是否使用混合精度训练（FP16），可以显著减少内存占用并加速训练
}


pretrain_rnn_config_s = {
    'rnn_size': 'S',
    'modelstate_size': 512,
    'dynamic_model': {'hidden_dim': 512, 'rnn_num_layers': 4, 'layer_norm': True},
    'population_encoder': {'activation': 'silu', 'layers': 2, 'dist': None, 'node_size': 512, 'dropout': 0.1},
    'action_encoder': {'activation': 'silu', 'layers': 2, 'dist': None, 'node_size': 512, 'dropout': 0.1},
    'obs_encoder': {'activation': 'silu', 'layers': 2, 'dist': None, 'node_size': 512, 'dropout': 0.1},
    'obs_decoder': {'activation': 'silu', 'layers': 2, 'dist': None, 'node_size': 512, 'dropout': 0.1},
    'loss_scale': {'reconstruction': 1.0, 'consistency': 1.0, 'auc': 0.01, 'cmax': 0.8, 'cmin': 1.0, 'rollout': 1.2, 'L2': 0.1},
    'train_mode': 'two-stage-adaptive',
    'train_seq_len': -1,
    'valid_seq_len': -1,
    'grad_clip_norm': 1000,
    'model_lr': 1e-4,
    'log_interval': 100,
    'save_interval': 5,
    'plot_interval': 5,
    'batch_size': 128,
    'train_epochs': 101,
    'update_obs': True,
    'update_organ': True,
    'update_list': None,
    'segment_len': 64,
    'warmup_len': 10,
}

pretrain_rnn_config_m = {
    'rnn_size': 'M',
    'modelstate_size': 768,
    'dynamic_model': {'hidden_dim': 768, 'rnn_num_layers': 4, 'layer_norm': True},
    # 'organ_dynamic_model': {'hidden_dim': 768, 'rnn_num_layers': 2, 'layer_norm': True},
    # 'compound_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'population_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'action_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'obs_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'obs_decoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    # 'organ_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    # 'organ_decoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'loss_scale': {'reconstruction': 1.0, 'consistency': 1.0, 'auc': 0.01, 'cmax': 0.8, 'cmin': 1.0, 'rollout': 1.2, 'L2': 0.1},
    'train_mode': 'two-stage-adaptive',
    'train_seq_len': -1,
    'valid_seq_len': -1,
    'grad_clip_norm': 1000,
    'model_lr': 1e-4,
    'log_interval': 100,
    'save_interval': 5,
    'plot_interval': 5,
    'batch_size': 64,
    'train_epochs': 101,
    'update_obs': True,
    'update_organ': True,
    'update_list': None,
    'segment_len': 64,
    'warmup_len': 10,
}



finetune_rnn_config_m = {
    'rnn_size': 'M',
    'modelstate_size': 768,
    'dynamic_model': {'hidden_dim': 768, 'rnn_num_layers': 4, 'layer_norm': True},
    'population_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'action_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'obs_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'obs_decoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'loss_scale': {'reconstruction': 1.0, 'consistency': 1.0, 'auc': 0.01, 'cmax': 0.8, 'cmin': 1.0, 'rollout': 1.2, 'L2': 0.1},
    'train_mode': 'two-stage',
    'train_seq_len': -1,
    'valid_seq_len': -1,
    'base_pop_dim': 4,
    'grad_clip_norm': 5,
    'model_lr': 1e-3,
    'log_interval': 10,
    'save_interval': 5,
    'plot_interval': 5,
    'batch_size': 64,
    'train_epochs': 101,
    'update_obs': True,
    'update_organ': False,
    'update_list': ["HighDimEncoder"],
    'cmax_scale':0.1,
    'cmin_scale':0.02,
    'high_dim_embed_dim': 128,
    'segment_len': 64,
    'warmup_len': 10
}

finetune_rnn_config_m_residue = {
    'rnn_size': 'M',
    'modelstate_size': 768,
    'dynamic_model': {'hidden_dim': 768, 'rnn_num_layers': 4, 'layer_norm': True},
    'population_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'action_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'obs_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'obs_decoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'loss_scale': {'reconstruction': 1.0, 'consistency': 1.0, 'auc': 0.01, 'cmax': 0.8, 'cmin': 1.0, 'rollout': 1.2, 'L2': 0.1},
    'train_mode': 'linear',
    'train_seq_len': -1,
    'valid_seq_len': -1,
    'base_pop_dim': 4,
    'grad_clip_norm': 5,
    'model_lr': 1e-3,
    'log_interval': 10,
    'save_interval': 5,
    'plot_interval': 5,
    'batch_size': 64,
    'train_epochs': 101,
    'update_obs': True,
    'update_organ': False,
    'update_list': ["HighDimEncoder", "ResidualDecoder", "PopulationEncoder"],  #"DynamicModel","ObsDecoder","HighDimEncoder","ResidualDecoder",
    'cmax_scale':0.1,
    'cmin_scale':0.02,
    'high_dim_embed_dim': 128,
    'segment_len': 128,
    'warmup_len': 10
}

finetune_rnn_config_m_calibrator = {
    'rnn_size': 'M',
    'modelstate_size': 768,
    'dynamic_model': {'hidden_dim': 768, 'rnn_num_layers': 4, 'layer_norm': True},
    # 'organ_dynamic_model': {'hidden_dim': 768, 'rnn_num_layers': 2, 'layer_norm': True},
    # 'compound_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'population_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'action_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'obs_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'obs_decoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    # 'organ_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    # 'organ_decoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'loss_scale': {'reconstruction': 1.0, 'consistency': 1.0, 'auc': 0., 'cmax': 1},
    'train_mode': 'two-stage',
    'train_seq_len': 433,
    'valid_seq_len': 433,
    'grad_clip_norm': 5,
    'model_lr': 1e-4,
    'log_interval': 10,
    'save_interval': 5,
    'plot_interval': 5,
    'batch_size': 64,
    'train_epochs': 51,
    'update_obs': True,
    'update_organ': False,
    'update_list': ["PopulationEncoder"]
}

finetune_rnn_config_s_linear = {
    'rnn_size': 'S',
    'modelstate_size': 512,
    'dynamic_model': {'hidden_dim': 512, 'rnn_num_layers': 4, 'layer_norm': True},
    'population_encoder': {'activation': 'silu', 'layers': 2, 'dist': None, 'node_size': 512, 'dropout': 0.1},
    'action_encoder': {'activation': 'silu', 'layers': 2, 'dist': None, 'node_size': 512, 'dropout': 0.1},
    'obs_encoder': {'activation': 'silu', 'layers': 2, 'dist': None, 'node_size': 512, 'dropout': 0.1},
    'obs_decoder': {'activation': 'silu', 'layers': 2, 'dist': None, 'node_size': 512, 'dropout': 0.1},
    'loss_scale': {'reconstruction': 1.0},
    'train_mode': 'linear',
    'train_seq_len': -1,
    'valid_seq_len': -1,
    'grad_clip_norm': 5,
    'model_lr': 1e-3,  # 线性映射层可以用稍大的学习率
    'log_interval': 10,
    'save_interval': 5,
    'plot_interval': 5,
    'batch_size': 64,
    'train_epochs': 200,
    'update_obs': True,
    'update_organ': False,
    'update_list': ["ObsDecoder", "PopulationEncoder"],
    'linear_hidden_dim': 256,
    'linear_num_layers': 2,
    'linear_dropout': 0.1,
    'trough_loss_coef': 1.0,  # 谷浓度loss的权重系数
    'cmax_loss_coef': 1.0,    # 峰浓度loss的权重系数
    'staged_training': True,  # 是否启用分阶段训练：先训练线性层，再训练预训练模型
    'linear_only_epochs': 0.5,  # 前50%的epoch只训练线性层，之后一起训练
    'pretrain_lr_ratio': 0.1,  # 预训练模型学习率是线性层的10%（用于微调）
    'adaptive_weight': True,  # 是否启用自适应加权：根据真实值大小动态调整损失权重，大值获得更高权重
    'weight_power': 1.5,  # 权重幂次，越大对大值越敏感（建议1.0-2.0）
    'weight_min': 0.5,  # 最小权重（避免小值被完全忽略）
    'weight_max': 1.0,  # 最大权重（避免大值权重过大导致不稳定）
    'use_relative_error': False,  # 是否使用相对误差（MAPE-like），对大值更敏感但可能不稳定
}

finetune_rnn_config_m_linear = {
    'rnn_size': 'M',
    'modelstate_size': 768,
    'dynamic_model': {'hidden_dim': 768, 'rnn_num_layers': 4, 'layer_norm': True},
    'population_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'action_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'obs_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'obs_decoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
    'loss_scale': {'reconstruction': 1.0},
    'train_mode': 'linear',
    'train_seq_len': 433,
    'valid_seq_len': 433,
    'grad_clip_norm': 5,
    'model_lr': 1e-3,  # 线性映射层可以用稍大的学习率
    'log_interval': 10,
    'save_interval': 5,
    'plot_interval': 5,
    'batch_size': 64,
    'train_epochs': 200,
    'update_obs': True,
    'update_organ': False,
    'update_list': ["ObsDecoder", "PopulationEncoder"],
    'linear_hidden_dim': 256,
    'linear_num_layers': 2,
    'linear_dropout': 0.1,
    'trough_loss_coef': 1.0,  # 谷浓度loss的权重系数
    'cmax_loss_coef': 1.0,    # 峰浓度loss的权重系数
    'staged_training': True,  # 是否启用分阶段训练：先训练线性层，再训练预训练模型
    'linear_only_epochs': 0.5,  # 前50%的epoch只训练线性层，之后一起训练
    'pretrain_lr_ratio': 0.1,  # 预训练模型学习率是线性层的10%（用于微调）
    'adaptive_weight': True,  # 是否启用自适应加权：根据真实值大小动态调整损失权重，大值获得更高权重
    'weight_power': 1.5,  # 权重幂次，越大对大值越敏感（建议1.0-2.0）
    'weight_min': 0.5,  # 最小权重（避免小值被完全忽略）
    'weight_max': 1.0,  # 最大权重（避免大值权重过大导致不稳定）
    'use_relative_error': False,  # 是否使用相对误差（MAPE-like），对大值更敏感但可能不稳定
}

# "PopulationEncoder", "ObsDecoder"
# ----------------------------------------- Finetune Config -----------------------------------------
# finetune population
# finetune_rnn_config_xs = {
#     'rnn_size': 'XS',
#     'modelstate_size': 256,
#     'dynamic_model': {'hidden_dim': 512, 'rnn_num_layers': 4, 'layer_norm': True},
#     'organ_dynamic_model': {'hidden_dim': 256, 'rnn_num_layers': 1, 'layer_norm': True},
#     'compound_encoder': {'activation': 'silu', 'layers': 1, 'dist': None, 'node_size': 256, 'dropout': 0.1},
#     'population_encoder': {'activation': 'silu', 'layers': 2, 'dist': None, 'node_size': 256, 'dropout': 0.1},
#     'action_encoder': {'activation': 'silu', 'layers': 1, 'dist': None, 'node_size': 256, 'dropout': 0.1},
#     'obs_encoder': {'activation': 'silu', 'layers': 1, 'dist': None, 'node_size': 256, 'dropout': 0.1},
#     'obs_decoder': {'activation': 'silu', 'layers': 1, 'dist': None, 'node_size': 256, 'dropout': 0.1},
#     'organ_encoder': {'activation': 'silu', 'layers': 1, 'dist': None, 'node_size': 256, 'dropout': 0.1},
#     'organ_decoder': {'activation': 'silu', 'layers': 1, 'dist': None, 'node_size': 256, 'dropout': 0.1},
#     'loss_scale': {'reconstruction': 1.0, 'consistency': 1.0, 'auc': 0.0, 'cmax': 0},
#     'train_mode': 'schedule',
#     'train_seq_len': -1,
#     'valid_seq_len': -1,
#     'grad_clip_norm': 1000,
#     'model_lr': 1e-4,
#     'log_interval': 10,
#     'save_interval': 10,
#     'plot_interval': 10000,
#     'batch_size': 512,
#     'train_epochs': 200,
#     'update_obs': True,
#     'update_organ': False,
#     'update_list': ["PopulationEncoder", "DynamicModel"]
# }

# finetune compound
finetune_rnn_config_xs = {
    'rnn_size': 'XS',
    'modelstate_size': 256,
    'dynamic_model': {'hidden_dim': 512, 'rnn_num_layers': 4, 'layer_norm': True},
    'organ_dynamic_model': {'hidden_dim': 256, 'rnn_num_layers': 1, 'layer_norm': True},
    'compound_encoder': {'activation': 'silu', 'layers': 1, 'dist': None, 'node_size': 256, 'dropout': 0.1},
    'population_encoder': {'activation': 'silu', 'layers': 1, 'dist': None, 'node_size': 256, 'dropout': 0.1}, # 1/2
    'action_encoder': {'activation': 'silu', 'layers': 1, 'dist': None, 'node_size': 256, 'dropout': 0.1},
    'obs_encoder': {'activation': 'silu', 'layers': 1, 'dist': None, 'node_size': 256, 'dropout': 0.1},
    'obs_decoder': {'activation': 'silu', 'layers': 1, 'dist': None, 'node_size': 256, 'dropout': 0.1},
    'organ_encoder': {'activation': 'silu', 'layers': 1, 'dist': None, 'node_size': 256, 'dropout': 0.1},
    'organ_decoder': {'activation': 'silu', 'layers': 1, 'dist': None, 'node_size': 256, 'dropout': 0.1},
    'loss_scale': {'reconstruction': 1.0, 'consistency': 1, 'auc': 0, 'cmax': 0},    #altered by gys
    'train_mode': 'schedule',
    'train_seq_len': -1,
    'valid_seq_len': -1,
    'grad_clip_norm': 1000,
    'model_lr': 1e-4,
    'log_interval': 10,
    'save_interval': 10,
    'plot_interval': 10000,
    'batch_size': 512,
    'train_epochs': 200,
    'update_obs': True,
    'update_organ': False,
    'update_list': ["DynamicModel", "PopulationEncoder"]
}
# "CompoundEncoder", "PopulationEncoder", 

finetune_rnn_config_s = {
    'rnn_size': 'S',
    'modelstate_size': 512,
    'dynamic_model': {'hidden_dim': 512, 'rnn_num_layers': 4, 'layer_norm': True},
    'organ_dynamic_model': {'hidden_dim': 512, 'rnn_num_layers': 2, 'layer_norm': True},
    'compound_encoder': {'activation': 'silu', 'layers': 2, 'dist': None, 'node_size': 512, 'dropout': 0.1},
    'population_encoder': {'activation': 'silu', 'layers': 2, 'dist': None, 'node_size': 512, 'dropout': 0.1},
    'action_encoder': {'activation': 'silu', 'layers': 2, 'dist': None, 'node_size': 512, 'dropout': 0.1},
    'obs_encoder': {'activation': 'silu', 'layers': 2, 'dist': None, 'node_size': 512, 'dropout': 0.1},
    'obs_decoder': {'activation': 'silu', 'layers': 2, 'dist': None, 'node_size': 512, 'dropout': 0.1},
    'organ_encoder': {'activation': 'silu', 'layers': 2, 'dist': None, 'node_size': 512, 'dropout': 0.1},
    'organ_decoder': {'activation': 'silu', 'layers': 2, 'dist': None, 'node_size': 512, 'dropout': 0.1},
    'loss_scale': {'reconstruction': 1.0, 'consistency': 1.0, 'auc': 0.01, 'cmax': 0.8, 'cmin': 1.0, 'rollout': 1.2, 'L2': 0.1},
    'train_mode': 'auto-regression',
    'train_seq_len': -1,
    'valid_seq_len': -1,
    'grad_clip_norm': 1000,
    'model_lr': 1e-4,
    'log_interval': 100,
    'save_interval': 5,
    'plot_interval': 5,
    'batch_size': 512,
    'train_epochs': 100,
    'update_obs': False,
    'update_organ': False,
    'update_list': ["PopulationEncoder"],
    'segment_len': 32,
    'warmup_len': 5,
}

# finetune_rnn_config_m = {
#     'rnn_size': 'M',
#     'modelstate_size': 768,
#     'dynamic_model': {'hidden_dim': 768, 'rnn_num_layers': 4, 'layer_norm': True},
#     'organ_dynamic_model': {'hidden_dim': 768, 'rnn_num_layers': 2, 'layer_norm': True},
#     'compound_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
#     'population_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
#     'action_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
#     'obs_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
#     'obs_decoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
#     'organ_encoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
#     'organ_decoder': {'activation': 'silu', 'layers': 3, 'dist': None, 'node_size': 768, 'dropout': 0.1},
#     'loss_scale': {'reconstruction': 1.0, 'consistency': 1.0, 'auc': 0., 'cmax': 1.0},
#     'train_mode': 'schedule',
#     'train_seq_len': -1,
#     'valid_seq_len': -1,
#     'grad_clip_norm': 1000,
#     'model_lr': 1e-4,
#     'log_interval': 100,
#     'save_interval': 10,
#     'plot_interval': 10,
#     'batch_size': 512,
#     'train_epochs': 100,
#     'update_obs': True,
#     'update_organ': False,
#     'update_list': ["DynamicModel", "PopulationEncoder"]
# }