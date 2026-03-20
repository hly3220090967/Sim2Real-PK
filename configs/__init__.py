from .rnn_config import *
from .trf_config import *

CONFIG = {
    'pretrain-RNN-XS': pretrain_rnn_config_xs,
    'pretrain-RNN-S': pretrain_rnn_config_s,
    'pretrain-RNN-M': pretrain_rnn_config_m,
    'finetune-RNN-finetune-XS': finetune_rnn_config_xs,
    'finetune-RNN-finetune-S': finetune_rnn_config_s,
    'finetune-RNN-finetune-M': finetune_rnn_config_m,
    'finetune-RNN-residue-M': finetune_rnn_config_m_residue,
    'finetune-RNN-M-calibrator': finetune_rnn_config_m_calibrator,
    'finetune-RNN-linear-M': finetune_rnn_config_m_linear,
    'finetune-RNN-linear-S': finetune_rnn_config_s_linear
}