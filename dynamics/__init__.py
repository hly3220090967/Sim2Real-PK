from .rnn_world_model import RNNWorldModel
from .rnn_world_model_finetune_backup3 import RNNWorldModel_finetune
from .rnn_world_model_finetune_calibrator import RNNWorldModel_finetune_calibrator
from .rnn_world_model_time_aware_linear import RNNWorldModel_linear
from .rnn_world_model_time_aware import RNNWorldModelTimeAware
from .rnn_world_model_time_aware_finetune import RNNWorldModelTimeAwareFinetune
from .rnn_world_model_time_aware_residue import RNNWorldModelTimeAwareResidue

# from .trf_world_model import TRFWorldModel

WORLD_MODEL = {
    'RNN': RNNWorldModelTimeAware,
    # 'RNN': RNNWorldModel,
    'RNN-finetune' : RNNWorldModelTimeAwareFinetune,
    'RNN-residue' : RNNWorldModelTimeAwareResidue,
    'RNN_finetune_calibrator': RNNWorldModel_finetune_calibrator,
    'RNN-linear': RNNWorldModel_linear,
    # 'RNN-time':RNNWorldModelTimeAware,
    # 'TRF': TRFWorldModel
}