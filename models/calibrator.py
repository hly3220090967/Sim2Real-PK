import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualCalibrator(nn.Module):
    """
    输入: 
      - y_pred: (B, T-1, D_obs)  你当前的 ObsDecoder 输出（通常 D_obs=1）
      - pop_embed: (B, H)        population 的嵌入（时间不变）
    输出:
      - delta: (B, T-1, D_obs)   小幅校正量
    """
    def __init__(self, pop_embed_dim, obs_dim=1, bottleneck=64, hidden=128, corr_scale=10, dropout=0.0):
        super().__init__()
        self.pop_proj = nn.Linear(pop_embed_dim, bottleneck)
        self.mlp = nn.Sequential(
            nn.Linear(bottleneck + obs_dim, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, obs_dim),
        )
        # 为了稳定，限制校正幅度
        self.corr_scale = corr_scale

    def forward(self, y_pred, pop_embed):
        # y_pred: (B,T-1,obs_dim)
        # pop_embed: (B,H)
        pop_feat = self.pop_proj(pop_embed)                 # (B, bottleneck)
        pop_rep  = pop_feat.unsqueeze(1).expand(-1, y_pred.size(1), -1)  # (B,T-1,bottleneck)
        x = torch.cat([y_pred, pop_rep], dim=-1)            # (B,T-1,bottleneck+obs_dim)
        delta = torch.tanh(self.mlp(x)) * self.corr_scale   # 约束在 [-corr_scale, +corr_scale]
        return delta
