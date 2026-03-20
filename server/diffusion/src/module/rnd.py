import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RND(object):
    def __init__(self, state_dim, device=torch.device('cuda')):
        self.device = device
        self.target_network = TargetNet(state_dim).to(self.device)
        self.predict_network = PredictNet(state_dim).to(self.device)
        self.optimizer  = torch.optim.Adam(self.predict_network.parameters(), lr=2e-4)
        self.name = 'rnd'

        for param in self.target_network.parameters():
            param.requires_grad = False
    
    def cal_prediction_error(self, inputs):
        inputs = inputs.float().to(self.device)
        with torch.no_grad():
            target_features = self.target_network(inputs)
        pred_features = self.predict_network(inputs)
        error = ((pred_features - target_features) ** 2).mean(dim=1)
        return error
    

class TargetNet(nn.Module):
    def __init__(self, num_inputs, hidden_size=128):
        super(TargetNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(num_inputs, hidden_size), nn.LeakyReLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, inputs):
        x = inputs
        target_feature = self.net(x)
        return target_feature


class PredictNet(nn.Module):
    def __init__(self, num_inputs, hidden_size=128):
        super(PredictNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(num_inputs, hidden_size), nn.LeakyReLU(),
            nn.Linear(hidden_size, hidden_size), nn.LeakyReLU(),
            nn.Linear(hidden_size, hidden_size), nn.LeakyReLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.train()

    def forward(self, inputs):
        x = inputs
        predict_feature = self.net(x)
        return predict_feature
    
