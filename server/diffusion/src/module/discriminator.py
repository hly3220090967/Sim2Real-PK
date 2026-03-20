import torch
import torch.nn as nn
import torch.nn.functional as F


class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super(Discriminator, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

        self._init_net()
    
    def _init_net(self):
        for layer in self.modules():
            if isinstance(layer, torch.nn.Linear):
                nn.init.orthogonal_(layer.weight)

    def forward(self, x):
        x = self.model(x)
        x = torch.clip(x, 0.1, 0.9)

        return x


class AuxDiscriminator(nn.Module):
    def __init__(self, input_dim, code_dim=1):
        super().__init__()

        self.feature_embed = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.code_embed = nn.Sequential(
            nn.Linear(code_dim, 256),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.model = nn.Sequential(
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

        self._init_net()
    
    def _init_net(self):
        for layer in self.modules():
            if isinstance(layer, torch.nn.Linear):
                nn.init.orthogonal_(layer.weight)

    def forward(self, x, code):
        x = self.feature_embed(x)
        code = self.code_embed(code)
        x = torch.cat([x, code], dim=1)
        x = self.model(x)
        x = torch.clip(x, 0.1, 0.9)

        return x


