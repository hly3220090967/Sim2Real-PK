import torch
import torch.nn as nn
import numpy as np

class Generator(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Generator, self).__init__()

        def block(in_feat, out_feat, normalize=True):
            layers = [nn.Linear(in_feat, out_feat)]
            if normalize:
                layers.append(nn.BatchNorm1d(out_feat, 0.8))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(input_dim, 128, normalize=False),
            *block(128, 256),
            *block(256, 256),
            nn.Linear(256, output_dim),
            nn.Tanh()
        )

        self._init_net()
    
    def _init_net(self):
        for layer in self.modules():
            if isinstance(layer, torch.nn.Linear):
                nn.init.orthogonal_(layer.weight)

    def forward(self, z):
        x = self.model(z)
        return x


class AuxGenerator(nn.Module):
    def __init__(self, input_dim, output_dim, code_dim=1):
        super().__init__()

        def block(in_feat, out_feat, normalize=True):
            layers = [nn.Linear(in_feat, out_feat)]
            if normalize:
                layers.append(nn.BatchNorm1d(out_feat, 0.8))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.input_embed = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.code_embed = nn.Sequential(
            nn.Linear(code_dim, 128),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.model = nn.Sequential(
            *block(256, 256),
            *block(256, 256),
            nn.Linear(256, output_dim),
            nn.Tanh()
        )

        self._init_net()
    
    def _init_net(self):
        for layer in self.modules():
            if isinstance(layer, torch.nn.Linear):
                nn.init.orthogonal_(layer.weight)

    def forward(self, z, code):
        x = self.input_embed(z)
        code = self.code_embed(code)
        x = torch.cat([x, code], dim=1)
        x = torch.FloatTensor(np.random.normal(0, 0.1, x.shape)).to('cuda:0')+x
        x = self.model(x)

        return x
