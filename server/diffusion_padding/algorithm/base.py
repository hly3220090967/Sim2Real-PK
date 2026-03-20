from abc import abstractmethod
import torch

class BaseAlgorithm(object):
    def __init__(self, 
                 normalizer, 
                 device=torch.device('cuda')) -> None:
        self.normalizer = normalizer
        # self.feature_dim = self.normalizer.feature_dim

        self.device = device


    @abstractmethod
    def update(self, data, mask):
        pass

    @abstractmethod
    def generate(self, batch_num):
        pass

    


