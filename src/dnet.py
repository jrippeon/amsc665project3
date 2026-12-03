import numpy as np
import torch
import torch.nn as nn



class DNet(nn.Module):
    def __init__(self, width, depth, n, d):
        '''
        D is the input dimension, d the output dimension
        '''
        super().__init__()
        layers= [nn.Linear(n, width), nn.ReLU()]
        for _ in range(depth-1):
            layers += [nn.Linear(width, width), nn.ReLU()]
        layers += [nn.Linear(width, d)]
        self.network= nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)