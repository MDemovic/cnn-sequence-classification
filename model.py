import torch
import torch.nn as nn

class LambdaLayer(nn.Module):
    def __init__(self, func):
        super().__init__()
        self.func = func
    
    def forward(self, x):
        return self.func(x)

def create_model():
    # No sigmoid at the end, evaluation handles this by itself
    return nn.Sequential(
        LambdaLayer(lambda x: x.unsqueeze(1)),
        nn.Conv1d(1, 8, 5, padding=2),
        nn.ReLU(),
        nn.Conv1d(8, 16, 7, dilation=4, padding=12),
        nn.ReLU(),
        nn.Conv1d(16, 32, 9, dilation=8, padding=32),
        nn.ReLU(),
        nn.Conv1d(32, 32, 11, dilation=16, padding=64),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
        LambdaLayer(lambda x: x.view(x.size(0), -1)),
        nn.Linear(32, 1)
    )