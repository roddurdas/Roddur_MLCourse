"""Conditional NAF with the released embedding and current zuko/lampe APIs."""
import torch
from torch import nn
from lampe.nn import ResMLP
from zuko.flows import NAF
from .settings import LOWER, UPPER

class SoftClip(nn.Module):
    def forward(self, x):
        return x / (1 + abs(x / 100))

class Estimator(nn.Module):
    def __init__(self, bins, compact=False):
        super().__init__()
        self.compact = compact
        self.bins = bins
        self.embedding = nn.Sequential(SoftClip(), ResMLP(
            bins, 64, hidden_features=([64,64] if compact else [512]*2+[256]*3+[128]*5),
            activation=nn.ELU))
        self.flow = NAF(16, 64, transforms=3,
                        hidden_features=([64,64] if compact else [512]*5), activation=nn.ELU)
        self.register_buffer('center', torch.tensor((LOWER+UPPER)/2, dtype=torch.float32))
        self.register_buffer('scale', torch.tensor((UPPER-LOWER)/2, dtype=torch.float32))

    def forward(self, theta, x):
        return self.flow(self.embedding(x)).log_prob((theta-self.center)/self.scale) - self.scale.log().sum()

    def sample(self, x, n):
        return self.flow(self.embedding(x)).sample((n,))*self.scale+self.center

def load(path, device='cpu'):
    state = torch.load(path, map_location=device, weights_only=False)
    model = Estimator(state['bins'], state['compact']).to(device)
    model.load_state_dict(state['model'])
    model.eval()
    return model, state
