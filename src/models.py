import torch
import torch.nn as nn
import torch.nn.functional as F


class Actor(nn.Module):
    def __init__(self, input_dim, num_assets):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_assets)
        )

    def forward(self, x):
        alpha = F.softplus(self.net(x)) + 1e-6
        return alpha


class Critic(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)


class Adversary(nn.Module):
    def __init__(self, input_dim, num_assets, epsilon=0.1):
        super().__init__()

        self.epsilon = epsilon

        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_assets)
        )

    def forward(self, x):
        return self.epsilon * torch.tanh(self.net(x))