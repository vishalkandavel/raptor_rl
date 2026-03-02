import torch
import numpy as np


class PortfolioEnv:
    def __init__(self, returns, window=20, max_steps=200, rho=0.5):
        self.returns = returns
        self.window = window
        self.max_steps = max_steps
        self.rho = rho

        self.T, self.N = returns.shape

    def _get_state(self):
        window_data = self.returns[self.t-self.window:self.t]

        mean = window_data.mean(dim=0)
        std = window_data.std(dim=0)
        last = window_data[-1]

        return torch.cat([mean, std, last])

    def reset(self):
        self.start_t = np.random.randint(self.window, self.T - self.max_steps - 1)
        self.t = self.start_t
        self.steps = 0
        return self._get_state()

    def step(self, action, delta):

        r = self.returns[self.t]
        r_adv = r + delta

        portfolio_return = torch.dot(action, r_adv)
        portfolio_return = torch.clamp(portfolio_return, min=-0.99)

        utility = -torch.exp(-self.rho * portfolio_return)

        self.t += 1
        self.steps += 1

        done = self.steps >= self.max_steps or self.t >= self.T - 1

        next_state = None if done else self._get_state()

        return next_state, utility, done