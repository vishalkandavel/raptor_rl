import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from env import PortfolioEnv
from models import Actor, Critic, Adversary


def load_returns(path):
    data = pd.read_csv(path)

    price_matrix = data.pivot(index="date", columns="Name", values="close")
    price_matrix = price_matrix.dropna(axis=1)

    returns = np.log(price_matrix / price_matrix.shift(1)).dropna()

    return torch.tensor(returns.values, dtype=torch.float32)


def evaluate_policy(actor, env, adversary=None, steps=200):

    state = env.reset()
    done = False

    wealth = 0.0
    wealth_curve = []

    step_count = 0

    while not done and step_count < steps:

        s = state.unsqueeze(0)

        with torch.no_grad():
            alpha = actor(s)
            dist = torch.distributions.Dirichlet(alpha)
            action = dist.sample()

            if adversary is not None:
                delta = adversary(s).squeeze()
            else:
                delta = torch.zeros_like(env.returns[0])
        next_state, reward, done = env.step(
            action.squeeze(),
            delta
        )

        r_real = env.returns[env.t - 1]
        portfolio_return = torch.dot(action.squeeze(), r_real)
        portfolio_return = torch.clamp(portfolio_return, min=-0.99)

        wealth += torch.log(1 + portfolio_return).item()
        wealth_curve.append(wealth)

        state = next_state
        step_count += 1

    return wealth_curve


def train(adversarial=True):

    returns = load_returns("all_stocks.csv")

    N = returns.shape[1]
    WINDOW = 20
    EPISODES = 250
    GAMMA = 0.95

    env = PortfolioEnv(returns, window=WINDOW)

    input_dim = 3 * N

    actor = Actor(input_dim, N)
    critic = Critic(input_dim)
    adversary_net = Adversary(input_dim, N)

    actor_opt = torch.optim.Adam(actor.parameters(), 1e-3)
    critic_opt = torch.optim.Adam(critic.parameters(), 5e-4)
    adv_opt = torch.optim.Adam(adversary_net.parameters(), 1e-4)

    wealth_history = []
    entropy_history = []

    for episode in range(EPISODES):

        state = env.reset()
        done = False

        log_wealth = 0.0
        entropies = []

        while not done:

            s = state.unsqueeze(0)

            # Adversary Update
            if adversarial:

                for p in actor.parameters():
                    p.requires_grad = False
                for p in adversary_net.parameters():
                    p.requires_grad = True

                alpha_det = actor(s).detach()
                dist_det = torch.distributions.Dirichlet(alpha_det)
                action_det = dist_det.sample()

                delta = adversary_net(s)

                r = env.returns[env.t]
                r_adv = r + delta.squeeze()

                portfolio_return = torch.dot(action_det.squeeze(), r_adv)
                portfolio_return = torch.clamp(portfolio_return, min=-0.99)

                utility = -torch.exp(-env.rho * portfolio_return)
                adv_loss = -utility

                adv_opt.zero_grad()
                adv_loss.backward()
                adv_opt.step()

                for p in actor.parameters():
                    p.requires_grad = True
                for p in adversary_net.parameters():
                    p.requires_grad = False

            # Actor
            alpha = actor(s)
            dist = torch.distributions.Dirichlet(alpha)
            action = dist.sample()

            entropy = dist.entropy().mean()
            entropies.append(entropy.item())

            delta_fixed = adversary_net(s).detach() if adversarial else torch.zeros(N)

            next_state, reward, done = env.step(
                action.squeeze(),
                delta_fixed.squeeze()
            )

            # Wealth tracking
            r_real = env.returns[env.t - 1]
            portfolio_return_real = torch.dot(action.squeeze(), r_real)
            portfolio_return_real = torch.clamp(portfolio_return_real, min=-0.99)
            log_wealth += torch.log(1 + portfolio_return_real).item()

            value = critic(s)

            if not done:
                next_value = critic(next_state.unsqueeze(0)).detach()
            else:
                next_value = torch.zeros(1)

            td_target = reward + GAMMA * next_value
            td_error = td_target - value

            #  Critic Update 
            critic_loss = td_error.pow(2).mean()

            critic_opt.zero_grad()
            critic_loss.backward()
            critic_opt.step()

            #  Actor Update 
            log_prob = dist.log_prob(action)
            actor_loss = -log_prob * td_error.detach() - 0.001 * entropy

            actor_opt.zero_grad()
            actor_loss.backward()
            actor_opt.step()

            state = next_state

        wealth_history.append(log_wealth)
        entropy_history.append(np.mean(entropies))

        if (episode + 1) % 10 == 0:
            print(f"Episode {episode+1} | Wealth {log_wealth:.4f}")
    return actor, adversary_net, wealth_history, entropy_history
    
if __name__ == "__main__":

    print("Training baseline...")
    actor_base, _, wealth_base, _ = train(adversarial=False)

    print("Training RAPTOR...")
    actor_adv, adversary_net, wealth_adv, entropy = train(adversarial=True)

    print("Evaluating policies...")
    returns = load_returns("all_stocks.csv")

    base_normal = evaluate_policy(actor_base, PortfolioEnv(returns), adversary=None)
    base_attack = evaluate_policy(actor_base, PortfolioEnv(returns), adversary=adversary_net)

    adv_normal = evaluate_policy(actor_adv, PortfolioEnv(returns), adversary=None)
    adv_attack = evaluate_policy(actor_adv, PortfolioEnv(returns), adversary=adversary_net)



    plt.figure(figsize=(10,5))
    plt.plot(base_attack, label="Baseline under attack")
    plt.plot(adv_attack, label="RAPTOR under attack")
    plt.plot(base_normal, "--", label="Baseline normal")
    plt.plot(adv_normal, "--", label="RAPTOR normal")
    plt.legend()
    plt.title("Policy Robustness Comparison")
    plt.grid(True)
    plt.savefig("results/robustness_comparison.png")
    plt.show()