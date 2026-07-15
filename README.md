# RAPTOR-RL: Robust Adversarial Portfolio Training via Optimization and Reinforcement Learning

PORTFOLIO OPTIMISATION ENGINE 

## Overview

This project implements a reinforcement learning framework for portfolio allocation under adversarial market conditions.

The objective is to learn portfolio policies that remain stable when asset returns are perturbed by an adversarial agent. The framework models a min-max optimization problem where a portfolio agent and an adversarial network interact during training to improve robustness.

The approach combines reinforcement learning, adversarial training, and financial portfolio theory to study decision making under uncertainty.

## Key Objectives

- Develop a portfolio allocation environment based on historical asset returns
- Train an Actor-Critic agent that outputs portfolio weights using a Dirichlet distribution
- Introduce an adversarial network that perturbs market returns
- Implement min-max training between the portfolio agent and adversary
- Evaluate robustness under normal and adversarial scenarios

## Methodology

The framework consists of two interacting agents:

Portfolio Agent:
- Actor-Critic reinforcement learning architecture
- Generates portfolio weights subject to allocation constraints
- Optimizes long-term cumulative returns

Adversarial Agent:
- Neural network that perturbs asset returns
- Attempts to degrade portfolio performance
- Encourages robust policy learning

Training follows a min-max optimization procedure where:

- The portfolio agent maximizes reward
- The adversary maximizes portfolio loss

This interaction improves stability and robustness of learned strategies.

## Repository Structure

```
raptor-rl/
│── src/
│     train.py
│     environment.py
│     models.py
│
│── data/
│     all_stocks.csv
│
│── results/
│
│── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Place `all_stocks.csv` in the project root directory and run:

```bash
python src/train.py
```

Results and training outputs are saved in the `results` folder.

## Applications

- Robust portfolio optimization
- Algorithmic trading research
- Adversarial machine learning in finance
- Risk-sensitive reinforcement learning
- Quantitative asset management

## Author

Vishal K  
BITS Pilani Hyderabad  
Finance | Machine Learning | Quantitative Finance Enthusiast
