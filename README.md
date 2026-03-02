\# Robust Adversarial Portfolio Training with Reinforcement Learning (RAPTOR-RL)



This project implements a reinforcement learning framework for portfolio allocation under adversarial market conditions.



The goal is to learn portfolio policies that remain stable when asset returns are perturbed by an adversarial agent.



Main components:



\- Portfolio environment based on historical returns

\- Actor-Critic policy with Dirichlet portfolio weights

\- Adversarial network that perturbs returns

\- Min-max training between portfolio agent and adversary

\- Evaluation under normal and adversarial conditions



\## How to run



Place `all\_stocks.csv` in the project root and run:



python src/train.py



Results are saved in the `results` folder.



\## Author



Vishal K  

BITS Pilani Hyderabad

Finance | Machine Learning | Quantitative Finance Enthusiast

