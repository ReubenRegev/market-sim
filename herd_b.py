import numpy as np
import random
from market import autocorr
import os
import matplotlib.pyplot as plt

a = 0.005      # chance herding turns on
b = 0.045      # chance herding turns off
LIQUIDITY = 3000
T = 10000
N = 1000

os.makedirs("plots", exist_ok=True)

returns = []
herding = False

for t in range(T):
    if herding:
        if random.random() < b:
            herding = False
    elif random.random() < a:
        herding = True

    p = 0.15 if herding else 0
    s = random.choice([-1, 1])
    p_ind = (1 + p * s) / 2          # chance each trader buys

    decisions = []                   # reset every step
    for i in range(N):
        if random.random() < p_ind:
            decisions.append(1)
        else:
            decisions.append(-1)

    D = sum(decisions)
    returns.append(D / LIQUIDITY)

# everything below runs once, after the loop
returns = np.array(returns)
mu = np.mean(returns)
sigma = np.std(returns)
excess_kurtosis = np.mean(((returns - mu) / sigma) ** 4) - 3

lags = range(1, 101)
c_abs = [autocorr(np.abs(returns), lag) for lag in lags]

print("Excess kurtosis:", excess_kurtosis)
print("C(1) of r:", autocorr(returns, 1))
print("C(1) of |r|:", c_abs[0])

lam = 1 - a - b
theory = [c_abs[0] * lam ** (lag - 1) for lag in lags]

plt.figure()
plt.plot(lags, c_abs, label="Simulation")
plt.plot(lags, theory, label="Exponential decay")
plt.axhline(0, color="black", linewidth=0.5)
plt.title("Autocorrelation of |r|, experiment B")
plt.xlabel("Lag (steps)")
plt.ylabel("C")
plt.ylim(-0.1, 1)
plt.legend()
plt.savefig("plots/herd_b_abs.png")
plt.close()