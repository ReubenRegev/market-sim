import numpy as np
import random
from market import autocorr
import os
import matplotlib.pyplot as plt
LIQUIDITY=3000
T=10000
N=1000

os.makedirs("plots", exist_ok=True)

for p in [0, 0.01, 0.05, 0.1]:
    returns=[]                       # reset for each p
    s=1
    for t in range(T):
        decisions = []
        p_ind = (1 + p * s) / 2          # chance each trader buys

        for i in range(N):
            if random.random() < p_ind:
                decisions.append(1)
            else:
                decisions.append(-1)

        D = sum(decisions)
        returns.append(D / LIQUIDITY)

        if D > 0:                        # copy the last majority
            s = 1
        elif D < 0:
            s = -1

    returns = np.array(returns)
    mu = np.mean(returns)
    sigma = np.std(returns)
    excess_kurtosis = np.mean(((returns - mu) / sigma) ** 4) - 3

    print("p =", p)
    print("Excess kurtosis:", excess_kurtosis)
    print("C(1) of r:", autocorr(returns, 1))
    print("C(1) of |r|:", autocorr(np.abs(returns), 1))

    lags = range(1, 101)
    c_abs = [autocorr(np.abs(returns), lag) for lag in lags]

    plt.figure()
    plt.plot(lags, c_abs)
    plt.axhline(0, color="black", linewidth=0.5)
    plt.title(f"Autocorrelation of |r|, p = {p}")
    plt.xlabel("Lag (steps)")
    plt.ylabel("C")
    plt.ylim(-0.1, 0.5)
    plt.savefig(f"plots/herd_abs_p{p}.png")
    plt.close()