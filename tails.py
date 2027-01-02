import math
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def tail(r):
    z = np.sort(np.abs((r - np.mean(r)) / np.std(r)))
    prob = 1 - np.arange(1, len(z) + 1) / len(z)
    return z[:-1], prob[:-1]

# simulation returns (saved by herd_c.py)
sim = np.load("returns_c.npy")

# NASDAQ daily log returns
df = pd.read_csv("data/NASDAQCOM.csv")
prices = df["NASDAQCOM"].dropna().to_numpy()
nasdaq = np.diff(np.log(prices))

x_s, p_s = tail(sim)
x_n, p_n = tail(nasdaq)

# normal curve for comparison
x = np.linspace(0.1, 5, 200)
normal = [math.erfc(v / math.sqrt(2)) for v in x]

plt.figure()
plt.loglog(x_s, p_s, label="Simulation C")
plt.loglog(x_n, p_n, label="NASDAQ")
plt.loglog(x, normal, "--", label="Normal")
plt.xlim(0.1, 20)
plt.ylim(5e-5, 1)
plt.title("Tails of returns")
plt.xlabel("z (standard deviations)")
plt.ylabel("P(Z > z)")
plt.legend()

os.makedirs("plots", exist_ok=True)
plt.savefig("plots/tails.png")
plt.show()