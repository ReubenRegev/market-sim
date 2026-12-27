import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import market 
from market import returns, prices, autocorr
returns = np.array(returns)
mu = np.mean(returns)
sigma = np.std(returns)
excess_kurtosis = np.mean(((returns - mu) / sigma) ** 4) - 3

print("Standard deviation:", sigma)
print("Excess kurtosis:", excess_kurtosis)

# Plot 1: price over time
plt.figure()
plt.plot(prices)
plt.title("Price over time")
plt.xlabel("Step")
plt.ylabel("Price")
plt.savefig("price.png")

# Plot 2: return histogram with normal curve
plt.figure()
plt.hist(returns, bins=50, density=True, label="Simulation")
x = np.linspace((np.array(returns)).min(), returns.max(), 500)
normal = np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
plt.plot(x, normal, label="Normal curve")
plt.yscale("log")
plt.title("Distribution of returns")
plt.xlabel("Log return")
plt.ylabel("Density (log scale)")
plt.legend()
plt.savefig("histogram.png")

plt.show()
os.makedirs("plots", exist_ok=True)

df = pd.read_csv("data/NASDAQCOM.csv", parse_dates=["observation_date"])
df = df.dropna()
print(df.head())
print(df.dtypes)
for scale in ["linear", "log"]:
    plt.figure()
    plt.plot(df["observation_date"], df["NASDAQCOM"])
    plt.yscale(scale)
    plt.title(f"NASDAQ price ({scale})")
    plt.savefig(f"plots/price_{scale}.png")
    plt.close()
df["r"] = np.log(df["NASDAQCOM"] / df["NASDAQCOM"].shift(1))
df = df.dropna()

plt.figure()
plt.plot(df["observation_date"], df["r"], linewidth=0.5)
plt.title("Daily log returns")
plt.xlabel("Date")
plt.ylabel("NASDAQ Composite")
plt.savefig("plots/returns.png")
plt.close()
mu = df["r"].mean()
sigma = df["r"].std()
x = np.linspace(df["r"].min(), df["r"].max(), 1000)
bell = np.exp(-(x - mu)**2 / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi))

for scale in ["linear", "log"]:
    plt.figure()
    plt.hist(df["r"], bins=200, density=True)
    plt.plot(x, bell)
    plt.yscale(scale)
    if scale == "log":
        plt.ylim(1e-3, 100)
    plt.savefig(f"plots/hist_{scale}.png")
    plt.close()

big = np.abs(df["r"] - mu) > 4 * sigma
print("Days:", len(df), " Beyond 4 sigma:", big.sum())

lags = range(1, 101)

for name, data in [("Simulation", returns), ("NASDAQ", df["r"])]:
    c_r = [autocorr(data, lag) for lag in lags]
    c_abs = [autocorr(np.abs(data), lag) for lag in lags]

    plt.figure()
    plt.plot(lags, c_r, label="r")
    plt.plot(lags, c_abs, label="|r|")
    plt.axhline(0, color="black", linewidth=0.5)
    plt.title(f"{name} autocorrelation")
    plt.xlabel("Lag (steps or days)")
    plt.ylabel("C")
    plt.ylim(-0.1, 0.5)
    plt.legend()
    plt.savefig(f"plots/autocorr_{name}.png")
    plt.close()