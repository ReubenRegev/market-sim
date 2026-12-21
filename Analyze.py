import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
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