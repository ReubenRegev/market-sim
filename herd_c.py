import numpy as np
import random
from market import autocorr
import os
import statistics
import matplotlib.pyplot as plt
def run(seed):
    a = 0.005      # chance herding turns on
    b = 0.045      # chance herding turns off
    LIQUIDITY = 3000
    T = 10000
    N = 1000

    os.makedirs("plots", exist_ok=True)
    threshold=95
    returns = []
    D=0
    random.seed(seed)
    for t in range(T):
        chance = 0.99 if abs(D) > threshold else 0.002
        herding = random.random() < chance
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
    
    return returns, excess_kurtosis, c_abs
    """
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
    plt.close()"""
kurtosis_list=[]
autocorr_list=[]
autocorr_r_list=[]
for i in range(10):
    r, kurtosis, _=run(i)
    _,_,blehber= run(i)
    kurtosis_list.append(kurtosis)
    autocorr_list.append(blehber[0])
    autocorr_r_list.append(autocorr(r, 1))
sd_k= np.std(kurtosis_list, ddof=1)
sd_a= np.std(autocorr_list, ddof=1)
sd_r= np.std(autocorr_r_list, ddof=1)
print ("The mean of the Kurtosis list for version C is: "+ str(statistics.mean(kurtosis_list)))
print ("The mean of the Autocorrelation list for version C is: "+str(statistics.mean(autocorr_list)))
print ("The mean of C(1) of r for version C is: "+str(statistics.mean(autocorr_r_list)))
se_k= (sd_k/(len(kurtosis_list)**.5))
se_a= (sd_a/(len(autocorr_list)**.5))
se_r= (sd_r/(len(autocorr_r_list)**.5))
print ("The SE of the Kurtosis list for version C is: "+ str(se_k))
print ("The SE of the Autocorrelation list for version C is: "+ str(se_a))
print ("The SE of C(1) of r for version C is: "+ str(se_r))
np.save("returns_c.npy", run(0)[0])