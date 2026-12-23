import numpy as np
import random
import statistics
N=1000
LIQUIDITY=3000
T=10000
BASE_PRICE=100

total_returns=[]

def market_sim(steps, people):
    for i in range(steps):
        trader_list=[]
        for i in range (people):
            if random.randint(0,1)==0:
                trader_list.append(-1)
            else:
                trader_list.append(1)
        D=sum(trader_list)        
        total_returns.append(D/LIQUIDITY)
    return total_returns
returns = np.array(market_sim(T, N))
prices = BASE_PRICE * np.exp(np.cumsum(returns))
"""def autocorr(x, lag):
    mean=statistics.mean(x)
    variance=np.var(x)
    bleh=[]
    diflist=[]
    for i in range (len(x)):
        diflist.append(x[i]-mean)
    for i in range(len(diflist) - lag):
        ind=diflist[i]
        new=diflist[i+lag]
        bleh.append(ind*lag)
    return ((statistics.mean(bleh))/variance)"""
def autocorr(x, lag):
    x = np.array(x, dtype=float)
    diflist = x - np.mean(x)
    bleh = []
    for i in range(len(x) - lag):
        bleh.append(diflist[i] * diflist[i + lag])
    return np.mean(bleh) / np.var(x)

print(autocorr([3, 3, 3, 1, 1, 1], 1))
