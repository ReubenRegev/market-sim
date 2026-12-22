import numpy as np
import random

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
returns= market_sim(T,N)
prices=BASE_PRICE*np.exp(np.cumsum(returns))
