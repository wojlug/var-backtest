# The normal distribution fits the central part of returns quite well, and at the 5% level its
# quantile is close to the historical one (slightly more pessimistic). In the tails it is too
# optimistic: at 1% the historical quantile is 11-27% worse, and the worst daily losses are
# 2-3 times larger than the normal model allows. So a normal VaR at 99% would underestimate risk.


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
import warnings
from scipy import stats
from statistics import NormalDist
warnings.filterwarnings("ignore", message=".*inplace.*")

stox = yf.download(['AAPL','JPM','XOM','JNJ'],
                   start = "2018-01-01", end="2026-11-30", auto_adjust=True)

# auto_adjust=True: historical prices are adjusted for stock splits and dividends,
# so a change in 'Close' reflects the full return to an investor (total return)

prices = stox.loc[:,'Close']
prices.to_csv('prices.csv')

def returns(df):
    return df.pct_change()


### in my opinion highest fluctuations will be AAPL, lowest JPM. Daily avg return closest to 0.01%
simple_returns = returns(prices).dropna()
log_returns = np.log(simple_returns+1)

simple_returns_mean = simple_returns.mean()
simple_returns_std = simple_returns.std()

log_returns_mean = log_returns.mean()
log_returns_std = log_returns.std()

print(simple_returns_mean, simple_returns_std, log_returns_mean, log_returns_std)

# my guess is that kurtosis will be positive, meaning that the tail of the distribution will be thicker and returns will more often be
# further away from the mean than it would be in normal distribution. I'd expect dozens of days, where  |r − μ| > 4σ.
kurtosis = simple_returns.kurt()
skewness = simple_returns.skew()
print(f'kurtosis:{kurtosis}')
print(f'skewness:{skewness}')

# I expect the days to be somewhere related, even grouped in some 'harsh days', like during covid-19 pandemic
mask = abs(simple_returns-simple_returns_mean) > 4*simple_returns_std
extreme_days = prices[mask].count()
days = {t: mask.index[mask[t]] for t in mask.columns}
print(f'extreme days:{extreme_days}')
print(days)


fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, t in zip(axes.flatten(), simple_returns.columns):
    r = simple_returns[t].dropna()
    mu, sigma = r.mean(), r.std()
    ax.hist(r, bins=50, density=True)
    ax.set_yscale('log')
    x = np.linspace(r.min(), r.max(), 500)
    pdf = 1/(sigma*np.sqrt(2*np.pi)) * np.exp(-(x-mu)**2/(2*sigma**2))
    ax.plot(x, pdf)

    ax.set_title(t)

plt.tight_layout()
plt.show()


fig, axes = plt.subplots(2, 2, figsize=(10, 8))

for ax, t in zip(axes.flatten(), simple_returns.columns):
    r = simple_returns[t].dropna()
    stats.probplot(r, dist="norm", plot=ax)
    ax.set_title(t)

plt.tight_layout()
plt.show()


results = {}
for t in simple_returns.columns:
    r = simple_returns[t].dropna()
    mu, sigma = r.mean(), r.std()
    results[t] = {
        "5% data": r.quantile(0.05),
        "5% normal": NormalDist(mu, sigma).inv_cdf(0.05),
        "1% data": r.quantile(0.01),
        "1% normal": NormalDist(mu, sigma).inv_cdf(0.01)
    }


table = pd.DataFrame(results).T
print(table.round(4))