# The normal distribution fits the central part of returns quite well, and at the 5% level its
# quantile is close to the historical one (slightly more pessimistic). In the tails it is too
# optimistic: at 1% the historical quantile is 11-27% worse, and the worst daily losses are
# 2-3 times larger than the normal model allows. So a normal VaR at 99% would underestimate risk.


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
import warnings
import os
from scipy import stats
from scipy.stats import norm
from statistics import NormalDist
warnings.filterwarnings("ignore", message=".*inplace.*")
os.makedirs("figures", exist_ok=True)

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

#print(simple_returns_mean, simple_returns_std, log_returns_mean, log_returns_std)

# my guess is that kurtosis will be positive, meaning that the tail of the distribution will be thicker and returns will more often be
# further away from the mean than it would be in normal distribution. I'd expect dozens of days, where  |r − μ| > 4σ.
kurtosis = simple_returns.kurt()
skewness = simple_returns.skew()
#print(f'kurtosis:{kurtosis}')
#print(f'skewness:{skewness}')

# I expect the days to be somewhere related, even grouped in some 'harsh days', like during covid-19 pandemic
mask = abs(simple_returns-simple_returns_mean) > 4*simple_returns_std
extreme_days = prices[mask].count()
days = {t: mask.index[mask[t]] for t in mask.columns}
#print(f'extreme days:{extreme_days}')
#print(days)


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
fig.savefig("figures/histograms.png", dpi=150)
#plt.show()


fig, axes = plt.subplots(2, 2, figsize=(10, 8))

for ax, t in zip(axes.flatten(), simple_returns.columns):
    r = simple_returns[t].dropna()
    stats.probplot(r, dist="norm", plot=ax)
    ax.set_title(t)

plt.tight_layout()
fig.savefig("figures/qqplots.png", dpi=150)
#plt.show()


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
#print(table.round(4))

# Forecast: for returns I expect 2-3 of 20 lags outside the band, because we saw, that the days of big drops were related
# For squared returns I expect 10 of 20 lags outside the band, because big moves often implies volatility over the next days

lags = range(1, 21)
acf = {}
for t in simple_returns.columns:
    r = simple_returns[t]
    acf[t] = {
        "returns": [r.autocorr(lag=k) for k in lags],
        "squared": [(r**2).autocorr(lag=k) for k in lags]
    }

n = len(simple_returns)
band = 1.96 / np.sqrt(n)
for t in acf.keys():
    for key in ('returns', 'squared'):
        significant = np.abs(np.array(acf[t][key])) > band
        #print(t, key, significant.sum())

# results of simple returns are really surprising, let's check, if it stays the same without the pandemic

no_covid = simple_returns.loc['2021-01-01':]
new_n = len(no_covid)
new_acf = {}
for t in no_covid.columns:
    new_r = no_covid[t]
    new_acf[t] = {
        "returns": [new_r.autocorr(lag=k) for k in lags],
        "squared": [(new_r**2).autocorr(lag=k) for k in lags]
    }

new_band = 1.96 / np.sqrt(new_n)
for t in new_acf.keys():
    for key in ('returns', 'squared'):
        new_significant = np.abs(np.array(new_acf[t][key])) > new_band
        #print(t, key, new_significant.sum())


def plot_squared_acf(acf_dict, band, title, filename ):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, t in zip(axes.flatten(), acf_dict.keys()):
        ax.bar(lags, acf_dict[t]['squared'])
        ax.axhline(band, color='red', linestyle='--')
        ax.axhline(-band, color='red', linestyle='--')
        ax.set_title(t)
        ax.set_xlabel('lag')
    fig.suptitle(title)
    plt.tight_layout()
    fig.savefig(filename, dpi=150)
    #plt.show()

plot_squared_acf(acf, band, 'Squared returns ACF, full sample', 'figures/acf_squared_full.png')
plot_squared_acf(new_acf, new_band, 'Squared returns ACF, from 2021', 'figures/acf_squared_from_2021.png')

# Autocorrelation of returns is at chance level after 2021, so the direction of returns is not predictable.
# Squared returns, however, are clearly autocorrelated, so the size of moves is. The strength depends
# on the period: in 2020 volatility stayed high for weeks, after 2021 the effect lasts only a few days.
# Therefore a risk estimate from the whole sample is too low during a crisis and too high in quiet times.

def var_es(r, alpha, method):
    if method == 'hist':
        q = np.quantile(r, 1 - alpha)
        var = -q
        es = -r[r <= q].mean()
    elif method == 'norm':
        z = norm.ppf(1 - alpha)
        var = -(r.mean() + r.std() * z)
        es = -r.mean() + r.std() * norm.pdf(z) / (1 - alpha)
    else: raise ValueError('Method must be in {hist, norm}')
    return var, es

method = ['hist', 'norm']
alpha = [0.95, 0.99]
wiersze = []

for kol in simple_returns.columns:
    for m in method:
        for a in alpha:
            v, es = var_es(simple_returns[kol], a, m)
            wiersze.append({'spolka': kol, 'metoda': m, 'alpha': a,
                        'VaR': v, 'ES': es})

tab = pd.DataFrame(wiersze)
print(tab)
os.makedirs('results', exist_ok=True)
tab.to_csv('results/var_es_table.csv', index=False)

























