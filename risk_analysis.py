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
            wiersze.append({'Stock': kol, 'Method': m, 'Alpha': a,
                        'VaR': v, 'ES': es})

tab = pd.DataFrame(wiersze)
#print(tab)
os.makedirs('results', exist_ok=True)
tab.to_csv('results/var_es_table.csv', index=False)

# Perfect model would make 1% of the days exceed VaR at 99%. Because of heavier tails
# and our results (AAPL's historical VaR at 99% sits at ~5% daily loss, while normal one sits at ~4.33%,
# I'd guess that 2.2% of the days will exceed our limit using normal method, while 1.8% using historical one.
# Obviously, because of the highest autocorrelation of squared returns and big moves, highest number of those days will be in 2020.

aapl_ret = simple_returns['AAPL'].dropna()

def rolling_var(r, alpha, method, window=250):
    if method == 'hist':
        q = r.rolling(window).quantile(1-alpha)
        var = -q
        var = var.shift(1)
    elif method == 'norm':
        z = norm.ppf(1 - alpha)
        mean = r.rolling(window).mean()
        std = r.rolling(window).std()
        var = -(mean + std * z)
        var = var.shift(1)
    else: raise ValueError('Method must be in {hist, norm}')
    return var

def exceed(r,var):
    ok = var.notna()
    mask = r[ok] < -var[ok]
    return mask

var_hist = rolling_var(aapl_ret, 0.99, 'hist')
mask_h   = exceed(aapl_ret, var_hist)
#print(mask_h.sum(), len(mask_h), mask_h.mean(), mask_h.groupby(mask_h.index.year).sum())

var_norm = rolling_var(aapl_ret, 0.99, 'norm')
mask_n   = exceed(aapl_ret, var_norm)
#print(mask_n.sum(), len(mask_n), mask_n.mean(), mask_n.groupby(mask_n.index.year).sum())

# Result: hist 29/1988 = 1.46%, norm 36/1988 = 1.81%; worst year 2020 (7 and 10).
# Direction right, magnitude overestimated by ~20%; ratio between methods predicted well.


# In my opinion JNJ will exceed both 95% and 99% VaR more often than AAPL. 1st and 5th quantile of JNJ's daily returns are higher
# (meaning smaller loss), so it is easier to hit lower levels especially during crisis.
# We also see that the biggest difference between 99% normal and historical VaR is also the for JNJ.
# My prediction for most exceeded days: JNJ > AAPL > XOM > JPM.


wiersze2 = []
for kol in simple_returns.columns:
    for m in method:
        for a in alpha:
            var = rolling_var(simple_returns[kol].dropna(), a, m)
            mask = exceed(simple_returns[kol].dropna(), var)
            wiersze2.append({'Stock': kol, 'Method': m, 'Alpha' : a, 'Exceedances number': mask.sum(),
                            'Number of days': len(mask), 'Percentage': mask.mean()})

tab2 = pd.DataFrame(wiersze2)
#print(tab2)

# Result: 95% hist 106-110, norm 86-106 (expected ~99); 99% hist 29-34, norm 35-47 (expected ~20).
# Prediction JNJ > AAPL > XOM > JPM not confirmed: at 99% JPM and XOM had the most.

wiersze3 = {}
for kol in ['JPM', 'XOM']:
    for m in method:
        var = rolling_var(simple_returns[kol].dropna(), 0.99, m)
        mask = exceed(simple_returns[kol].dropna(), var)
        wiersze3[(kol, m)] = mask.groupby(mask.index.year).sum()
yrs = pd.concat(wiersze3,axis=1)
#print(yrs)

# Result (99%): 2020 has ~30% of all exceedances in each column (10/34, 15/47, 10/32, 13/43), expected ~2.5 per year.
# 2021 is below expected (JPM norm: 0); XOM 2026: 7 hist, 10 norm.

yrs.to_csv('results/exceed_by_year_jpm_xom.csv')


r = simple_returns['AAPL'].dropna()
var = rolling_var(r, 0.99, 'hist')
mask = exceed(r, var)
daty = mask[mask].index

fig, ax = plt.subplots()
ax.plot(r.index, r, lw = 0.5, label = 'AAPL daily return')
ax.plot(var.index, -var, lw = 1.2, color = 'black', label = '-VaR 99% (hist)')
ax.scatter(daty, r.loc[daty], color = 'red')
ax.set_xlabel('Date')
ax.set_ylabel('simple return')
ax.legend()
plt.title('AAPL: daily returns and rolling historical VaR 99%')
fig.tight_layout()
fig.savefig('figures/aapl_var_hist_99.png', dpi=150, bbox_inches='tight')
#plt.show()




# In days with ratio > 1.2 I expect around 3% rate of exceedances of 99% VaR.
# Great model would give us 1%, however we've seen previously that our model
# tends to overvalue a longer period of time in comparison to shorter one.


def vol_ratio(r, short = 20, long = 250):
    ratio = r.rolling(short).std() / r.rolling(long).std()
    ratio = ratio.shift(1)
    return ratio

ratio = vol_ratio(aapl_ret)
koszyki = pd.cut(ratio,[0, 0.8, 1.2, np.inf])
var = rolling_var(aapl_ret, 0.99, 'hist')
exc = exceed(aapl_ret, var)
wyniki = exc.groupby(koszyki, observed = False).agg(['size', 'sum', 'mean'])
#print(wyniki)

# Result (AAPL, hist 99%): exceedance rate 0.22% / 2.01% / 3.36% for ratio <0.8 / 0.8-1.2 / >1.2 (expected 1%).
# Rate rises with ratio, but the middle bucket also exceeds (14 of 29): vol-ratio does not explain everything.


wiersze4 = {}
for kol in simple_returns.columns:
    ratio = vol_ratio(simple_returns[kol])
    koszyki = pd.cut(ratio, [0, 0.8, 1.2, np.inf])
    var = rolling_var(simple_returns[kol], 0.99, 'hist')
    exc = exceed(simple_returns[kol], var)
    wyniki = exc.groupby(koszyki, observed=False).agg(['size', 'sum', 'mean'])
    wiersze4[kol] = wyniki
tab4 = pd.concat(wiersze4)
tab4['udzial_dni'] = tab4['size'] / tab4.groupby(level=0)['size'].transform('sum')
tab4.to_csv('results/vol_ratio_buckets.csv')

def ewma_var(r, alpha, lam = 0.94):
    sigma_sq = r.pow(2).ewm(alpha = 1-lam, adjust = False).mean().shift(1)
    sigma = np.sqrt(sigma_sq)
    var_t = -sigma * norm.ppf(1 - alpha)
    return var_t

# For AAPL stock, I expect less exceedances than 29 for hist and 36 for norm method.
# I'd guess it is somewhere around 24. By that, percentage rate with ratio > 1.2
# should be less than 3%. I suspect 1.5%.

var_okno = rolling_var(aapl_ret, 0.99, 'hist')
var_ewma = ewma_var(aapl_ret, 0.99)
var_ewma = var_ewma.where(var_okno.notna())

r_ewma_test = pd.Series([0.01, -0.05, 0.02])
#print(r_ewma_test.pow(2).ewm(alpha=1-0.94, adjust=False).mean())

#print(var_ewma.notna().sum())
exc = exceed(aapl_ret, var_ewma)
#print(exc.groupby(exc.index.year).sum())
#print(exc.sum(), len(exc))

# Result (AAPL, EWMA 0.94, 99%): 39 exceedances (1.96%); forecast 24 (20-30) not confirmed.
# More than rolling hist (29) and norm (36).

ratio = vol_ratio(aapl_ret)
koszyki = pd.cut(ratio,[0, 0.8, 1.2, np.inf])
var = rolling_var(aapl_ret, 0.99, 'hist')
exc_ewma = exceed(aapl_ret, var_ewma)
wyniki = exc_ewma.groupby(koszyki, observed = False).agg(['size', 'sum', 'mean'])
#print(wyniki)

sigma_ewma = var_ewma / (-norm.ppf(1 - 0.99))
z_std = aapl_ret / sigma_ewma
#print(z_std.quantile(0.01), z_std.kurt())

# EWMA by ratio bucket: 1.66% / 2.16% / 2.33% (window hist: 0.22% / 2.01% / 3.36%); dependence on ratio mostly gone.
# Forecast "below 3%" for ratio > 1.2 confirmed (2.33%); "about 1.5%" not.

# Standardized returns r / sigma_ewma (AAPL): 1% quantile -2.79 (normal: -2.33), excess kurtosis 3.07.
# EWMA tracks volatility, but tails of standardized returns are still fatter than normal.

a = [0.95, 0.99]
methods2 = ['hist', 'norm', 'ewma']

wiersze5 = []
var_check = rolling_var(aapl_ret, 0.99, 'hist')
for kol in simple_returns.columns:
    for m in methods2:
        for a in alpha:
            if m == 'hist':
                var = rolling_var(simple_returns[kol], a, 'hist')
            elif m == 'norm':
                var = rolling_var(simple_returns[kol], a, 'norm')
            elif m == 'ewma':
                var = ewma_var(simple_returns[kol], a, lam = 0.94)
            else: raise ValueError('Method must be in {hist, norm, ewma}')

            var = var.where(var_check.notna())
            exc = exceed(simple_returns[kol], var)
            wiersze5.append({'Stock': kol, 'Method': m, 'Alpha': a,
 'Exceedances number': exc.sum(), 'Number of days': len(exc), 'Percentage': exc.mean()})

tab5 = pd.DataFrame(wiersze5)
tab5['Expected'] = tab5['Number of days'] * (1 - tab5['Alpha'])
tab5['SD'] = np.sqrt(tab5['Number of days'] * (1 - tab5['Alpha']) * tab5['Alpha'])
tab5['z'] = (tab5['Exceedances number'] - tab5['Expected']) / tab5['SD']
tab5.round(4).to_csv('results/var_methods_comparison.csv', index = False)

# Result (EWMA vs window): 95%: all three methods within |z| < 1.4 (expected 99.4 per stock).
# 99%: all fail (z > 2); sum over 4 stocks: hist 125, norm 161, ewma 162, expected 79.5.
# EWMA has more exceedances than hist for all 4 stocks; vs window norm the difference is within noise.

wiersze6 = {}
for kol in simple_returns.columns:
    ratio = vol_ratio(simple_returns[kol])
    koszyki = pd.cut(ratio, [0, 0.8, 1.2, np.inf])
    var_ewma = ewma_var(simple_returns[kol], 0.99).where(var_check.notna())
    exc_ewma = exceed(simple_returns[kol], var_ewma)
    wyniki = exc_ewma.groupby(koszyki, observed=False).agg(['size', 'sum', 'mean'])
    wiersze6[kol] = wyniki
tab6 = pd.concat(wiersze6)
tab6['udzial_dni'] = tab6['size'] / tab6.groupby(level=0)['size'].transform('sum')
#print(tab6)
tab6.to_csv('results/vol_ratio_buckets_ewma.csv')

# Result (EWMA, 99%, 4 stocks): dependence on ratio mostly gone. Bucket ratio > 1.2: fewer exceedances than window hist
# (AAPL 13->9, JNJ 13->3, JPM 14->6, XOM 17->8), but ratio < 0.8: more (2->15, 5->23, 7->21, 2->13).
# JNJ and JPM reversed: highest rate after calm periods (2.8%, 2.5%).

# Forecast (EWMA tail check, standardized returns r / sigma_ewma, 1% quantile):
# AAPL is not an exception; for JNJ, JPM, XOM I expect the 1% quantile between -2.6 and -2.9
# (normal: -2.33, AAPL: -2.79). Reason: At the level 1% model underestimates the loss for every stock.

wyniki7 = []
for kol in simple_returns.columns:
    var_ewma = ewma_var(simple_returns[kol], 0.99).where(var_check.notna())
    sigma_ewma = var_ewma / (-norm.ppf(1 - 0.99))
    z_std = simple_returns[kol] / sigma_ewma
    wyniki7.append({'Stock': kol, 'Quantile 1%': z_std.quantile(0.01), 'Excess kurtosis': z_std.kurt()})


tab7 = pd.DataFrame(wyniki7)
tab7.to_csv('results/emwa_tail_check.csv', index = False)

# Result (EWMA tail check, standardized, 1% quantile): AAPL -2.79, JNJ -2.91, JPM -2.88, XOM -2.69 (normal: -2.33).
# Forecast: JPM and XOM inside -2.6 ; -2.9, JNJ just outside (-2.91); "AAPL not an exception" confirmed (differences <= 0.12).
# All four are 15-25% further out than the normal multiplier; kurtosis differs a lot (XOM 1.1, AAPL 3.1, JPM 5.8, JNJ 6.7).

var_h = rolling_var(aapl_ret, 0.99, 'hist')
var_n = rolling_var(aapl_ret, 0.99, 'norm')
var_e = ewma_var(aapl_ret, 0.99).where(var_check.notna())
period = slice('2020-02-01','2020-06-30')
a_returns = aapl_ret[period]
var_h = var_h[period]
var_n = var_n[period]
var_e = var_e[period]
exc_e = exceed(a_returns, var_e)

filtr = exc_e[exc_e].index

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(a_returns.index, a_returns, lw=0.6, color='grey', label='AAPL daily return')
ax.plot(var_h.index, -var_h, lw=1.2, label='-VaR 99% hist')
ax.plot(var_n.index, -var_n, lw=1.2, label='-VaR 99% norm')
ax.plot(var_e.index, -var_e, lw=1.5, label='-VaR 99% EWMA')
ax.scatter(filtr, a_returns.loc[filtr], color='red', zorder=3, label='EWMA exceedance')
ax.set_xlabel('Date'); ax.set_ylabel('simple return')
ax.set_ylabel("return / VaR")
ax.set_title('AAPL, Feb-Jun 2020: rolling hist, rolling normal and EWMA VaR 99%')
ax.legend(fontsize=9, loc="lower left")
ax.tick_params(labelsize=9)
fig.tight_layout()
fig.savefig('figures/aapl_var_comparison_2020.png', dpi=150, bbox_inches='tight')



















































