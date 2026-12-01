# Equity risk: Value-at-Risk and its backtest

**Question:** is a risk model that assumes normally distributed returns good enough for stocks, and which VaR method best predicts losses in a crisis?

**Status:** work in progress. The analysis of the return distribution and of volatility clustering is done; VaR/ES estimation and the backtest are next.

## Data

- Four US stocks from different sectors: **AAPL** (technology), **JPM** (banking), **XOM** (energy), **JNJ** (healthcare).
- Daily prices from 2018-01-01 to 2026-11-27 (the download end date is fixed to 2026-11-30, exclusive, so results are reproducible), downloaded with `yfinance` (`yf.download`, `auto_adjust=True`, so prices are adjusted for splits and dividends).
- Roughly 2,200 daily returns per stock. The sample includes the March 2020 crash.
- The analysis uses simple daily returns, `P_t / P_{t-1} - 1`.

## What has been done so far

### 1. Shape of the return distribution

| Stock | Excess kurtosis | Skewness |
|---|---|---|
| AAPL | 6.33 | 0.12 |
| JNJ | 7.88 | -0.23 |
| JPM | 13.22 | 0.31 |
| XOM | 5.09 | -0.04 |

Excess kurtosis is 0 for a normal distribution, so all four stocks have much heavier tails than normal. Skewness is close to zero, so the problem is in the tails, not asymmetry.

### 2. Extreme days (|return - mean| > 4 standard deviations)

| Stock | Days observed | Expected under normality |
|---|---|---|
| AAPL | 13 | about 0.14 |
| JNJ | 18 | about 0.14 |
| JPM | 16 | about 0.14 |
| XOM | 12 | about 0.14 |

That is roughly 90-130 times more extreme days than a normal model predicts. 43 of the 59 extreme days fall in 2020, mostly in March, so extreme days **cluster in time** (volatility clustering). The same dates appear across stocks, which points to market-wide shocks rather than company-specific events.

### 3. Histograms and QQ-plots against the normal distribution

Histograms of daily returns with the fitted normal density (logarithmic y axis):

![Histograms of returns](figures/histograms.png)

On this scale the observed tails lie orders of magnitude above the normal density, while the centre is fitted reasonably well.

QQ-plots against the normal distribution:

![QQ-plots of returns](figures/qqplots.png)

All four stocks show an S shape: the left end lies below the reference line and the right end above it. The curves bend away from the line at about two standard deviations from the mean, so both tails are heavier than normal.

### 4. Historical vs normal quantiles (daily returns)

| Stock | 5% historical | 5% normal | 1% historical | 1% normal |
|---|---|---|---|---|
| AAPL | -0.0293 | -0.0303 | -0.0499 | -0.0433 |
| JNJ | -0.0176 | -0.0200 | -0.0362 | -0.0286 |
| JPM | -0.0264 | -0.0287 | -0.0456 | -0.0410 |
| XOM | -0.0284 | -0.0304 | -0.0491 | -0.0433 |

At the 5% level the normal quantile is close to the historical one (slightly more pessimistic, by 3-12%). At the 1% level the normal model **underestimates the loss** by 11-27% (largest for JNJ). These two quantiles are, up to the sign, the 95% and 99% VaR, so a normal VaR at 99% understates risk.

### 5. Autocorrelation of returns and squared returns

I computed the autocorrelation for lags 1-20 and counted how many lags fall outside the 95% band `±1.96/sqrt(n)` (about ±0.04 for the full sample, about ±0.05 for the sample from 2021). For independent data about 1 of 20 lags would fall outside the band by chance.

| Stock | Returns, full sample | Returns, from 2021 | Squared returns, full sample | Squared returns, from 2021 |
|---|---|---|---|---|
| AAPL | 5 | 0 | 19 | 6 |
| JNJ | 9 | 1 | 19 | 2 |
| JPM | 11 | 2 | 20 | 4 |
| XOM | 5 | 1 | 20 | 8 |

- **Returns:** from 2021 the autocorrelation is at chance level, so the direction of returns is not predictable. The many significant lags in the full sample come from 2020. The band also assumes constant volatility, which does not hold here, so it is too narrow in the full sample.
- **Squared returns:** clearly autocorrelated, so the size of moves is predictable (volatility clustering). In the full sample the autocorrelation is large (up to about 0.4 for JPM at lag 1) and decays slowly over 20 days; after 2021 it is much weaker and lasts only a few days (mostly lags 1-4), and it is almost absent for JNJ.

Squared returns, full sample:

![Autocorrelation of squared returns, full sample](figures/acf_squared_full.png)

Squared returns, from 2021:

![Autocorrelation of squared returns, from 2021](figures/acf_squared_from_2021.png)

The strength of volatility clustering depends strongly on the market regime. A risk estimate based on the whole sample is therefore too low during a crisis and too high in quiet times, which motivates models whose volatility adapts to recent data (EWMA, rolling window).

## Limitations

- Only four stocks and one time period that includes an exceptional crash.
- The 1% quantile rests on about 22 observations per stock, so these numbers are noisy.
- The quantiles above are unconditional and in-sample; they ignore the volatility clustering visible in the data.
- The autocorrelation bands assume independent data and are only approximate here; Pearson autocorrelation of squared returns is sensitive to a few extreme days.

## Next steps

1. VaR and Expected Shortfall at 95% and 99%: historical, normal, EWMA, rolling window.
2. Backtest of VaR: number of exceedances vs expected, and the Kupiec test.

## How to run

```
pip install -r requirements.txt
python risk_analysis.py
```

The script downloads the price data itself, saves the figures to the `figures/` folder, and shows the plots one after another (close each plot window to continue).