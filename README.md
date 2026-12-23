# VaR backtest: is a normal risk model enough for stocks?

I compare historical, normal and EWMA Value-at-Risk (VaR) at 95% and 99% on four US stocks
(AAPL, JPM, XOM, JNJ; daily data 2018-2026) and count how often daily losses exceed the
VaR forecast. At 95% all methods are close to the expected 5%. At 99% every method fails,
exceeding VaR about 1.6 to 2 times more often than the expected 1%. Returns have heavy tails
(excess kurtosis 5-13) and volatility clusters, so a 250-day window reacts too slowly in a
crisis, while EWMA reacts fast but still assumes a normal tail.

## Key findings

- The normal model understates tail risk: the 1% quantile of the data is 11-27% worse than
  the normal one.
- Exceedances cluster in turbulent periods (about 30% in 2020 alone for JPM and XOM) and are
  more frequent when recent volatility is above its 250-day level (AAPL: 0.2% / 2.0% / 3.4%
  for low / medium / high ratio, expected 1%).
- EWMA removes this dependence, but for JNJ and JPM it moves the failures to periods after
  calm (JNJ: 2.8% when recent volatility is low), and it does not reduce the total number of
  exceedances at 99%.
- After dividing returns by the EWMA volatility, the 1% quantile is between -2.7 and -2.9
  (normal: -2.33): volatility is tracked, the shape of the tail is not.

## Repository structure

- `risk_analysis.py`: the full analysis (data download, VaR/ES, rolling and EWMA backtests, plots)
- `results/`: tables as CSV (VaR/ES, exceedances by method, volatility-ratio buckets, tail check)
- `figures/`: all plots used in this README

## Data

- Stocks: AAPL, JPM, XOM, JNJ (four sectors).
- Daily prices from Yahoo Finance via `yfinance` (`auto_adjust=True`, so prices are adjusted
  for splits and dividends), 2018-01-01 to 2026-11-27.
- Simple daily returns `r_t = P_t / P_{t-1} - 1`.
- Backtest sample: 1988 days (the first 250 days are needed to build the first rolling estimate).

## Methods

- **Static VaR and Expected Shortfall (ES)** on the full sample, historical and normal.
- **Rolling window:** VaR for day `t` from the previous 250 days only (shifted by one day,
  no look-ahead); historical quantile or normal `mean + z * std`.
- **EWMA:** `sigma_t^2 = 0.94 * sigma_{t-1}^2 + 0.06 * r_{t-1}^2`, zero mean, normal quantile.
- **Exceedance:** a day with `r_t < -VaR_t`. A well-calibrated model has `n * (1 - alpha)`
  of them (19.9 at 99%, 99.4 at 95% for n = 1988).
- **z-score:** `(exceedances - expected) / sqrt(n * alpha * (1 - alpha))`. This is an
  approximate measure that assumes independent exceedances, not a formal test.
- **Volatility ratio:** `std(last 20 days) / std(last 250 days)`, used to split days into
  buckets (below 0.8, 0.8-1.2, above 1.2) and see when exceedances happen.

## Results

### 1. Returns are not normal (stage 1)

Excess kurtosis is 5-13. About 73% of the days with a return beyond 4 standard deviations fall
in 2020. At the 1% level the historical quantile is 11-27% worse than the normal one. Squared
returns are strongly autocorrelated: volatility clusters.

![Histograms](figures/histograms.png)

*Histograms of daily returns (log scale on the y-axis). The orange curve is a fitted normal distribution.*

![QQ plots](figures/qqplots.png)

*QQ plots against the normal distribution. Points far from the red line mean heavier tails than normal.*

![ACF of squared returns](figures/acf_squared_full.png)

*Autocorrelation of squared returns (full sample). The slow decay shows volatility clustering.*

### 2. Exceedances of the rolling VaR (n = 1988)

| Stock | 95% hist | 95% norm | 95% EWMA | 99% hist | 99% norm | 99% EWMA |
|---|---|---|---|---|---|---|
| AAPL | 110 | 101 | 93 | 29 | 36 | 39 |
| JNJ | 108 | 86 | 108 | 30 | 35 | 40 |
| JPM | 109 | 97 | 105 | 34 | 47 | 46 |
| XOM | 106 | 106 | 105 | 32 | 43 | 37 |
| expected | 99.4 | 99.4 | 99.4 | 19.9 | 19.9 | 19.9 |

At 95% every cell is within 1.4 standard deviations of the expected count. At 99% every cell
is more than 2 standard deviations above it. Summed over the four stocks at 99%:
historical 125, normal 161, EWMA 162, expected 79.5. Differences between stocks are within
sampling noise.

![AAPL rolling historical VaR 99%](figures/aapl_var_hist_99.png)

*AAPL daily returns and the rolling 250-day historical VaR at 99%. Red dots are exceedances.*

### 3. When do exceedances happen?

- They cluster in turbulent periods: for JPM and XOM about 30% of the exceedances fall in 2020 alone.
- They are more frequent when recent volatility is above its 250-day level. Historical 99% VaR,
  number of exceedances by volatility ratio (days with ratio > 1.2 are only 18-20% of all days):

| Stock | ratio < 0.8 | 0.8 - 1.2 | ratio > 1.2 | total |
|---|---|---|---|---|
| AAPL | 2 | 14 | 13 | 29 |
| JNJ | 5 | 12 | 13 | 30 |
| JPM | 7 | 13 | 14 | 34 |
| XOM | 2 | 13 | 17 | 32 |

For AAPL this is an exceedance rate of 0.22% / 2.01% / 3.36% per bucket (expected 1%).

### 4. EWMA

EWMA reacts within days to a crisis. In March 2020 its VaR moves from about -4% to -14% in
three weeks, while the 250-day windows stay between -3% and -7%. It still records five
exceedances for AAPL during the onset of the crash (two in late February, three in March).
After the peak EWMA decays within weeks; the historical window stays at its crisis level for
the rest of the year.

![VaR comparison, AAPL, 2020](figures/aapl_var_comparison_2020.png)

*AAPL, February-June 2020: historical, normal and EWMA VaR at 99%. Red dots mark EWMA exceedances.*

EWMA removes the dependence on the volatility ratio, but for JNJ and JPM the failures move to
calm periods instead (EWMA, 99% exceedance rate by ratio bucket, expected 1%):

| Stock | ratio < 0.8 | 0.8 - 1.2 | ratio > 1.2 |
|---|---|---|---|
| AAPL | 1.66% | 2.16% | 2.33% |
| JNJ | 2.79% | 1.72% | 0.85% |
| JPM | 2.46% | 2.46% | 1.65% |
| XOM | 1.92% | 1.71% | 2.13% |

The total number of exceedances at 99% does not fall. After dividing returns by the EWMA
volatility, the 1% quantile of the standardised returns is between -2.7 and -2.9 for all four
stocks (normal: -2.33): the volatility is tracked, the shape of the tail is not.

| Stock | 1% quantile | excess kurtosis |
|---|---|---|
| AAPL | -2.79 | 3.07 |
| JNJ | -2.91 | 6.70 |
| JPM | -2.88 | 5.79 |
| XOM | -2.69 | 1.08 |

## Limitations and next steps

- No formal tests yet: Kupiec (frequency) and Christoffersen (independence) are planned.
  The z-scores above are approximate and assume independent exceedances, which is not the
  case (exceedances cluster).
- Only four stocks; differences between them are within sampling noise.
- The standardised quantiles are estimated on the same sample they are evaluated on.
  A version that uses only past data (filtered historical simulation) is a natural extension.
- Possible extensions: GARCH (mean reversion of volatility), Expected Shortfall backtest,
  more stocks and asset classes.

## How to run

```
pip install -r requirements.txt
python risk_analysis.py
```

The script downloads prices (needs internet), writes tables to `results/` and figures
to `figures/`. All numbers above come from `results/` and the output of the script.
