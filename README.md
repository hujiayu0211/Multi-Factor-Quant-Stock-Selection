# Multi-Factor Quantitative Stock Selection & Backtesting

An end-to-end multi-factor stock-selection and backtesting pipeline that scores a
cross-section of equities from **eight factors** (value, quality, momentum, liquidity,
size, and three risk factors), combines them two ways (a linear IC-weighted composite and
a **LightGBM walk-forward** model), and evaluates everything with rank-IC, ICIR, factor
decay, and a monthly-rebalanced quantile backtest against a market benchmark. It runs on a
real **China A-share** panel of **498,893 stock-months across 5,546 firms (2015-2025, delisted
firms included)**, and is written so the same code runs on any market by swapping only the
ingest layer.

The central question: *once factors are cleanly built with point-in-time data and
industry/size neutralization, which style premia actually survive in the A-share cross-section,
and does a gradient-boosted combination add anything over a transparent linear composite?*

## Why A-shares, and why it generalizes

A-shares are used because clean, delisting-inclusive, point-in-time data is obtainable end to
end (see the data dictionary), which is exactly what a defensible factor study needs. The
market choice is **not** baked into the method. Every stage downstream of ingestion
(`factors -> evaluation -> models -> backtest`) operates on a market-agnostic panel with a
fixed schema `(date, code) x [factors, fwd_ret, industry, total_mv]`. Porting to Hong Kong,
US, or any other market means writing one new `build_panel` that emits that schema; nothing in
the factor, IC, model, or backtest code changes. A synthetic generator with a **known planted
factor structure** is included so the pipeline can be validated independently of any single
market's data.

## Data

The panel is assembled from licensed **CSMAR** exports. Because these sources cannot be
redistributed, raw vendor files are **not** included. The full ingestion code
([`src/ingest/`](src/ingest/)) and a field-level data dictionary
([`data/README.md`](data/README.md)) let anyone with CSMAR access rebuild the exact panel; a
synthetic sample ([`data/sample_synthetic.csv`](data/sample_synthetic.csv)) lets the code be
smoke-tested without it.

| Raw table | Provides |
|---|---|
| `TRD_Mnth` monthly return / market value | forward return, ln(market cap) size, turnover liquidity, 12-1 momentum |
| `FS_Combas` / `FS_Comins` / `FS_Comscfi` | book, earnings, sales, operating cash flow, gross profitability, leverage |
| `FI_T5` financial indicators | ROA, ROE |
| `STK_MKT_STKBTAL` 250-day risk factors | return volatility, market beta, idiosyncratic risk |
| `STK_LISTEDCOINFOANL` | level-1 industry, listing date, ST / delisting state |
| `TRD_Index` (000300) | CSI 300 benchmark |

Sample construction (transparent filters in `src/ingest/build_panel.py`): consolidated
statements only, drop financials, drop contemporaneous ST/*ST firm-years, require 6 months
since listing and a valid next-month return, winsorize every factor at the 1st/99th
percentiles.

## Point-in-time: why annual reports on a statutory lag

CSMAR financial-statement tables carry the accounting period-end but not a usable
first-announcement date (the only date field is an error-correction date that is over 90%
empty). Rather than align on the period-end, which leaks future information, fundamentals use
**annual reports only** and become available at the **statutory disclosure deadline** (end of
April of the following year). A fiscal-year `Y` report is used from `Y+1-04-30` until the next
one replaces it. This is deliberately conservative: real disclosures are earlier, so no factor
value can ever be computed from a report the market had not yet seen. Aligning on the
period-end instead would inflate every IC below.

## Factor validity (real panel)

Rank IC is Spearman correlation between each neutralized factor and the forward 1-month return,
computed per month over 131 cross-sections.

| Factor | mean IC | ICIR | t-stat | IC>0 |
|---|---|---|---|---|
| liquidity (turnover) | **-0.086** | -0.75 | -8.56 | 24% |
| low volatility | **0.067** | 0.46 | 5.29 | 70% |
| value | **0.055** | 0.56 | 6.04 | 72% |
| size | **-0.048** | -0.27 | -3.14 | 37% |
| low beta | 0.020 | 0.16 | 1.88 | 62% |
| idiosyncratic vol | 0.015 | 0.13 | 1.52 | 63% |
| quality | 0.008 | 0.09 | 0.99 | 56% |
| momentum | -0.005 | -0.05 | -0.58 | 50% |

![Factor IC](figures/factor_ic.png)

The cross-section is led by a strong negative **turnover** effect (high-turnover, speculative
names underperform), a **small-cap** premium, and positive **low-volatility** and **value**
premia, all several-sigma significant. **Momentum is absent** (IC indistinguishable from zero),
consistent with the well-documented reversal tendency of the A-share market rather than the
momentum continuation seen in US equities. Quality is weak on its own. Factor decay curves
(`figures/factor_decay.png`) show the surviving premia weakening monotonically with horizon.

## Composite models: linear vs LightGBM

Both models take the same neutralized factors. The linear composite weights factors by their
**trailing 12-month ICIR** (past information only). The LightGBM model is trained **walk-forward**
(rolling 36-month window, out-of-sample prediction each month), so no future data enters any
score. The composite IC is the IC of the model's own score.

| Composite | mean IC | ICIR | annual IR | IC>0 |
|---|---|---|---|---|
| Linear (ICIR-weighted) | **0.089** | 0.65 | 2.24 | 80% |
| LightGBM (walk-forward) | 0.076 | **0.72** | **2.49** | **83%** |

The two are close, and the difference is honest rather than dramatic: the linear composite has
the higher raw IC, while LightGBM is **more stable** (higher ICIR, higher hit rate) because it
exploits factor interactions the linear model cannot. That stability shows up in the backtest.

## Backtest (monthly rebalance, cap-weighted quintiles, vs CSI 300)

| Strategy | Ann. return | Ann. vol | Sharpe | Max DD | Info ratio |
|---|---|---|---|---|---|
| Linear top quintile | 14.8% | 16.7% | **0.88** | -23% | 0.82 |
| LightGBM top quintile | 13.8% | 21.2% | 0.65 | -29% | 0.78 |
| Linear long-short (Q5-Q1) | 11.2% | 16.8% | 0.67 | -31% | - |
| LightGBM long-short (Q5-Q1) | 14.8% | 15.9% | **0.93** | **-21%** | - |
| CSI 300 benchmark | 7.2% | 23.2% | 0.31 | -53% | - |

![Top-quintile cumulative](figures/cumulative_topq.png)
![Long-short cumulative](figures/cumulative_long_short.png)

Both composites beat the CSI 300 on return and Sharpe with roughly half the drawdown. The
long-only ranking favours the **linear** composite (Sharpe 0.88); the market-neutral long-short
favours **LightGBM** (Sharpe 0.93, smallest drawdown), whose top factor splits by importance are
turnover, idiosyncratic volatility, and beta. Which model to prefer depends on the mandate, and
neither result is the inflated Sharpe a leaky pipeline would produce.

## Repository layout

```
run.py                     end-to-end pipeline (real data via --raw/--cache, else synthetic)
config.yaml                universe, factor, model, backtest parameters
src/
  ingest/schema.py         CSMAR column names, universe/PIT constants
  ingest/build_panel.py    raw CSMAR -> point-in-time factor panel
  data_generator.py        synthetic panel with a known planted structure
  factors.py               winsorize, z-score, industry+size neutralization
  evaluation/metrics.py    rank IC, ICIR, t-stat, factor decay
  models.py                linear IC-weighted + LightGBM walk-forward
  backtest.py              quantile portfolios, benchmark-relative metrics
data/README.md             field-level data dictionary
figures/, outputs/         generated figures and JSON/CSV results
tests/test_pipeline.py     smoke tests (planted-factor recovery, no look-ahead)
```

## Running

```bash
pip install -r requirements.txt

# smoke test on synthetic data (no licensed data needed)
python run.py

# real panel from CSMAR exports laid out per data/README.md
python run.py --raw /path/to/csmar_exports

pytest -q
```

Python 3.12. The synthetic run recovers the planted factors and serves as an executable check
that the IC, neutralization, walk-forward, and backtest logic are correct before any real data
is attached.

## Known limitations

- Fundamentals are annual-frequency on a statutory lag; a true first-announcement date (from a
  separate CSMAR disclosure-timeliness table) would tighten interim-quarter timing.
- Liquidity uses monthly turnover; a daily Amihud measure needs a daily turnover export.
- Backtest costs are not modelled; the long-short figures are gross of transaction costs and
  A-share short-sale constraints, so they read as a factor-spread diagnostic rather than an
  executable strategy.

## Author

Jiayu Hu — hujiayu211@gmail.com

## License

Released under the [MIT License](LICENSE). The code may be freely used, modified, and
distributed. Note that the underlying CSMAR data is licensed and is **not** covered by this
license or included in the repository; rebuilding the panel requires your own CSMAR access.
