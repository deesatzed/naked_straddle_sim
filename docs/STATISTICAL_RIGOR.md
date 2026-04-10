# Statistical Rigor — What the Literature Says

## Sources

Based on academic literature review (Bailey & Lopez de Prado 2014, Harvey & Liu 2015, Lopez de Prado 2018, Pardo 2008, Sinclair 2020, Israelov & Nielsen 2014, Jurek & Stafford 2015):

---

## Sample Size: Worse Than We Initially Estimated

Our initial estimate was ~350 trades. The literature says that's insufficient for short premium strategies.

### Why short premium needs MORE samples

Short premium return distributions have:
- Negative skewness: -2 to -8
- Excess kurtosis: 10-50+
- Autocorrelated losses (cluster in regime breaks)

The Bailey & Lopez de Prado MinTRL (Minimum Track Record Length) formula:

```
MinTRL = 1 + (1 - skew * SR + ((kurtosis - 1)/4) * SR^2) * (z_alpha / SR)^2
```

For a typical short premium profile (skew = -3, kurtosis = 20, SR per trade = 0.10):
- Naive estimate: ~384 trades
- Skew/kurtosis adjusted: **1,900 - 3,100 trades**
- That's 5-8x more than the naive formula

### What this means for our design

| Scenario | Trades Needed | Our Design |
|---|---|---|
| Naive (normal returns) | ~400 | Phase 2 with 15 stocks covers this |
| Skew-adjusted (conservative) | ~1,900 | Phase 2 with 15 stocks, 6 years = ~2,500 trades. Marginal. |
| Harvey & Liu t-stat > 3.0 | ~2,500+ | Phase 2 barely sufficient. May need 20+ stocks or longer period |

**Action:** Phase 2 should target 20 stocks (not 15) to ensure ~3,000 trades. Or extend backtest to 2017-2025 (8 years) if options data quality allows.

---

## Backtest Period: Longer Than 5 Years

Our initial spec said 2020-2025 (5 years). The literature recommends:

- **Minimum:** 10 years (captures one full bull-bear cycle)
- **Recommended:** 15-20 years (captures 2008 GFC + multiple regimes)
- **Must include:** Feb 2018 (Volmageddon), March 2020 (COVID VIX 82), 2008 GFC, 2022 rate hike cycle

### Revised backtest design

```
Phase 1 (LOW only, engine validation):
  Period: 2020-2025 (6 years, sufficient for mechanics)
  Purpose: Validate engine works, not prove profitability
  
Phase 2 (multi-asset, statistical proof):
  Period: 2010-2025 (15 years) - if options chain data available
  Fallback: 2015-2025 (10 years) - more realistic data availability
  Must include: 2018 Volmageddon, 2020 COVID, 2022 bear
  Stocks: 20 across sectors
  Expected trades: 20 stocks * 2/month * 120 months = ~4,800 trades
  Statistical power: Strong even with skew adjustment
```

**Data constraint:** Full options chain data with strikes/IV is realistically available from ~2010 via ORATS/ThetaData. Pre-2010 requires index-level approximation.

---

## Metrics: Must Use the Right Ones

Standard Sharpe ratio is MISLEADING for short premium because it treats negative skew as if it were symmetric risk.

### Required metrics (not optional — all must be reported)

**Primary (always report):**

| Metric | Why | Target |
|---|---|---|
| **Sortino Ratio** | Only penalizes downside; correct for negative skew | > 2.0 good |
| **CVaR 99%** (Expected Shortfall) | Average loss in worst 1% of cases; captures tail risk | Report in $ and % |
| **Maximum Drawdown** | Worst peak-to-trough; the survival metric | < 15% |
| **Calmar Ratio** | Return / Max DD; "what did I earn for worst pain?" | > 1.0 |
| **Profit Factor** | Gross profits / Gross losses | > 1.5 |

**Secondary (important context):**

| Metric | Why |
|---|---|
| **All four moments** (mean, variance, skew, kurtosis) | Characterize the full distribution |
| **Win rate + Average win / Average loss** | Together these define expectancy |
| **Expectancy per trade** | (WR * AvgWin) - (LR * AvgLoss) — the core "edge" |
| **Time-under-water** | How long to recover from worst drawdown |
| **Omega Ratio** | Considers entire return distribution |
| **Ulcer Index** | Captures both depth and duration of drawdowns |
| **Tail Ratio** | 95th percentile / 5th percentile — measures asymmetry |

**Short premium specific:**

| Metric | Why |
|---|---|
| **Worst single trade** | Report prominently — this defines the strategy |
| **Conditional P&L when VIX > 30** | Performance during stress |
| **Conditional P&L when VIX > 50** | Performance during crisis |
| **Conditional P&L when market down > 5% in a week** | Crash performance |
| **Ruin probability** | P(account reaches zero) over 10-year Monte Carlo |
| **Max margin requirement spike** | Did margin calls occur? |

### What NOT to use as primary metric

- **Sharpe Ratio alone** — misleading for negative skew
- **Win rate alone** — 80% win rate with 4:1 loss ratio = zero edge
- **Total return alone** — ignores the path and survivability
- **CAGR alone** — masks drawdowns

---

## Walk-Forward Design: Revised

### Anchored expanding-window walk-forward

```
Segment 1: Train 2010-2012, Test 2013 (3 yr train, 1 yr test)
Segment 2: Train 2010-2013, Test 2014 (4 yr train, 1 yr test)
Segment 3: Train 2010-2014, Test 2015 (5 yr train, 1 yr test)
...
Segment 10: Train 2010-2021, Test 2022 (12 yr train, 1 yr test)
Segment 11: Train 2010-2022, Test 2023 (13 yr train, 1 yr test)
Segment 12: Train 2010-2023, Test 2024 (14 yr train, 1 yr test)

Final holdout: 2025 (NEVER used during development)
```

This gives 12 walk-forward segments (meets Pardo's 6-12 minimum).

### Walk-Forward Efficiency

```
WFE = OOS Performance / IS Performance

Target: WFE > 50%
Red flag: WFE < 30% (overfitting likely)
```

### Multiple testing correction

If we test N parameter variants (e.g., different DTE targets, delta targets, stop-loss levels):

- Must apply Bonferroni correction: effective alpha = 0.05 / N
- Or use Bailey & Lopez de Prado's Deflated Sharpe Ratio
- Harvey & Liu recommend t-stat > 3.0 (not 1.96) to account for implicit multiple testing
- **Practical implication:** Keep the number of free parameters LOW. Every parameter you optimize requires more data and more testing correction.

---

## Slippage Model: Revised (More Conservative)

The literature is clear: always assume worst-case fills unless you have evidence otherwise.

### Conservative slippage model (use this)

```python
def calculate_fill_price(option, side, market_conditions):
    """
    Conservative fill price model.
    
    For selling (premium collection):
      fill = bid_price  (NOT mid, NOT ask)
    
    For buying (closing or defined risk wings):
      fill = ask_price  (NOT mid, NOT bid)
    
    Additional costs:
      + $0.65 per contract commission (standard retail)
      + market impact if size > 1% of open interest
    """
    if side == 'sell':
        base_fill = option.bid
    else:
        base_fill = option.ask
    
    # Commission
    commission = 0.65  # per contract, adjust for your broker
    
    # Market impact for large orders
    size_pct = order_size / option.open_interest
    if size_pct > 0.01:  # > 1% of OI
        impact = 0.01 * option.mid * math.sqrt(size_pct / 0.01)
        if side == 'sell':
            base_fill -= impact  # worse fill for sells
        else:
            base_fill += impact  # worse fill for buys
    
    # Spread widening during high vol
    if market_conditions.vix > 30:
        spread_multiplier = 1.5  # spreads 50% wider during stress
        spread = option.ask - option.bid
        additional_slippage = spread * (spread_multiplier - 1) * 0.5
        if side == 'sell':
            base_fill -= additional_slippage
        else:
            base_fill += additional_slippage
    
    return base_fill, commission
```

### Position size limits

```
Max position: 5% of open interest per strike
Max position: 10% of average daily volume per strike
If either exceeded: reduce size or skip trade
```

---

## Ruin Probability: The Most Important Number

For short premium, ruin probability is more important than expected return.

### How to compute

```
1. Fit a skewed-t distribution to the realized trade return series
2. Monte Carlo simulate 10,000 ten-year paths using this distribution
3. For each path: apply actual position sizing, margin requirements, 
   and the 60% cash reserve rule
4. Count: how many paths reach zero (or margin call that forces liquidation)?
5. Ruin probability = paths_ruined / 10,000
```

### Target

```
Ruin probability < 1% over 10-year horizon with quarter-Kelly sizing
```

If ruin probability exceeds 1%, reduce position size or tighten Risk Governor rules.

---

## Key Reading List

For our reference during build:

1. **Bailey & Lopez de Prado (2014)** "The Deflated Sharpe Ratio" — minimum track record length formula
2. **Lopez de Prado (2018)** "Advances in Financial Machine Learning" — CPCV, backtest overfitting
3. **Harvey & Liu (2015)** "Backtesting" — t-stat > 3.0 threshold
4. **Pardo (2008)** "The Evaluation and Optimization of Trading Strategies" — walk-forward methodology
5. **Sinclair (2020)** "Positional Option Trading" — short premium evaluation specifics
6. **Sinclair (2013)** "Volatility Trading" — vol selling methodology
7. **Israelov & Nielsen (2014)** "Covered Calls Uncovered" — short premium return characteristics

---

## Revised Design Parameters

Based on literature review, our simulation design changes:

| Parameter | Original | Revised | Reason |
|---|---|---|---|
| Min trades for significance | ~350 | 1,900-3,100 (skew-adjusted) | Bailey & Lopez de Prado MinTRL |
| Phase 2 stock count | 15 | 20 | Need more trades for power |
| Phase 2 backtest period | 2020-2025 | 2010-2025 (or 2015-2025 min) | Need 10-15 years for regime capture |
| Expected Phase 2 trades | ~2,500 | ~4,800 (20 stocks, 10+ years) | Sufficient for skew-adjusted power |
| t-stat threshold | 1.96 | 3.0 | Harvey & Liu recommendation |
| Primary risk metric | Sharpe | Sortino + CVaR 99% + Max DD | Sharpe misleading for negative skew |
| Slippage | Mid minus spread | Always bid (sell) / ask (buy) + spread widening | Conservative = honest |
| Kelly fraction | 0.25 | 0.25 (confirmed) | Literature agrees: 1/4 Kelly for fat tails |
| Ruin probability target | Not specified | < 1% over 10 years | The survival constraint |
| Walk-forward segments | Not specified | 12 (annual test windows) | Pardo recommends 6-12 |
