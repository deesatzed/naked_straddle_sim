# Simulation, Measurement, and Statistical Validation Design

## The Core Problem

We need to answer: "Does this system produce better distribution estimates than the market, and can that edge be exploited profitably?"

This is harder than it sounds because:
1. Short premium strategies have HIGH win rates but FAT-TAILED losses — 80% of trades may win, but a single loss can erase months of gains
2. Market regimes bias results — a backtest during a 4-month bull run tells you nothing about a crash
3. Small sample sizes make it impossible to distinguish skill from luck
4. Options are path-dependent — you need to track not just entry/exit but the entire life of the position

---

## Part 1: The Faux Dollar Portfolio

### Account Structure

```
Starting Capital: $100,000 (faux)
Max Position Size: 5% of capital per trade ($5,000 max risk)
Max Sector Exposure: 15% of capital
Max Total Exposure: 40% of capital deployed at any time
Cash Reserve: Always maintain 60% cash minimum
```

Why these constraints:
- 5% max per trade means a total wipeout on one position loses 5% of account (survivable)
- 60% cash reserve means even a correlated crash across all positions is survivable
- These match the Risk Governor rules from the architecture

### Position Tracking

Every position records:

```python
@dataclass
class SimulatedPosition:
    # Entry
    ticker: str
    entry_date: datetime
    entry_price_underlying: float
    strategy_type: str          # labeled AFTER payoff optimizer selects
    legs: List[OptionLeg]       # each leg: strike, expiry, put/call, qty, entry_price
    total_premium_received: float  # or paid, if debit
    max_profit: float
    max_loss: float             # None for naked = theoretically unlimited, use stress-tested max
    margin_required: float
    
    # Model state at entry
    regime_at_entry: str
    model_distribution: DistributionSnapshot   # our distribution at entry
    market_distribution: DistributionSnapshot   # market-implied at entry
    mispricing_score_at_entry: float
    confidence_at_entry: float
    factor_graph_id: str        # which factor graph generated this
    
    # Daily tracking (for path-dependent analysis)
    daily_marks: List[DailyMark]  # date, underlying_price, position_value, greeks, regime
    
    # Exit
    exit_date: datetime
    exit_reason: str            # expiry, stop_loss, profit_target, regime_change, manual
    exit_price_underlying: float
    realized_pnl: float
    realized_pnl_pct: float     # relative to margin/risk
    days_held: int
    
    # Post-trade analysis
    actual_return_underlying: float   # what the stock actually did
    actual_return_quantile: float     # where actual fell in our predicted distribution
    model_was_correct: bool           # did actual fall within our predicted range?
    market_was_correct: bool          # did actual fall within market-implied range?
```

### The "Backfill" Problem You Raised

Since we're running the system periodically (not real-time), we need to reconstruct what WOULD have happened:

**Entry Logic (can be backfilled):**
```
For each evaluation date:
  1. Run the truth engine (regime + factor graph + distribution)
  2. Extract market-implied distribution from that day's options chain
  3. Compute mispricing score
  4. IF mispricing score > threshold AND confidence > threshold:
     - Run payoff optimizer to select geometry
     - Run risk governor to approve/size/veto
     - IF approved: record entry with that day's option prices
  5. ELSE: record "no trade" decision with reasoning
```

**Exit Logic (must handle discrete evaluation dates):**
```
For each existing position, on each evaluation date:
  1. Mark to market using that day's option prices
  2. Check exit conditions:
     a. Expiration reached → settle at intrinsic value
     b. Profit target hit (e.g., 50% of max profit) → close at that day's prices
     c. Stop loss hit (e.g., 2x premium received) → close at that day's prices
     d. Regime change detected → flag for review, potentially close
     e. DTE threshold (e.g., < 7 DTE) → close to avoid gamma risk
  3. IF exit condition met between evaluation dates:
     - Interpolate: use daily price data to determine WHEN the condition was hit
     - Use that day's estimated option prices (Black-Scholes reprice from underlying + IV)
     - This is the "backfill" — we reconstruct intra-period exits
```

**Why this works:**
- We don't need real-time monitoring for simulation
- Daily underlying prices are available historically (yfinance)
- We can reprice options using Black-Scholes + the IV at entry (conservative: assume IV doesn't change) or with a simple IV model
- The key is: we use REAL historical prices, not simulated ones

**Slippage Model (critical for realism):**
```
Entry slippage: Pay the worse side of bid-ask spread
  - For selling: receive the bid price (not mid)
  - For buying: pay the ask price (not mid)
  
Additional slippage: 
  - $0.02 per contract per leg (commission estimate)
  - If position size > 20% of daily volume at that strike: add 1% slippage penalty
  
Exit slippage: Same as entry (pay the spread)
```

---

## Part 2: How Long and How Many Trades

### The Statistical Power Problem

For a short premium strategy:
- Typical win rate: 70-85%
- Typical profit per win: small (e.g., $200 per contract)
- Typical loss per loss: large (e.g., $800-$2000 per contract)
- The distribution of outcomes is SKEWED — many small wins, rare large losses

This means standard statistical tests need MORE samples because:
- The variance of returns is dominated by rare large losses
- You might go 50 trades without seeing the tail event that defines the strategy's true risk
- Confidence intervals on Sharpe ratios are wide with skewed return distributions

### Minimum Sample Size Calculation

For detecting whether a strategy has positive expected value:

**Null hypothesis:** The strategy has zero edge (EV = 0)
**Alternative:** The strategy has positive edge

Using a one-sample t-test framework:
```
n = (z_alpha + z_beta)^2 * sigma^2 / delta^2

where:
  z_alpha = 1.96 (95% confidence)
  z_beta = 0.84 (80% power)
  sigma = standard deviation of per-trade P&L
  delta = expected per-trade P&L (the edge we're trying to detect)
```

For a typical short premium strategy:
- sigma (per-trade P&L std) ~ $500
- delta (expected edge per trade) ~ $50-100

```
n = (1.96 + 0.84)^2 * 500^2 / 75^2
n = 7.84 * 250000 / 5625
n ≈ 349 trades
```

**We need roughly 300-400 trades to detect a real edge with 95% confidence and 80% power.**

### But that's for detecting ANY edge. For short premium specifically:

The fat-tailed loss distribution means we need even more samples to properly estimate tail risk. A strategy might look great over 100 trades, then blow up on trade 101.

**Tail estimation requires:**
- At least 10-20 observations in the tail (losses > 2x premium received)
- If tail events occur ~10% of the time: need 100-200 trades minimum just for tail estimation
- If tail events occur ~5% of the time: need 200-400 trades

### Trade Frequency Estimation

How many trades per month can we generate?

```
Per stock (LOW):
  - Monthly options cycle: ~1 trade per month (30-45 DTE)
  - Weekly options: up to 4 trades per month (7-14 DTE)
  - Realistic: 2-3 trades per month per stock

To reach 350 trades:
  - 1 stock, monthly trades: 350 months = 29 years (not viable)
  - 1 stock, 2x/month: 175 months = 14.5 years (not viable)
  - 10 stocks, 2x/month: 17.5 months (viable but multi-asset)
  - 20 stocks, 2x/month: 8.75 months (good)
  - 1 stock, backtest across 5 years of weekly options: ~260 trades (close)
```

### Practical Design

**Backtest Period: 5 years minimum**

Why 5 years:
- Captures at least one bear market cycle (2022 rate hike crash)
- Captures low vol regime (2017, 2019, parts of 2024)
- Captures high vol regime (COVID 2020, 2022)
- Captures sideways regime (various)
- Captures recovery/bull regime (2020-2021, 2023-2024)

2020-01 through 2025-12 gives us:
- COVID crash + recovery (March-June 2020)
- Bull run (July 2020 - Dec 2021)
- Bear market (Jan 2022 - Oct 2022)
- Recovery (Nov 2022 - present)
- Multiple Fed cycles
- Multiple earnings seasons

**Multi-Asset for Statistical Power:**

Phase 1: LOW only (build and validate the engine)
Phase 2: Expand to 10-20 liquid stocks across sectors:
- LOW (consumer discretionary / home improvement)
- AAPL (technology)
- JPM (financials)
- XOM (energy)
- JNJ (healthcare)
- AMZN (consumer / tech)
- BA (industrials)
- PG (consumer staples)
- etc.

This gives us cross-sector diversification AND more trades for statistical power.

---

## Part 3: Regime Bias and How to Handle It

### The Problem

If our 5-year backtest happens to be 60% bull market, our results are biased toward strategies that work in bull markets. A short premium strategy might look great because the market just went up calmly.

### Debiasing Approaches

#### 1. Regime-Stratified Analysis (PRIMARY METHOD)

Don't report one aggregate number. Report performance BY REGIME:

```
Overall:     Sharpe 1.2, Max DD -8%, Win Rate 78%

By Regime:
  Compressed Vol: Sharpe 2.1, Max DD -3%, Win Rate 92%, N=85 trades
  Normal:         Sharpe 0.9, Max DD -6%, Win Rate 75%, N=120 trades
  Elevated Vol:   Sharpe 0.4, Max DD -12%, Win Rate 65%, N=45 trades
  Crisis:         Sharpe -1.8, Max DD -22%, Win Rate 40%, N=15 trades
```

Now we can see: the strategy works in low/normal vol but bleeds in crisis. That's actionable — the Risk Governor should reduce size or avoid trades in elevated/crisis regimes.

**This is exactly what ace_core's regime detector + strategy memory is designed to do.**

#### 2. Regime-Weighted Performance

Weight the aggregate results by a "target" regime distribution that represents the long-run average:

```
Long-run regime distribution (historical averages):
  Compressed Vol: 25%
  Normal:         45%
  Elevated Vol:   20%
  Crisis:         10%

Regime-weighted Sharpe = 0.25*2.1 + 0.45*0.9 + 0.20*0.4 + 0.10*(-1.8)
                       = 0.525 + 0.405 + 0.08 - 0.18
                       = 0.83
```

This gives a debiased estimate that doesn't depend on the regime mix in our specific backtest period.

#### 3. Block Bootstrap by Regime

Resample entire regime blocks (not individual trades) to generate confidence intervals:
- Randomly sample blocks of "compressed vol trades" with replacement
- Randomly sample blocks of "crisis trades" with replacement
- Combine into synthetic histories
- Compute performance metrics on each synthetic history
- Report confidence intervals

This preserves autocorrelation within regimes while randomizing the regime sequence.

#### 4. Worst-Regime Analysis (Stress Test)

Ask: "What if the next year is ALL crisis regime?"
- Take only the crisis-regime trades
- Scale them up to a full year
- Report the drawdown and P&L

If the system survives this, it survives anything.

---

## Part 4: What to Measure

### Tier 1: Distribution Accuracy (Does the model know reality?)

These metrics evaluate Layer 2 (our distribution) before any trading:

```
1. Calibration Score
   - When we say "5% probability of >10% drop," does it actually happen 5% of the time?
   - Measured across all predictions, by quantile bucket
   - Perfect calibration = 45-degree line on a calibration plot
   
2. Brier Score (per quantile)
   - Measures probabilistic forecast accuracy
   - Lower is better
   - Compare our Brier score vs the market-implied distribution's Brier score
   
3. Log-Likelihood
   - How likely was the actual outcome under our predicted distribution?
   - Compare vs market-implied distribution's log-likelihood
   - If ours is higher: our distribution is more accurate than the market's
   
4. Tail Coverage
   - When actual returns fall in the 1st or 99th percentile of our distribution,
     did our distribution correctly assign high probability to that region?
   - Tail coverage failure = the model underestimated tail risk
   
5. Expected Move Accuracy
   - Our predicted 1-sigma move vs actual move
   - Track over time: is the model consistently over/under-estimating?
   
6. Mispricing Signal Quality
   - When mispricing score is high, is our distribution actually more accurate
     than the market's? (Compare Brier scores in high vs low mispricing periods)
```

### Tier 2: Trading Performance (Does the edge translate to profit?)

```
1. Net P&L (faux dollars)
   - Total return, annualized return
   - Must include slippage and commissions
   
2. Sharpe Ratio
   - (Mean return - risk-free rate) / Std(returns)
   - Annualized
   - Benchmark: > 1.0 is good, > 1.5 is excellent for options selling
   
3. Sortino Ratio
   - Like Sharpe but only penalizes downside volatility
   - More appropriate for skewed return distributions (short premium)
   - Sortino > 2.0 is excellent
   
4. Win Rate
   - % of trades that are profitable
   - Context-dependent: short premium typically 70-85%
   - Win rate alone means nothing without average win/loss size
   
5. Profit Factor
   - Gross profits / Gross losses
   - Must be > 1.0 to be profitable
   - > 1.5 is good, > 2.0 is excellent
   
6. Maximum Drawdown
   - Worst peak-to-trough decline in equity curve
   - Must be survivable (< 20% for aggressive, < 10% for conservative)
   
7. Calmar Ratio
   - Annualized return / Maximum drawdown
   - > 1.0 is acceptable, > 2.0 is good
   
8. Average Win / Average Loss Ratio
   - For short premium: typically < 1.0 (small wins, large losses)
   - The system works if win rate * avg win > loss rate * avg loss
   
9. Expectancy Per Trade
   - (Win Rate * Avg Win) - (Loss Rate * Avg Loss)
   - Must be positive
   - This is the core "edge" metric
```

### Tier 3: System Intelligence (Is the AI adding value?)

```
1. Model vs Market Accuracy
   - Is our distribution more accurate than the market-implied distribution?
   - If not: the system has no edge, and trading is just selling premium with extra steps
   
2. Regime-Adaptive Performance
   - Does the system perform better when it's confident vs when it's uncertain?
   - If confidence doesn't correlate with accuracy: the confidence model is broken
   
3. ACE Learning Curve
   - Do strategy codons improve over time?
   - Plot: rolling accuracy as system accumulates more trades and learning data
   
4. No-Trade Quality
   - When the system says "no trade" (mispricing too small, confidence too low):
     are those skipped opportunities actually worse than taken trades?
   - If skipped trades would have performed equally: the filter isn't working
   
5. Factor Graph Value-Add
   - Compare distribution accuracy of:
     a. Our full factor graph Monte Carlo
     b. Simple historical volatility forecast
     c. Market-implied distribution
   - If (a) doesn't beat (b): the factor graph adds no value over simple models
   
6. Risk Governor Value
   - Compare P&L of:
     a. All trades the system approves
     b. All trades INCLUDING ones the Risk Governor vetoed
   - If (b) performs equally well: the Risk Governor isn't adding value
```

---

## Part 5: Backtest Architecture

### Time-Series Cross-Validation (Walk-Forward)

NEVER train and test on the same period. Use expanding-window walk-forward:

```
Year 1 (2020): Train factor graph model + regime detector
Year 2 (2021): Test predictions, record results, update ACE memory
Year 3 (2022): Test predictions, record results, update ACE memory  
Year 4 (2023): Test predictions, record results, update ACE memory
Year 5 (2024): Test predictions, record results, update ACE memory
Year 6 (2025): Final out-of-sample validation (NEVER touched during development)

Each test year:
  - Factor graph generated fresh (AI research using only information available at that time)
  - Regime detector uses only past data (no look-ahead)
  - ACE memory carries forward from prior periods (cumulative learning)
  - Options priced at historical bid/ask (with slippage model)
```

**Critical rule: No look-ahead bias.**
- Factor graph generation must use only information available at the time
- Regime classification uses only past data
- Exit decisions based only on information available at that moment

### Handling the AI Look-Ahead Problem

The AI research agent in 2026 "knows" what happened in 2022. When backtesting 2022, we can't let it use that knowledge.

**Solution: Constrain the AI prompt:**
```
"Generate a factor graph for LOW as of January 15, 2022. 
Use only information that was publicly available on that date.
Do not reference events after January 15, 2022."
```

This isn't perfect (the AI's training data includes post-2022 information), but it's the best we can do without time-machine capabilities. The key mitigant: we're testing the SYSTEM (regime detection + factor graph + distribution), not the AI's forecasting ability in isolation. The regime detector and Monte Carlo engine don't have look-ahead bias.

For truly rigorous validation: the final out-of-sample period (2025 or current forward) has no look-ahead bias at all, because it's genuinely in the future relative to when the system is built.

---

## Part 6: The Simulation Engine Design

### Entry/Exit Method Definitions

```python
class EntryMethod:
    """Defines when and how to enter a trade"""
    
    def evaluate(self, 
                 date: datetime,
                 regime: RegimeState,
                 model_distribution: Distribution,
                 market_distribution: Distribution,
                 mispricing_score: float,
                 confidence: float,
                 portfolio: Portfolio) -> Optional[TradeProposal]:
        """
        Called on each evaluation date.
        Returns a TradeProposal if entry conditions are met, None otherwise.
        
        Entry conditions:
        1. mispricing_score > threshold (model disagrees with market enough)
        2. confidence > threshold (model trusts its own estimate)
        3. regime is favorable (not crisis, or trade is defined-risk)
        4. portfolio has capacity (exposure limits not breached)
        5. no known binary events in the option horizon
        6. liquidity sufficient (bid-ask spread acceptable)
        """
        pass


class ExitMethod:
    """Defines when and how to exit a trade"""
    
    def evaluate(self,
                 date: datetime,
                 position: SimulatedPosition,
                 current_price: float,
                 current_regime: RegimeState,
                 days_to_expiry: int) -> Optional[ExitSignal]:
        """
        Called on each evaluation date for each open position.
        Returns an ExitSignal if exit conditions are met, None otherwise.
        
        Exit conditions (any one triggers):
        1. Profit target: position P&L > X% of max profit (e.g., 50%)
        2. Stop loss: position loss > X% of max loss or Xx premium received
        3. Time exit: DTE < threshold (e.g., 7 days, avoid gamma risk)
        4. Regime exit: regime changed to unfavorable since entry
        5. Expiration: option expires, settle at intrinsic
        6. Volatility breach: realized vol deviating > 1.5 sigma from forecast
        """
        pass


class BackfillEngine:
    """Reconstructs what happened between evaluation dates"""
    
    def interpolate_exits(self,
                          position: SimulatedPosition,
                          daily_prices: pd.DataFrame,
                          eval_date_prev: datetime,
                          eval_date_curr: datetime) -> Optional[ExitEvent]:
        """
        Given daily underlying prices between two evaluation dates,
        determine if any exit condition was triggered intra-period.
        
        Uses Black-Scholes repricing to estimate option values on each
        intermediate day, checks exit conditions daily.
        
        Returns the FIRST exit condition triggered (if any) with the
        exact date and estimated exit prices.
        """
        pass
```

### Evaluation Frequency Options

```
Mode 1: Daily evaluation (most accurate, most compute-intensive)
  - Check all entry/exit conditions every trading day
  - Most realistic for intra-period exits
  - Factor graph NOT regenerated daily (too expensive)
  - Regime detector runs daily
  
Mode 2: Weekly evaluation (balanced)
  - Check conditions every Friday close
  - Backfill engine interpolates Mon-Thu exits from daily prices
  - Factor graph refreshed weekly
  - Good for development and rapid iteration

Mode 3: Monthly evaluation (fastest)
  - Check conditions at monthly options expiration
  - Backfill engine interpolates intra-month exits
  - Factor graph refreshed monthly
  - Good for initial calibration across long time periods
```

### The Backfill Detail

When running the system weekly but a stop-loss would have triggered on Wednesday:

```
Friday (eval date): System runs, sees position is at -150% of premium
But actually, the underlying gapped on Wednesday morning.

Backfill process:
1. Get daily prices Mon-Fri
2. For each day, reprice options using:
   - Underlying price that day
   - Original IV at entry (conservative) or estimated IV (more realistic)
   - Time decay (theta) applied day-by-day
3. Check exit conditions on each day's estimated position value
4. Wednesday: stop-loss condition met at estimated prices
5. Record exit as Wednesday, at Wednesday's estimated prices
6. Include additional slippage penalty for "forced exit" (wider spread assumption)
```

This gives us realistic exit timing even when evaluation is periodic.

---

## Part 7: Regime Bias Measurement Protocol

### Regime Classification of Backtest Period

Before interpreting results, classify every day in the backtest:

```
2020-01 to 2020-02: Normal/Compressed vol
2020-03 to 2020-04: Crisis (COVID crash)
2020-05 to 2020-08: Elevated vol (recovery)
2020-09 to 2021-12: Bull run, gradually compressing vol
2022-01 to 2022-10: Bear market, elevated vol (rate hikes)
2022-11 to 2023-06: Recovery, declining vol
2023-07 to 2024-03: Sideways/range-bound
2024-04 to 2024-12: Bull, compressing vol
2025-01 to 2025-12: [current conditions]
```

### Bias Check

```
Regime distribution in backtest:
  Compressed: X%
  Normal:     Y%
  Elevated:   Z%
  Crisis:     W%

Long-run historical average (since 1990):
  Compressed: ~25%
  Normal:     ~45%
  Elevated:   ~20%
  Crisis:     ~10%

If backtest regime distribution differs significantly from long-run average:
  - Report regime-weighted performance (Part 3, method 2)
  - Flag which regimes are under/over-represented
  - Run worst-regime stress test
```

### The "4-Month Bull Run" Problem You Identified

A 4-month bull run creates survivorship bias for short premium:
- All short puts expire worthless (profits)
- Market goes up calmly, IV collapses (profits)
- The strategy looks brilliant

Then month 5 brings a 15% crash and wipes out everything.

**How we handle this:**

1. **Never report results from a single regime period in isolation**
2. **Always include the worst month and worst drawdown prominently**
3. **Regime-stratified reporting is mandatory** (not optional)
4. **Synthetic stress injection:** After computing real backtest results, ask: "What if a 2020-style crash happened at the portfolio's peak exposure?" Compute the hypothetical drawdown.
5. **Crisis P&L must be reported separately** — if the system can't survive crisis, nothing else matters

---

## Part 8: Summary Design Parameters

### For Phase 1 (Single Stock: LOW)

```
Backtest period: 2020-01 to 2025-12 (6 years)
Evaluation frequency: Weekly (Friday close)
Trades per month: ~2 (30-45 DTE entries, targeting monthly expiry cycle)
Expected total trades: ~144 over 6 years
Statistical power: Insufficient (need 1,900-3,100 trades for skew-adjusted significance)
Purpose: Validate engine mechanics, establish calibration baseline, NOT prove profitability
```

### For Phase 2 (Multi-Asset: 20 stocks, extended backtest)

```
Backtest period: 2010-01 to 2025-12 (15 years) — or 2015-01 to 2025-12 (10 years) if data limited
Evaluation frequency: Weekly
Stocks: 20 across sectors (liquid, options-active names)
Trades per stock per month: ~2
Expected total trades: 20 * 2 * 180 months = ~7,200 (15yr) or ~4,800 (10yr)
Statistical power: Strong even with skew-adjusted MinTRL (1,900-3,100 trades needed)
Must include: 2018 Volmageddon, 2020 COVID, 2022 bear market, 2008 GFC (if 15yr)
Primary risk metric: Sortino + CVaR 99% + Max DD (NOT Sharpe alone)
t-stat threshold: 3.0 (Harvey & Liu recommendation for strategy claims)
Walk-forward segments: 12 annual windows
Ruin probability: < 1% over 10-year Monte Carlo with quarter-Kelly sizing
```

### For Ongoing Forward Testing (Paper Trading)

```
Start: After Phase 2 validation
Evaluation: Daily (production mode)
Account size: $100,000 faux
Minimum forward test: 6 months before any real capital consideration
Requirement: Forward performance within 1 sigma of backtest performance
Slippage model: Always bid (sell) / ask (buy), never mid-price
Position limits: < 5% of open interest per strike, < 10% of daily volume
```

### Statistical Rigor Reference

See STATISTICAL_RIGOR.md for full literature-backed methodology including:
- Bailey & Lopez de Prado MinTRL formula (skew/kurtosis adjustment)
- Harvey & Liu t-stat > 3.0 threshold
- Walk-forward efficiency metrics
- Ruin probability calculation method
- Short premium specific evaluation challenges
