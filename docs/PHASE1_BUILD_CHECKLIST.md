# Phase 1 Build Checklist — Truth Engine

## Pre-Build: Environment Setup

- [ ] **1.1** Create project structure at `/Volumes/WS4TB/nakedstraddle/`
- [ ] **1.2** Initialize Python 3.11+ virtual environment
- [ ] **1.3** Fork ace_core from `/Volumes/WS4TB/acebuxm/ace-forecaster/ace_core` into project
- [ ] **1.4** Install dependencies: numpy, scipy, pandas, yfinance, fredapi, py_lets_be_rational, requests (for OpenRouter + Tradier)
- [ ] **1.5** Set up .env with API keys: OPENROUTER_API_KEY, FRED_API_KEY, TRADIER_API_TOKEN
- [ ] **1.6** Verify all API connections work (smoke test each: OpenRouter, FRED, Tradier sandbox, yfinance)
- [ ] **1.7** Initialize git repo, create .gitignore (exclude .env, __pycache__, *.db, venv/)

**Gate:** All 6 API connections verified with real responses. No mocks.

---

## Step 2: OptionsAdapter (ace_core domain adapter)

- [ ] **2.1** Create `ace_core/adapters/options.py` implementing `DomainAdapter`
- [ ] **2.2** Define options-specific regime strategies:
  - stable: vol_carry, short_premium_baseline
  - volatile: defined_risk, reduced_size
  - transitioning: no_new_positions, hedge_existing
- [ ] **2.3** Define seasonal period: options expiration cycles (monthly = 30, weekly = 7)
- [ ] **2.4** Define feature engineering config for options domain
- [ ] **2.5** Implement `validate_data()` for options chain data quality checks
- [ ] **2.6** Write tests for OptionsAdapter
- [ ] **2.7** Verify adapter creates ensemble and regime detector correctly

**Gate:** OptionsAdapter passes all tests. Creates valid ace_core components.

---

## Step 3: Data Ingestion Layer

- [ ] **3.1** Build `data/price_feed.py` — fetch historical price data via yfinance for a given ticker + date range
- [ ] **3.2** Build `data/macro_feed.py` — fetch macro data from FRED (GDP, rates, CPI, unemployment, housing starts, existing home sales, consumer confidence, etc.)
- [ ] **3.3** Build `data/options_chain.py` — fetch current options chain from Tradier sandbox (strikes, bid/ask, IV, Greeks, OI, volume)
- [ ] **3.4** Build `data/data_validator.py` — validate freshness, completeness, and reasonableness of all data feeds
- [ ] **3.5** Write tests for each data module (real API calls, not mocked)
- [ ] **3.6** Create `data/cache.py` — local SQLite cache to avoid hammering APIs during development (cache with TTL, not mock — real data, stored locally)

**Gate:** Can fetch real data for LOW: 1 year of prices, current options chain with Greeks, all FRED macro series. All validated.

---

## Step 4: Layer 1 — Regime Detector (ace_core)

- [ ] **4.1** Extend `UniversalRegimeDetector` for financial vol regimes: compressed, normal, elevated, crisis
- [ ] **4.2** Feed real LOW price history into regime detector, verify regime classification
- [ ] **4.3** Add VIX-based regime overlay (VIX < 15 = compressed, 15-25 = normal, 25-35 = elevated, > 35 = crisis)
- [ ] **4.4** Add realized-vs-implied vol spread as regime signal
- [ ] **4.5** Create composite regime score combining AR(1), VIX level, and RV/IV spread
- [ ] **4.6** Write tests validating regime transitions on historical data (backtest on known volatile periods: COVID March 2020, rate hike cycle 2022, etc.)
- [ ] **4.7** Output: `RegimeState` with regime_type, confidence, transition_risk, days_since_change

**Gate:** Regime detector correctly identifies known historical regime changes on LOW data. Outputs trustworthy regime classification for current market conditions.

---

## Step 5: Layer 2A — AI Factor Graph Generator

- [ ] **5.1** Build `ai/factor_graph_generator.py` — orchestrates the tier-specific AI prompts via OpenRouter
- [ ] **5.2** Implement prompt templates for each tier:
  - Asset profile prompt
  - Primary factors prompt
  - Secondary factors prompt
  - Tertiary/macro prompt
  - Black swan prompt
  - Causal edge prompt
- [ ] **5.3** Implement JSON schema validation for AI output (every node must have: id, name, distribution, mean/probability, range where applicable)
- [ ] **5.4** Implement `depends_on` edge validation (no circular dependencies, all referenced nodes exist)
- [ ] **5.5** Implement confidence scoring: AI must flag low-confidence nodes, system scores overall graph quality
- [ ] **5.6** Implement baseline data injection: pull actual values from FRED/yfinance for nodes that have data sources, replace AI-estimated means with real data
- [ ] **5.7** Generate factor graph for LOW with 37 DTE — validate structure, review nodes, verify causal edges
- [ ] **5.8** Write tests: schema validation, edge validation, circular dependency detection, data injection

**Gate:** AI generates a valid, complete factor graph for LOW. Baseline numbers come from real data. Structure passes validation. Human reviews and approves the graph quality.

---

## Step 6: Layer 2B — Monte Carlo Distribution Engine

- [ ] **6.1** Build `distribution/monte_carlo.py` — propagate through factor graph via Monte Carlo
- [ ] **6.2** Implement topological sort of the factor graph (determine evaluation order respecting dependencies)
- [ ] **6.3** Implement distribution sampling for each type: normal, lognormal, beta, bernoulli, power_law, pareto, hidden_markov
- [ ] **6.4** Implement causal propagation: node_sample = base_sample + sum(sensitivity_i * parent_deviation_i)
- [ ] **6.5** Implement black swan override: when bernoulli fires, shocked nodes get severity-adjusted values
- [ ] **6.6** Implement regime modulation: sensitivity coefficients scaled by current regime state
- [ ] **6.7** Implement terminal node -> price return mapping (factor combination -> expected stock return)
- [ ] **6.8** Run 10,000 simulations, collect price return distribution
- [ ] **6.9** Compute output statistics: quantiles (1/5/10/25/50/75/90/95/99), tail probabilities, expected move, skew, kurtosis
- [ ] **6.10** Compute confidence-in-distribution score based on: factor graph quality + regime stability + model disagreement
- [ ] **6.11** Write tests: verify coherent scenarios (no housing crash + high home sales), verify distribution shape, verify black swan impact
- [ ] **6.12** Visualize: plot the output distribution with annotated quantiles

**Gate:** Monte Carlo produces a coherent price return distribution for LOW. Distribution shape is reasonable (not degenerate). Black swan scenarios visibly affect tails. Confidence score reflects actual uncertainty.

---

## Step 7: Layer 3 — Market-Implied Distribution

- [ ] **7.1** Build `market/iv_surface.py` — construct IV surface from Tradier options chain data
- [ ] **7.2** Implement IV calculation from bid/ask midpoint using py_lets_be_rational (verify against Tradier's reported IV)
- [ ] **7.3** Implement Breeden-Litzenberger: extract risk-neutral PDF from option prices (second derivative of call prices w.r.t. strike)
- [ ] **7.4** Smooth the extracted PDF (kernel density estimation or spline fitting)
- [ ] **7.5** Compute market-implied statistics: expected move, quantiles, tail probabilities, skew
- [ ] **7.6** Write tests: verify Breeden-Litzenberger on synthetic option prices with known distribution
- [ ] **7.7** Visualize: plot market-implied distribution alongside our model distribution

**Gate:** Market-implied distribution extracted from real LOW options data. Passes sanity checks (integrates to ~1, reasonable shape, expected move close to ATM straddle price).

---

## Step 8: Mispricing Score — Model vs Market

- [ ] **8.1** Build `analysis/mispricing.py` — compare model distribution vs market-implied distribution
- [ ] **8.2** Compute quantile-by-quantile comparison (our 5th percentile vs market's 5th percentile, etc.)
- [ ] **8.3** Compute expected move comparison (our expected 1-sigma move vs implied 1-sigma move)
- [ ] **8.4** Compute tail probability comparison (our P(drop > 10%) vs market's P(drop > 10%))
- [ ] **8.5** Compute skew comparison (our skew vs market skew)
- [ ] **8.6** Compute aggregate mispricing score: weighted combination of above metrics
- [ ] **8.7** Flag direction of mispricing: "model thinks less volatile than market" or "model thinks fatter left tail"
- [ ] **8.8** Write tests for mispricing calculation
- [ ] **8.9** Visualize: overlay plot with mispricing regions highlighted

**Gate:** Mispricing score computed for LOW. Clear visualization showing where our model disagrees with the market. Human can interpret the output.

---

## Step 9: Integration and Dashboard

- [ ] **9.1** Build `engine.py` — orchestrator that runs the full pipeline: data -> regime -> factor graph -> distribution -> market-implied -> mispricing
- [ ] **9.2** Create CLI interface: `python engine.py --ticker LOW --dte 37`
- [ ] **9.3** Output structured report: regime classification, distribution quantiles, market comparison, mispricing score, confidence assessment
- [ ] **9.4** Include "epistemic humility" output: what the system doesn't know, where confidence is low, factors flagged as uncertain
- [ ] **9.5** Write integration tests: full pipeline runs end-to-end with real data for LOW
- [ ] **9.6** Create simple visualization dashboard (matplotlib/plotly): distribution comparison, factor graph visualization, regime history

**Gate:** Full pipeline runs end-to-end for LOW. Produces interpretable output. Human can review and understand the model's view vs market's view.

---

## Step 10: Calibration Baseline

- [ ] **10.1** Run the truth engine for LOW across multiple expiration cycles (backtest on recent months)
- [ ] **10.2** Compare predicted distribution quantiles vs actual realized returns
- [ ] **10.3** Measure calibration: "when we said 5% tail probability, how often did the tail actually occur?"
- [ ] **10.4** Document calibration results — this becomes the baseline for Phase 2 improvement
- [ ] **10.5** Feed calibration results into ace_core StrategyMemory to begin learning

**Gate:** Calibration baseline established. We know how accurate (or inaccurate) the truth engine is. ace_core has initial learning data.

---

## Phase 1 Complete When:

1. Full pipeline runs for LOW with real data (no mocks anywhere)
2. Factor graph generated by AI, validated, baseline-injected with real data
3. Monte Carlo distribution is coherent and reasonable
4. Market-implied distribution extracted from real options chains
5. Mispricing score computed and visualized
6. Calibration baseline documented
7. System explicitly declares its confidence level and uncertainty
8. All tests pass
9. Human reviews output and confirms it makes sense

Phase 1 does NOT:
- Recommend trades
- Optimize payoffs
- Size positions
- Make money

Phase 1 answers: "What does our model think vs what does the market think, and how much should we trust our model?"
