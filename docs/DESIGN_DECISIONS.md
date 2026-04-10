# Design Decisions — NakedStraddle

Decisions that shape the build. Each needs alignment before Phase 1 begins.

---

## Decision 1: Factor Graph is AI-Generated, Dynamic, Per-Asset, Per-Horizon

**Decided:** YES

The AI research agent generates a NEW factor graph for each (asset, time_horizon) pair.
- LOW in April 2026 with 37 DTE gets a different graph than LOW in January 2027 with 90 DTE
- NVDA gets a completely different graph than LOW (semiconductor factors, not housing)
- The graph is regenerated on: new trade evaluation, regime change detection, or weekly refresh

The AI contributes:
- Which nodes exist (what factors matter for THIS stock RIGHT NOW)
- Distribution types per node (structural knowledge)
- Causal edges (which factors drive which)
- Range adjustments based on current conditions

Baseline numbers (means) come from data APIs, not AI hallucination:
- Financial metrics: from financial data feeds
- Macro: from FRED
- AI adjusts ranges and flags uncertainty, doesn't invent base rates

---

## Decision 2: Causal Edges with Sensitivity Coefficients (Bayesian Network)

**Decided:** YES (with hybrid approach for sensitivity estimation)

Each node has `depends_on` with sensitivity coefficients. These create coherent scenarios during Monte Carlo.

**Sensitivity estimation approach:** HYBRID

Phase 1: AI estimates sensitivities (faster to build, good enough for prototype)
Phase 2: Validate AI-estimated sensitivities against historical regression
Phase 3: Use historical regression as prior, AI adjusts for regime-specific conditions

Why hybrid: Pure AI estimation risks hallucinated coefficients. Pure regression requires massive data pipelines before we can do anything. Start with AI, validate with data, converge.

---

## Decision 3: ace_core Roles

**Decided:** Three distinct roles

1. **Regime Detector** (Layer 1): Operates on market time series data (price, vol, VIX). Classifies current world-state. Output modulates factor graph sensitivities.

2. **Strategy Memory / ACE Codons** (Layer 4 learning): Learns meta-patterns across trade outcomes. Codons represent factor-weighting configurations and payoff geometry choices. Not stock-specific — learns across all assets.

3. **Ensemble Pattern** (Layer 2): The distribution engine uses the ensemble pattern from ace_core — multiple distribution models contribute, weighted by ACE-learned performance.

---

## Decision 4: AI Prompt Strategy for Factor Graph Generation

**Decided:** Decomposed into tier-specific prompts (not one giant prompt)

Rationale: One giant prompt produces shallow coverage. Tier-specific prompts allow:
- Focused research per tier
- Different prompt engineering per tier type
- Parallel generation (faster)
- Easier validation (check each tier independently)

Prompt decomposition:
1. **Asset Profile Prompt:** "Describe LOW's business model, key revenue drivers, competitive position, and upcoming catalysts for the next 37 days"
2. **Primary Factors Prompt:** "Given LOW's business profile, what are the direct P&L drivers? For each, specify distribution type, mean, range, and what they depend on"
3. **Secondary Factors Prompt:** "What sector/industry factors drive LOW's primary factors? Include housing market, consumer behavior, competitive dynamics"
4. **Tertiary/Macro Prompt:** "What macroeconomic factors could affect LOW over the next 37 days? Include rates, inflation, GDP, employment, global trade"
5. **Black Swan Prompt:** "What low-probability high-impact events could affect LOW or its sector? Include both company-specific and systemic risks. Assign probability estimates"
6. **Causal Edge Prompt:** "Given these factor nodes [provide all nodes], define the causal dependency structure. For each depends_on relationship, estimate the sensitivity coefficient"

Each prompt includes: "Flag any factors where your confidence is low. Do not hallucinate numbers — state 'data needed' if you cannot estimate."

---

## Decision 5: Factor Graph Refresh Frequency

**Decided:** Event-driven with weekly baseline

- **Weekly baseline refresh:** Regenerate full factor graph every weekend (markets closed, time to research)
- **Event-triggered refresh:** Regenerate on:
  - Regime change detected by ace_core
  - Major news event (earnings announcement, FOMC, geopolitical event)
  - Black swan probability crossing threshold (e.g., tariff news bumps tariff_escalation from 15% to 40%)
  - Trade entry/exit (re-evaluate before new positions)
- **Latent nodes update:** Continuously (derived from market data, not AI-generated)

---

## Decision 6: Single Stock for Phase 1

**Decided:** LOW (Lowe's) as the Phase 1 test case

Rationale:
- You already have a detailed factor graph example
- Home improvement retail has rich, measurable external factors (housing data from FRED)
- Options are liquid (NYSE, S&P 500 component)
- Not so volatile that the distribution engine is immediately overwhelmed
- Good mix of macro sensitivity (rates, housing) and company-specific factors
- Earnings cycle provides natural test events

---

## Decision 7: What "Success" Looks Like for Phase 1

Phase 1 is the "truth engine" — it produces distributions and comparisons, no trading.

Success criteria:
1. Factor graph generated by AI for LOW is structurally sound (human review)
2. Monte Carlo propagation produces a coherent price distribution (no nonsensical scenarios)
3. Market-implied distribution extracted from real options chain data
4. Mispricing score computed: model distribution vs market distribution
5. Regime detector correctly classifies current regime from real market data
6. Distribution calibration: track predicted quantiles vs realized outcomes over time
7. The system outputs "I don't know" when confidence is low (epistemic humility)

NOT success criteria for Phase 1:
- Making money
- Recommending trades
- Beating the market

Phase 1 answers: "Is our model of reality different from the market's, and do we trust our model?"
