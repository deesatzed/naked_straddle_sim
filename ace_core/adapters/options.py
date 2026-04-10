#!/usr/bin/env python3
"""
Options Domain Adapter — Configures ace_core for options distribution estimation.

Maps the universal ACE forecasting system to the options/volatility domain:
- Volatility regime detection (compressed, normal, elevated, crisis)
- Strategy recommendations by regime (payoff geometry selection)
- Options-specific feature engineering
- Expiration cycle seasonality
- Options chain data validation

This adapter does NOT pick option strategies directly.
It configures the distribution engine to estimate price distributions
that will later be compared to market-implied distributions.
"""

from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np

from ace_core.adapters.base import DomainAdapter, FeatureEngineeringConfig


class OptionsAdapter(DomainAdapter):
    """
    Domain adapter for options distribution estimation.

    Configures universal ACE core for volatility/options patterns.

    The "target" being forecast is NOT option price — it is the
    underlying asset's return distribution over the option horizon.

    Usage:
        adapter = OptionsAdapter(ticker="LOW")
        ensemble = adapter.create_ensemble(ar1_window=20)
        detector = adapter.create_regime_detector(window_size=20)
    """

    def __init__(self, ticker: str = "LOW"):
        """
        Args:
            ticker: Underlying asset ticker symbol
        """
        self.ticker = ticker

    @property
    def name(self) -> str:
        return f"Options Distribution Engine ({self.ticker})"

    def get_target_column(self) -> str:
        """
        Target is the log return of the underlying asset.

        Log returns are:
        - Additive over time
        - More closely normally distributed than simple returns
        - Standard in options pricing (Black-Scholes assumes log-normal prices)

        Returns:
            'log_return' — daily log return of underlying
        """
        return 'log_return'

    def get_strategy_config(self) -> Dict[str, List[str]]:
        """
        Options-specific strategy recommendations by volatility regime.

        These are NOT option strategies (straddle, condor, etc.).
        These are distribution estimation strategies — which models
        to weight more heavily when estimating the price distribution.

        Compressed Vol (VIX < 15, high AR1 rho):
        - Stable, predictable — simple models work well
        - BUT: transition risk is elevated (vol can only go up from here)
        - Key risk: underestimating tail probability

        Normal Vol (VIX 15-25, moderate AR1 rho):
        - Balanced regime — ensemble all models
        - Factor graph sensitivity coefficients at default

        Elevated Vol (VIX 25-35, low AR1 rho):
        - Unstable, complex interactions dominate
        - Need robust/complex models
        - Factor graph sensitivities need widening

        Crisis (VIX > 35):
        - All bets off on normal models
        - Fat-tailed distributions mandatory
        - Regime transition probability very high
        - Risk Governor should dominate decision-making

        Returns:
            Dict mapping vol regime types to distribution model strategies
        """
        return {
            'stable': [
                'historical_vol',       # Recent realized vol as forecast
                'seasonal_vol',         # Expiration cycle patterns
                'mean_reversion_vol',   # Vol tends to mean-revert in calm
                'garch_simple',         # GARCH(1,1) for stable vol dynamics
            ],
            'volatile': [
                'garch_gjr',           # Asymmetric GARCH (leverage effect)
                'regime_switching',     # Markov-switching vol model
                'fat_tail_estimator',   # Student-t or skewed-t distribution
                'factor_graph_full',    # Full Bayesian factor propagation
                'jump_diffusion',       # Merton jump-diffusion for gap risk
            ],
            'transitioning': [
                'garch_simple',         # GARCH adapts to transitions
                'regime_switching',     # Designed for regime changes
                'factor_graph_full',    # Factor graph captures regime shifts
                'historical_vol',       # Fallback baseline
                'ensemble_robust',      # Robust combination
            ]
        }

    def get_seasonal_period(self) -> int:
        """
        Options have monthly expiration cycle seasonality.

        Patterns driven by:
        - Monthly options expiration (3rd Friday) — gamma effects
        - Weekly options (every Friday) — pin risk
        - Quarterly expiration (March, June, Sep, Dec) — index rebalancing
        - Earnings cycles (quarterly) — vol crush/expansion

        Primary cycle: monthly (approximately 21 trading days)

        Returns:
            21 (trading days per month, options expiration cycle)
        """
        return 21

    def get_value_units(self) -> str:
        """
        Distribution outputs are in return percentage.

        Returns:
            "return %" — percentage return of underlying
        """
        return "return %"

    def get_feature_config(self) -> Optional[FeatureEngineeringConfig]:
        """
        Options/volatility-specific feature engineering for ML models.

        Include Features:
        - rv_* : Realized volatility (various horizons)
        - iv_* : Implied volatility metrics
        - spread_* : IV-RV spread metrics
        - skew_* : Options skew metrics
        - term_* : Volatility term structure
        - flow_* : Options flow signals (put/call ratio, volume)
        - macro_* : Macro regime indicators

        Exclude:
        - Internal computation columns
        - Raw price data (use returns instead)

        Returns:
            FeatureEngineeringConfig for options domain
        """
        return FeatureEngineeringConfig(
            include_prefixes=[
                'rv_',        # Realized vol (rv_5d, rv_20d, rv_60d)
                'iv_',        # Implied vol metrics (iv_atm, iv_rank, iv_percentile)
                'spread_',    # IV-RV spread metrics
                'skew_',      # Skew metrics (25d put-call skew)
                'term_',      # Vol term structure (front/back ratio)
                'flow_',      # Options flow (put_call_ratio, volume_ratio)
                'macro_',     # Macro signals (rates, credit spreads)
            ],
            include_keywords=[
                'log_return',     # Target: daily log returns
                'vix',            # VIX level
                'volume',         # Underlying volume
                'momentum',       # Price momentum signals
                'mean_reversion', # Mean reversion signals
            ],
            exclude_patterns=[
                'internal_',      # Internal computation columns
                'debug_',         # Debug columns
                'raw_price',      # Use returns, not raw prices
            ],
            use_holiday_features=True,    # Trading holidays affect vol patterns
            use_weather_features=False,   # Not relevant for financial vol
        )

    def get_performance_threshold(self) -> float:
        """
        Distribution accuracy threshold for strategy learning.

        For distribution estimation, we measure accuracy differently
        than point forecasting. This threshold is applied to the
        calibration metric — how well predicted quantiles match reality.

        A calibration score of 0.1 means predicted 5% tails
        actually occur within 4-6% of the time (close to calibrated).

        Returns:
            0.10 — 10% calibration error threshold
        """
        return 0.10

    def get_vol_regime_thresholds(self) -> Dict[str, float]:
        """
        VIX-based volatility regime thresholds.

        These augment the AR(1) regime detection with VIX levels.

        Returns:
            Dict with VIX thresholds for regime classification
        """
        return {
            'compressed_upper': 15.0,   # VIX < 15 = compressed vol
            'normal_upper': 25.0,       # VIX 15-25 = normal
            'elevated_upper': 35.0,     # VIX 25-35 = elevated
            # VIX > 35 = crisis
        }

    def classify_vol_regime(
        self,
        vix_level: float,
        ar1_regime: str,
        rv_iv_spread: Optional[float] = None,
    ) -> Dict[str, any]:
        """
        Composite volatility regime classification.

        Combines:
        1. VIX level (absolute vol regime)
        2. AR(1) regime from ace_core (pattern stability)
        3. RV-IV spread (is vol cheap or expensive?)

        Args:
            vix_level: Current VIX index level
            ar1_regime: Regime from ace_core detector ('stable', 'volatile', 'transitioning')
            rv_iv_spread: Realized vol minus implied vol (negative = IV overpriced)

        Returns:
            Dict with regime classification and metadata
        """
        thresholds = self.get_vol_regime_thresholds()

        # VIX-based regime
        if vix_level < thresholds['compressed_upper']:
            vix_regime = 'compressed'
        elif vix_level < thresholds['normal_upper']:
            vix_regime = 'normal'
        elif vix_level < thresholds['elevated_upper']:
            vix_regime = 'elevated'
        else:
            vix_regime = 'crisis'

        # Map AR(1) to vol regime language
        ar1_mapping = {
            'stable': 'compressed',
            'transitioning': 'normal',
            'volatile': 'elevated',
            'unknown': 'normal',
        }
        ar1_vol_regime = ar1_mapping.get(ar1_regime, 'normal')

        # Composite: use VIX as primary, AR(1) as modifier
        # If they disagree, use the MORE cautious (higher vol) classification
        regime_order = ['compressed', 'normal', 'elevated', 'crisis']
        vix_idx = regime_order.index(vix_regime)
        ar1_idx = regime_order.index(ar1_vol_regime)
        composite_idx = max(vix_idx, ar1_idx)  # More cautious
        composite_regime = regime_order[composite_idx]

        # Transition risk: high when compressed (can only go up)
        # or when VIX and AR(1) disagree
        if composite_regime == 'compressed':
            transition_risk = 0.6  # Vol compression can't last forever
        elif abs(vix_idx - ar1_idx) >= 2:
            transition_risk = 0.7  # Big disagreement = unstable
        elif abs(vix_idx - ar1_idx) == 1:
            transition_risk = 0.4  # Mild disagreement
        else:
            transition_risk = 0.2  # Agreement = relatively stable

        # IV richness assessment
        iv_assessment = 'neutral'
        if rv_iv_spread is not None:
            if rv_iv_spread < -0.05:
                iv_assessment = 'iv_rich'    # IV > RV by >5 vol points — selling premium favorable
            elif rv_iv_spread > 0.05:
                iv_assessment = 'iv_cheap'   # RV > IV — buying premium favorable
            else:
                iv_assessment = 'fair'

        # Map composite regime to ace_core regime types for strategy selection
        ace_regime_map = {
            'compressed': 'stable',
            'normal': 'transitioning',  # Normal vol = moderate uncertainty
            'elevated': 'volatile',
            'crisis': 'volatile',
        }
        ace_regime = ace_regime_map[composite_regime]

        return {
            'composite_regime': composite_regime,
            'vix_regime': vix_regime,
            'ar1_regime': ar1_regime,
            'vix_level': vix_level,
            'transition_risk': transition_risk,
            'iv_assessment': iv_assessment,
            'rv_iv_spread': rv_iv_spread,
            'ace_regime': ace_regime,  # For feeding back to ace_core
            'recommended_strategies': self.get_strategy_config().get(ace_regime, []),
        }

    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Options/volatility-specific data preprocessing.

        Steps:
        1. Ensure date column is datetime and sorted
        2. Compute log returns from close prices
        3. Compute realized volatility at multiple horizons
        4. Validate return values are reasonable
        5. Flag overnight gaps vs intraday moves

        Args:
            df: Raw price data (must have 'Close' column)

        Returns:
            pd.DataFrame: Preprocessed with returns and vol features
        """
        df = df.copy()

        # Ensure sorted by date
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.sort_values('Date').reset_index(drop=True)
        elif isinstance(df.index, pd.DatetimeIndex):
            df = df.sort_index()

        # Compute log returns
        if 'Close' in df.columns:
            df['log_return'] = np.log(df['Close'] / df['Close'].shift(1))
            df['simple_return'] = df['Close'].pct_change()

            # Realized volatility at multiple horizons (annualized)
            sqrt_252 = np.sqrt(252)
            df['rv_5d'] = df['log_return'].rolling(5).std() * sqrt_252
            df['rv_20d'] = df['log_return'].rolling(20).std() * sqrt_252
            df['rv_60d'] = df['log_return'].rolling(60).std() * sqrt_252

            # Momentum
            df['momentum_5d'] = df['Close'].pct_change(5)
            df['momentum_20d'] = df['Close'].pct_change(20)

            # Volume ratio (relative to 20-day average)
            if 'Volume' in df.columns:
                df['volume_ratio_20d'] = df['Volume'] / df['Volume'].rolling(20).mean()

        # Drop NaN rows from initial calculations
        # Don't drop yet — let downstream decide how much history to require

        return df

    def validate_data(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate options/volatility data quality.

        Checks:
        - Close price column present
        - Sufficient history (minimum 60 days for vol estimation)
        - No extreme return outliers (potential data errors)
        - No all-zero prices
        - Reasonable price range

        Args:
            df: Price dataframe to validate

        Returns:
            Tuple of (is_valid, error_messages)
        """
        is_valid, errors = super().validate_data(df)

        # Check for Close price column
        if 'Close' not in df.columns:
            errors.append("No 'Close' column found — required for return computation")

        # Check for sufficient history
        if len(df) < 60:
            errors.append(f"Insufficient history: {len(df)} days (minimum 60 for vol estimation)")

        # Validate price data
        if 'Close' in df.columns:
            prices = df['Close'].dropna()

            if len(prices) == 0:
                errors.append("All Close prices are NaN")
            elif (prices <= 0).any():
                errors.append(f"Non-positive prices detected: {(prices <= 0).sum()} rows")
            else:
                # Check for suspicious returns (potential data errors)
                log_returns = np.log(prices / prices.shift(1)).dropna()
                max_return = log_returns.abs().max()

                # Single-day return > 50% is suspicious (even for volatile stocks)
                if max_return > 0.5:
                    errors.append(
                        f"Extreme daily return detected: {max_return*100:.1f}% "
                        f"(potential data error — verify)"
                    )

                # Check for zero-volume days (might indicate stale data)
                if 'Volume' in df.columns:
                    zero_vol_pct = (df['Volume'] == 0).mean() * 100
                    if zero_vol_pct > 5:
                        errors.append(
                            f"{zero_vol_pct:.1f}% of days have zero volume "
                            f"(potential data quality issue)"
                        )

        return (len(errors) == 0, errors)

    def get_recommended_models(self) -> List[str]:
        """
        Recommended baseline models for volatility/return forecasting.

        These serve as baselines that the full factor graph + Monte Carlo
        engine must beat to justify its complexity.

        Returns:
            List of baseline model names
        """
        return [
            'historical_vol',     # RV20 as forecast for next 20-day vol
            'seasonal_vol',       # Expiration cycle patterns
            'naive_implied',      # "Market is right" — use IV as forecast
            'garch_simple',       # GARCH(1,1)
        ]

    def get_distribution_output_config(self) -> Dict:
        """
        Configuration for distribution output format.

        This defines what the distribution engine should produce.

        Returns:
            Dict with output specification
        """
        return {
            'quantiles': [0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99],
            'tail_thresholds': [0.05, 0.10, 0.15, 0.20, 0.30],  # P(|return| > X%)
            'output_metrics': [
                'expected_move',        # 1-sigma expected absolute move
                'expected_move_up',     # Upside expected move
                'expected_move_down',   # Downside expected move
                'skewness',             # Distribution skew
                'kurtosis',             # Excess kurtosis (fat tails)
                'tail_ratio',           # P(up tail) / P(down tail)
            ],
            'confidence_output': True,  # Include confidence-in-distribution score
            'n_simulations': 10000,     # Monte Carlo sample count
        }


if __name__ == '__main__':  # pragma: no cover
    """Demonstration of OptionsAdapter"""

    print("Options Adapter — Configuration Demo")
    print("=" * 70)
    print()

    # Create adapter
    adapter = OptionsAdapter(ticker="LOW")

    print(f"Domain: {adapter.name}")
    print(f"Target Column: {adapter.get_target_column()}")
    print(f"Seasonal Period: {adapter.get_seasonal_period()} trading days (monthly opex)")
    print(f"Value Units: {adapter.get_value_units()}")
    print(f"Performance Threshold: {adapter.get_performance_threshold()} calibration error")
    print()

    print("Strategy Configuration (Distribution Models by Regime):")
    print("-" * 70)
    for regime, strategies in adapter.get_strategy_config().items():
        print(f"\n{regime.upper()} Regime:")
        for strategy in strategies:
            print(f"  - {strategy}")
    print()

    print("Vol Regime Thresholds:")
    print("-" * 70)
    thresholds = adapter.get_vol_regime_thresholds()
    print(f"  Compressed: VIX < {thresholds['compressed_upper']}")
    print(f"  Normal:     VIX {thresholds['compressed_upper']}-{thresholds['normal_upper']}")
    print(f"  Elevated:   VIX {thresholds['normal_upper']}-{thresholds['elevated_upper']}")
    print(f"  Crisis:     VIX > {thresholds['elevated_upper']}")
    print()

    # Test composite regime classification
    print("Composite Regime Classification Examples:")
    print("-" * 70)

    test_cases = [
        (12.0, 'stable', -0.03),
        (18.0, 'stable', -0.08),
        (22.0, 'transitioning', 0.02),
        (30.0, 'volatile', 0.10),
        (45.0, 'volatile', 0.15),
    ]

    for vix, ar1, spread in test_cases:
        result = adapter.classify_vol_regime(vix, ar1, spread)
        print(f"\n  VIX={vix:.0f}, AR1={ar1}, RV-IV spread={spread:+.2f}")
        print(f"  Composite: {result['composite_regime']}")
        print(f"  Transition risk: {result['transition_risk']:.1f}")
        print(f"  IV assessment: {result['iv_assessment']}")
        print(f"  ACE regime: {result['ace_regime']}")
        print(f"  Strategies: {result['recommended_strategies'][:3]}...")

    print()

    # Test with ace_core integration
    print("=" * 70)
    print("ACE_CORE INTEGRATION")
    print("=" * 70)

    ensemble = adapter.create_ensemble(ar1_window=20, ar1_historical_window=60)
    print(f"  Ensemble created for {adapter.name}")
    print(f"  Target column: {ensemble.target_col}")

    detector = adapter.create_regime_detector(window_size=20)
    print(f"  Regime detector created")

    # Test with synthetic return data
    import numpy as np
    np.random.seed(42)
    returns = np.random.normal(0, 0.02, 200)  # 200 days of ~2% daily vol
    state = detector.detect_regime(returns)
    print(f"  Synthetic data regime: {state.regime_type}, rho={state.current_rho:.3f}")

    print()
    print("Distribution Output Config:")
    config = adapter.get_distribution_output_config()
    print(f"  Quantiles: {config['quantiles']}")
    print(f"  Tail thresholds: {config['tail_thresholds']}")
    print(f"  Simulations: {config['n_simulations']}")
    print()
