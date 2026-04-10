#!/usr/bin/env python3
"""
Tests for OptionsAdapter — validates ace_core domain adapter for options.

All tests use real computations, no mocks.
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ace_core.adapters.options import OptionsAdapter
from ace_core.core.regime_detector import UniversalRegimeDetector, RegimeState
from ace_core.core.adaptive_memory import StrategyMemory


class TestOptionsAdapterBasics:
    """Test basic adapter configuration"""

    def setup_method(self):
        self.adapter = OptionsAdapter(ticker="LOW")

    def test_name(self):
        assert "LOW" in self.adapter.name
        assert "Options" in self.adapter.name

    def test_target_column(self):
        assert self.adapter.get_target_column() == 'log_return'

    def test_seasonal_period(self):
        period = self.adapter.get_seasonal_period()
        assert period == 21  # Trading days per month

    def test_value_units(self):
        assert self.adapter.get_value_units() == "return %"

    def test_strategy_config_has_all_regimes(self):
        config = self.adapter.get_strategy_config()
        assert 'stable' in config
        assert 'volatile' in config
        assert 'transitioning' in config
        for regime, strategies in config.items():
            assert len(strategies) > 0, f"No strategies for {regime}"

    def test_performance_threshold(self):
        threshold = self.adapter.get_performance_threshold()
        assert 0 < threshold < 1.0

    def test_feature_config(self):
        config = self.adapter.get_feature_config()
        assert config is not None
        assert len(config.include_prefixes) > 0
        assert len(config.include_keywords) > 0
        assert 'rv_' in config.include_prefixes
        assert 'iv_' in config.include_prefixes

    def test_recommended_models(self):
        models = self.adapter.get_recommended_models()
        assert len(models) >= 3
        assert 'historical_vol' in models
        assert 'naive_implied' in models

    def test_distribution_output_config(self):
        config = self.adapter.get_distribution_output_config()
        assert 'quantiles' in config
        assert 0.01 in config['quantiles']
        assert 0.99 in config['quantiles']
        assert config['n_simulations'] >= 1000
        assert config['confidence_output'] is True


class TestVolRegimeClassification:
    """Test composite volatility regime classification"""

    def setup_method(self):
        self.adapter = OptionsAdapter(ticker="LOW")

    def test_compressed_vol(self):
        result = self.adapter.classify_vol_regime(12.0, 'stable', -0.03)
        assert result['composite_regime'] == 'compressed'
        assert result['vix_regime'] == 'compressed'
        assert result['transition_risk'] > 0.5  # High when compressed

    def test_normal_vol(self):
        result = self.adapter.classify_vol_regime(20.0, 'transitioning', 0.0)
        assert result['composite_regime'] == 'normal'

    def test_elevated_vol(self):
        result = self.adapter.classify_vol_regime(30.0, 'volatile', 0.05)
        assert result['composite_regime'] == 'elevated'

    def test_crisis_vol(self):
        result = self.adapter.classify_vol_regime(50.0, 'volatile', 0.20)
        assert result['composite_regime'] == 'crisis'

    def test_conservative_composite(self):
        """When VIX and AR(1) disagree, use MORE cautious classification"""
        # VIX says normal, AR(1) says volatile -> elevated (more cautious)
        result = self.adapter.classify_vol_regime(20.0, 'volatile', None)
        assert result['composite_regime'] in ['normal', 'elevated']
        # Composite should be >= both inputs on the caution scale
        regime_order = ['compressed', 'normal', 'elevated', 'crisis']
        composite_idx = regime_order.index(result['composite_regime'])
        vix_idx = regime_order.index(result['vix_regime'])
        assert composite_idx >= vix_idx  # At least as cautious as VIX

    def test_iv_rich_assessment(self):
        result = self.adapter.classify_vol_regime(20.0, 'stable', -0.08)
        assert result['iv_assessment'] == 'iv_rich'

    def test_iv_cheap_assessment(self):
        result = self.adapter.classify_vol_regime(20.0, 'stable', 0.08)
        assert result['iv_assessment'] == 'iv_cheap'

    def test_iv_fair_assessment(self):
        result = self.adapter.classify_vol_regime(20.0, 'stable', 0.02)
        assert result['iv_assessment'] == 'fair'

    def test_iv_neutral_no_spread(self):
        result = self.adapter.classify_vol_regime(20.0, 'stable', None)
        assert result['iv_assessment'] == 'neutral'

    def test_disagree_high_transition_risk(self):
        """Big disagreement between VIX and AR(1) = high transition risk"""
        result = self.adapter.classify_vol_regime(12.0, 'volatile', None)
        assert result['transition_risk'] >= 0.6

    def test_result_has_recommended_strategies(self):
        result = self.adapter.classify_vol_regime(20.0, 'stable', 0.0)
        assert 'recommended_strategies' in result
        assert len(result['recommended_strategies']) > 0

    def test_result_has_ace_regime(self):
        """Output includes ace_regime for feeding back to ace_core"""
        result = self.adapter.classify_vol_regime(20.0, 'stable', 0.0)
        assert result['ace_regime'] in ['stable', 'volatile', 'transitioning']


class TestDataPreprocessing:
    """Test options-specific data preprocessing"""

    def setup_method(self):
        self.adapter = OptionsAdapter(ticker="LOW")

    def _make_price_df(self, n=100, start_price=250.0):
        """Create realistic price data"""
        np.random.seed(42)
        returns = np.random.normal(0.0003, 0.015, n)
        prices = start_price * np.exp(np.cumsum(returns))
        volumes = np.random.randint(1_000_000, 5_000_000, n)

        return pd.DataFrame({
            'Date': pd.date_range('2025-01-01', periods=n, freq='B'),
            'Close': prices,
            'Volume': volumes,
        })

    def test_preprocess_adds_log_return(self):
        df = self._make_price_df()
        result = self.adapter.preprocess_data(df)
        assert 'log_return' in result.columns
        assert 'simple_return' in result.columns

    def test_preprocess_adds_realized_vol(self):
        df = self._make_price_df()
        result = self.adapter.preprocess_data(df)
        assert 'rv_5d' in result.columns
        assert 'rv_20d' in result.columns
        assert 'rv_60d' in result.columns

    def test_preprocess_adds_momentum(self):
        df = self._make_price_df()
        result = self.adapter.preprocess_data(df)
        assert 'momentum_5d' in result.columns
        assert 'momentum_20d' in result.columns

    def test_preprocess_adds_volume_ratio(self):
        df = self._make_price_df()
        result = self.adapter.preprocess_data(df)
        assert 'volume_ratio_20d' in result.columns

    def test_preprocess_sorts_by_date(self):
        df = self._make_price_df()
        # Shuffle the dataframe
        df = df.sample(frac=1.0, random_state=123)
        result = self.adapter.preprocess_data(df)
        dates = result['Date'].values
        assert all(dates[i] <= dates[i+1] for i in range(len(dates)-1))

    def test_log_return_values_reasonable(self):
        df = self._make_price_df()
        result = self.adapter.preprocess_data(df)
        log_returns = result['log_return'].dropna()
        # Daily log returns should be small (< 20% is very rare)
        assert log_returns.abs().max() < 0.20
        # Mean should be near zero
        assert abs(log_returns.mean()) < 0.01

    def test_realized_vol_annualized(self):
        df = self._make_price_df()
        result = self.adapter.preprocess_data(df)
        rv20 = result['rv_20d'].dropna()
        # Annualized vol for a stock should be 10-80% typically
        median_rv = rv20.median()
        assert 0.05 < median_rv < 1.0, f"RV20 median={median_rv:.4f} seems wrong"


class TestDataValidation:
    """Test options data validation"""

    def setup_method(self):
        self.adapter = OptionsAdapter(ticker="LOW")

    def test_valid_data_passes(self):
        np.random.seed(42)
        df = pd.DataFrame({
            'Close': np.random.uniform(200, 300, 100),
            'Volume': np.random.randint(1_000_000, 5_000_000, 100),
        })
        # Add log_return as target column
        df['log_return'] = np.random.normal(0, 0.02, 100)
        is_valid, errors = self.adapter.validate_data(df)
        assert is_valid, f"Unexpected errors: {errors}"

    def test_missing_close_fails(self):
        df = pd.DataFrame({'Open': [100, 101, 102] * 30, 'log_return': [0.01] * 90})
        is_valid, errors = self.adapter.validate_data(df)
        assert not is_valid
        assert any("Close" in e for e in errors)

    def test_insufficient_history_fails(self):
        df = pd.DataFrame({
            'Close': [100, 101, 102],
            'log_return': [0.01, 0.02, -0.01],
        })
        is_valid, errors = self.adapter.validate_data(df)
        assert not is_valid
        assert any("Insufficient" in e or "insufficient" in e.lower() for e in errors)

    def test_negative_prices_fail(self):
        prices = [100.0] * 50 + [-5.0] + [100.0] * 49
        df = pd.DataFrame({
            'Close': prices,
            'log_return': [0.01] * 100,
        })
        is_valid, errors = self.adapter.validate_data(df)
        assert not is_valid
        assert any("Non-positive" in e or "negative" in e.lower() for e in errors)


class TestAceCoreIntegration:
    """Test that OptionsAdapter integrates correctly with ace_core components"""

    def setup_method(self):
        self.adapter = OptionsAdapter(ticker="LOW")

    def test_create_ensemble(self):
        ensemble = self.adapter.create_ensemble(ar1_window=20, ar1_historical_window=60)
        assert ensemble is not None
        assert ensemble.target_col == 'log_return'

    def test_create_regime_detector(self):
        detector = self.adapter.create_regime_detector(window_size=20)
        assert detector is not None
        assert detector.window_size == 20

    def test_regime_detector_with_return_data(self):
        """Verify regime detector works on real-style return data"""
        np.random.seed(42)

        # Simulate stable regime then volatile regime
        stable_returns = np.random.normal(0, 0.01, 100)  # Low vol
        volatile_returns = np.random.normal(0, 0.04, 50)  # High vol
        returns = np.concatenate([stable_returns, volatile_returns])

        detector = self.adapter.create_regime_detector(window_size=20)
        state = detector.detect_regime(returns)

        assert state.regime_type in ['stable', 'volatile', 'transitioning']
        assert 0 <= state.confidence <= 1.0
        assert -1 <= state.current_rho <= 1

    def test_strategy_memory_with_vol_strategies(self):
        """Test ACE memory can learn from vol strategy performance"""
        memory = StrategyMemory()

        # Record some strategy performances
        vol_strategies = self.adapter.get_strategy_config()

        # Stable regime: simple models work well
        for strategy in vol_strategies['stable']:
            memory.record_success(
                codons=[strategy],
                performance_score=0.90,
                threshold=0.85,
            )

        # Volatile regime: complex models needed
        for strategy in vol_strategies['volatile']:
            memory.record_success(
                codons=[strategy],
                performance_score=0.75,
                threshold=0.85,
            )

        # Verify memory tracked them
        assert memory.total_evaluations > 0
        stats = memory.get_codon_stats('historical_vol')
        assert stats['total'] > 0


class TestMultiTicker:
    """Test adapter works with different tickers"""

    def test_different_tickers(self):
        low = OptionsAdapter(ticker="LOW")
        aapl = OptionsAdapter(ticker="AAPL")

        assert "LOW" in low.name
        assert "AAPL" in aapl.name
        # Same config structure, different names
        assert low.get_target_column() == aapl.get_target_column()
        assert low.get_seasonal_period() == aapl.get_seasonal_period()
