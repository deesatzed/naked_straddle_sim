#!/usr/bin/env python3
"""
Tests for data ingestion layer — all tests use REAL API calls.

No mocks. These tests verify actual data feed connectivity.
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.price_feed import PriceFeed
from data.options_chain import OptionsChainFeed, OptionsChain
from data.macro_feed import MacroFeed


class TestPriceFeed:
    """Test real price data fetching via yfinance"""

    def setup_method(self):
        self.feed = PriceFeed("LOW")

    def test_get_history_default(self):
        hist = self.feed.get_history(period="1mo")
        assert not hist.empty
        assert 'Close' in hist.columns
        assert 'Volume' in hist.columns
        assert 'Date' in hist.columns
        assert len(hist) >= 15  # ~21 trading days per month

    def test_get_history_date_range(self):
        hist = self.feed.get_history(start="2025-01-01", end="2025-03-01")
        assert not hist.empty
        assert len(hist) >= 30

    def test_history_sorted_chronologically(self):
        hist = self.feed.get_history(period="3mo")
        dates = hist['Date'].values
        for i in range(len(dates) - 1):
            assert dates[i] <= dates[i + 1]

    def test_prices_positive(self):
        hist = self.feed.get_history(period="1mo")
        assert (hist['Close'] > 0).all()
        assert (hist['Volume'] >= 0).all()

    def test_get_current_price(self):
        current = self.feed.get_current_price()
        assert current['ticker'] == 'LOW'
        assert current['price'] > 0
        assert isinstance(current['volume'], int)
        assert 'change_pct' in current

    def test_get_returns(self):
        returns = self.feed.get_returns(period="3mo")
        assert 'log_return' in returns.columns
        assert 'rv_20d' in returns.columns
        assert 'momentum_20d' in returns.columns

        # Log returns should be reasonable (no 100% daily moves)
        log_ret = returns['log_return'].dropna()
        assert log_ret.abs().max() < 0.3  # 30% daily move = extreme

        # Realized vol should be annualized and positive
        rv = returns['rv_20d'].dropna()
        assert (rv > 0).all()
        assert rv.median() < 1.0  # Annualized vol < 100%

    def test_invalid_ticker_raises(self):
        feed = PriceFeed("ZZZZZZINVALID12345")
        with pytest.raises(ValueError):
            feed.get_history(period="1mo")


class TestOptionsChainFeed:
    """Test real options chain fetching via yfinance"""

    def setup_method(self):
        self.feed = OptionsChainFeed("LOW")

    def test_get_expirations(self):
        exps = self.feed.get_expirations()
        assert len(exps) > 0
        # Should be date strings
        for exp in exps[:3]:
            # Verify it's a parseable date
            pd.Timestamp(exp)

    def test_get_chain(self):
        exps = self.feed.get_expirations()
        chain = self.feed.get_chain(expiration=exps[0])

        assert isinstance(chain, OptionsChain)
        assert chain.ticker == 'LOW'
        assert chain.underlying_price > 0
        assert len(chain.calls) > 0
        assert len(chain.puts) > 0

    def test_chain_strikes_sorted(self):
        exps = self.feed.get_expirations()
        chain = self.feed.get_chain(expiration=exps[0])

        call_strikes = [c.strike for c in chain.calls]
        put_strikes = [p.strike for p in chain.puts]

        assert call_strikes == sorted(call_strikes)
        assert put_strikes == sorted(put_strikes)

    def test_chain_atm_strike(self):
        exps = self.feed.get_expirations()
        chain = self.feed.get_chain(expiration=exps[0])

        atm = chain.atm_strike
        # ATM should be close to underlying
        assert abs(atm - chain.underlying_price) / chain.underlying_price < 0.10

    def test_chain_iv_positive(self):
        exps = self.feed.get_expirations()
        chain = self.feed.get_chain(expiration=exps[0])

        # At least some contracts should have IV
        call_ivs = [c.implied_volatility for c in chain.calls if c.implied_volatility > 0]
        assert len(call_ivs) > 0, "No calls with IV > 0"

    def test_get_atm_iv(self):
        exps = self.feed.get_expirations()
        chain = self.feed.get_chain(expiration=exps[0])
        atm_iv = chain.get_atm_iv()

        assert 'atm_strike' in atm_iv
        assert 'avg_iv' in atm_iv
        # ATM IV should be reasonable (5% to 200% annualized)
        if atm_iv['avg_iv'] is not None:
            assert 0.05 < atm_iv['avg_iv'] < 2.0

    def test_get_straddle_price(self):
        exps = self.feed.get_expirations()
        chain = self.feed.get_chain(expiration=exps[0])
        straddle = chain.get_straddle_price()

        if straddle['straddle_price'] is not None:
            assert straddle['straddle_price'] > 0
            assert 0 < straddle['expected_move_pct'] < 0.5

    def test_to_dataframe(self):
        exps = self.feed.get_expirations()
        chain = self.feed.get_chain(expiration=exps[0])
        df = chain.to_dataframe()

        assert not df.empty
        assert 'strike' in df.columns
        assert 'type' in df.columns
        assert 'iv' in df.columns
        assert set(df['type'].unique()).issubset({'call', 'put'})

    def test_iv_surface(self):
        surface = self.feed.get_iv_surface(n_expirations=2, min_oi=0)
        assert not surface.empty
        assert 'strike' in surface.columns
        assert 'moneyness' in surface.columns
        assert 'call_iv' in surface.columns
        assert surface['expiration'].nunique() >= 1


class TestMacroFeed:
    """Test FRED macro data feed"""

    def setup_method(self):
        self.feed = MacroFeed()

    def test_availability_check(self):
        # Should return True or False without error
        result = self.feed.is_available
        assert isinstance(result, bool)

    @pytest.mark.skipif(
        not MacroFeed().is_available,
        reason="FRED_API_KEY not configured"
    )
    def test_get_series_vix(self):
        data = self.feed.get_series('VIXCLS', start='2025-01-01')
        assert len(data) > 0
        assert data.iloc[-1] > 0  # VIX should be positive

    @pytest.mark.skipif(
        not MacroFeed().is_available,
        reason="FRED_API_KEY not configured"
    )
    def test_get_series_treasury(self):
        data = self.feed.get_series('DGS10', start='2025-01-01')
        assert len(data) > 0
        # 10-year yield should be 0-15% range
        assert 0 < data.iloc[-1] < 15

    @pytest.mark.skipif(
        not MacroFeed().is_available,
        reason="FRED_API_KEY not configured"
    )
    def test_macro_snapshot(self):
        snapshot = self.feed.get_macro_snapshot()
        assert len(snapshot) > 0
        # At least VIX should be available
        assert 'vix' in snapshot

    @pytest.mark.skipif(
        not MacroFeed().is_available,
        reason="FRED_API_KEY not configured"
    )
    def test_factor_graph_inputs(self):
        inputs = self.feed.get_factor_graph_inputs()
        assert isinstance(inputs, dict)
        # Should have at least some values
        assert len(inputs) > 0

    def test_not_configured_returns_empty_factor_inputs(self):
        """When FRED not configured, factor graph inputs should be empty dict (not error)"""
        feed = MacroFeed(api_key='')
        inputs = feed.get_factor_graph_inputs()
        assert inputs == {}
