#!/usr/bin/env python3
"""
Macro Data Feed — Fetches real macroeconomic data from FRED API.

FRED (Federal Reserve Economic Data) is free, stable, and authoritative.
Get API key at: https://fred.stlouisfed.org/docs/api/api_key.html

All data is REAL — fetched directly from the Federal Reserve.
"""

import os
import pandas as pd
import numpy as np
from typing import Optional, Dict, List
from datetime import datetime, timedelta
from dotenv import load_dotenv


# Standard FRED series IDs for the factor graph
MACRO_SERIES = {
    # Interest rates
    'fed_funds_rate': 'DFF',           # Federal Funds Effective Rate (daily)
    'ten_year_yield': 'DGS10',         # 10-Year Treasury Constant Maturity (daily)
    'two_year_yield': 'DGS2',          # 2-Year Treasury (daily)
    'mortgage_rate': 'MORTGAGE30US',   # 30-Year Fixed Mortgage Rate (weekly)
    'yield_curve': 'T10Y2Y',           # 10Y-2Y Spread (daily)

    # Volatility / Financial conditions
    'vix': 'VIXCLS',                   # CBOE VIX (daily)
    'credit_spread': 'BAMLH0A0HYM2',  # ICE BofA High Yield Spread (daily)
    'financial_stress': 'STLFSI2',     # St. Louis Fed Financial Stress Index (weekly)

    # Economic activity
    'gdp_growth': 'A191RL1Q225SBEA',  # Real GDP Growth Rate (quarterly)
    'unemployment': 'UNRATE',          # Unemployment Rate (monthly)
    'inflation_cpi': 'CPIAUCSL',       # CPI All Items (monthly)
    'inflation_pce': 'PCEPI',          # PCE Price Index (monthly)
    'consumer_confidence': 'UMCSENT',  # U of Michigan Consumer Sentiment (monthly)

    # Housing
    'housing_starts': 'HOUST',         # Housing Starts (monthly, thousands)
    'existing_home_sales': 'EXHOSLUSM495S',  # Existing Home Sales (monthly)
    'home_price_index': 'CSUSHPINSA',  # Case-Shiller Home Price Index (monthly)

    # Labor / Income
    'disposable_income': 'DSPIC96',    # Real Disposable Personal Income (monthly)
    'initial_claims': 'ICSA',          # Initial Unemployment Claims (weekly)
}


class MacroFeed:
    """
    Fetches macroeconomic data from FRED API.

    Requires FRED_API_KEY in environment or .env file.
    Free to use — register at https://fred.stlouisfed.org/docs/api/api_key.html
    """

    def __init__(self, api_key: Optional[str] = None):
        """
        Args:
            api_key: FRED API key. If None, reads from FRED_API_KEY env var.
        """
        if api_key is None:
            load_dotenv()
            api_key = os.getenv('FRED_API_KEY', '')

        self.api_key = api_key
        self._fred = None

        if self.api_key:
            try:
                from fredapi import Fred
                self._fred = Fred(api_key=self.api_key)
            except Exception as e:
                print(f"Warning: Could not initialize FRED client: {e}")

    @property
    def is_available(self) -> bool:
        """Check if FRED API is configured and available"""
        return self._fred is not None and bool(self.api_key)

    def get_series(
        self,
        series_id: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.Series:
        """
        Fetch a single FRED series.

        Args:
            series_id: FRED series ID (e.g., 'DGS10', 'VIXCLS')
            start: Start date (YYYY-MM-DD)
            end: End date (YYYY-MM-DD)

        Returns:
            pd.Series with datetime index

        Raises:
            RuntimeError: If FRED API not configured
            ValueError: If series not found
        """
        if not self.is_available:
            raise RuntimeError(
                "FRED API key not configured. "
                "Set FRED_API_KEY in .env or pass api_key to constructor. "
                "Get free key at: https://fred.stlouisfed.org/docs/api/api_key.html"
            )

        try:
            data = self._fred.get_series(
                series_id,
                observation_start=start,
                observation_end=end,
            )
            return data.dropna()
        except Exception as e:
            raise ValueError(f"Failed to fetch FRED series {series_id}: {e}")

    def get_macro_snapshot(
        self,
        start: Optional[str] = None,
    ) -> Dict[str, Dict]:
        """
        Fetch current values for all standard macro series.

        Args:
            start: Start date for historical context (default: 1 year ago)

        Returns:
            Dict mapping series name to {value, date, series_id, history_available}
        """
        if not self.is_available:
            raise RuntimeError("FRED API key not configured")

        if start is None:
            start = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')

        snapshot = {}

        for name, series_id in MACRO_SERIES.items():
            try:
                data = self.get_series(series_id, start=start)
                if len(data) > 0:
                    latest_value = float(data.iloc[-1])
                    latest_date = data.index[-1].strftime('%Y-%m-%d')
                    snapshot[name] = {
                        'value': latest_value,
                        'date': latest_date,
                        'series_id': series_id,
                        'n_observations': len(data),
                    }
                else:
                    snapshot[name] = {
                        'value': None,
                        'date': None,
                        'series_id': series_id,
                        'error': 'No data returned',
                    }
            except Exception as e:
                snapshot[name] = {
                    'value': None,
                    'date': None,
                    'series_id': series_id,
                    'error': str(e),
                }

        return snapshot

    def get_factor_graph_inputs(
        self,
        start: Optional[str] = None,
    ) -> Dict[str, float]:
        """
        Get current macro values formatted for factor graph node injection.

        Returns dict mapping factor graph node IDs to their current real values.
        These replace AI-estimated means with actual data.

        Args:
            start: Start date for series lookup

        Returns:
            Dict mapping node_id to current value
        """
        if not self.is_available:
            return {}  # Return empty if FRED not configured — factor graph uses AI estimates

        snapshot = self.get_macro_snapshot(start=start)

        # Map FRED series to factor graph node IDs
        node_mapping = {
            'fed_funds_rate': 'fed_funds_rate',
            'ten_year_yield': 'ten_year_yield',
            'mortgage_rate': 'mortgage_rate',
            'vix': 'vix_level',
            'gdp_growth': 'gdp_growth',
            'unemployment': 'unemployment',
            'inflation_cpi': 'inflation_cpi',
            'consumer_confidence': 'consumer_confidence',
            'housing_starts': 'housing_starts',
            'existing_home_sales': 'existing_home_sales',
            'disposable_income': 'disposable_income_growth',
        }

        factor_inputs = {}
        for series_name, node_id in node_mapping.items():
            if series_name in snapshot and snapshot[series_name]['value'] is not None:
                value = snapshot[series_name]['value']

                # Convert units where needed
                if series_name in ('ten_year_yield', 'fed_funds_rate', 'mortgage_rate'):
                    value = value / 100.0  # FRED reports as percentage, factor graph uses decimal
                elif series_name == 'housing_starts':
                    value = value / 1000.0  # FRED reports in thousands, factor graph uses millions

                factor_inputs[node_id] = value

        return factor_inputs


if __name__ == '__main__':  # pragma: no cover
    print("Macro Feed — Live Test")
    print("=" * 70)

    feed = MacroFeed()

    if not feed.is_available:
        print("\n  FRED_API_KEY not configured.")
        print("  Set FRED_API_KEY in .env file.")
        print("  Get free key at: https://fred.stlouisfed.org/docs/api/api_key.html")
    else:
        # Get snapshot
        snapshot = feed.get_macro_snapshot()
        print(f"\nMacro Snapshot ({len(snapshot)} series):")

        for name, data in snapshot.items():
            if data['value'] is not None:
                print(f"  {name:30s} = {data['value']:>10.2f}  ({data['date']})")
            else:
                print(f"  {name:30s} = ERROR: {data.get('error', 'unknown')}")

        # Get factor graph inputs
        print(f"\nFactor Graph Inputs:")
        fg_inputs = feed.get_factor_graph_inputs()
        for node_id, value in fg_inputs.items():
            print(f"  {node_id:30s} = {value:.4f}")
