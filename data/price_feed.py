#!/usr/bin/env python3
"""
Price Feed — Historical and current price data via yfinance.

Fetches real market data for underlying assets.
No mocks, no cached responses, no placeholders.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from typing import Optional, Dict
from datetime import datetime, timedelta


class PriceFeed:
    """
    Fetches historical and current price data for a given ticker.

    Uses yfinance as the primary data source (free).
    All data is REAL — fetched directly from Yahoo Finance.
    """

    def __init__(self, ticker: str):
        """
        Args:
            ticker: Stock ticker symbol (e.g., 'LOW', 'AAPL')
        """
        self.ticker = ticker
        self._yf_ticker = yf.Ticker(ticker)

    def get_history(
        self,
        start: Optional[str] = None,
        end: Optional[str] = None,
        period: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Fetch historical price data.

        Args:
            start: Start date (YYYY-MM-DD). If None, uses period.
            end: End date (YYYY-MM-DD). If None, defaults to today.
            period: yfinance period string ('1y', '2y', '5y', 'max'). Used if start is None.

        Returns:
            DataFrame with columns: Date, Open, High, Low, Close, Volume
            Sorted chronologically.

        Raises:
            ValueError: If no data returned
        """
        if start is not None:
            hist = self._yf_ticker.history(start=start, end=end)
        elif period is not None:
            hist = self._yf_ticker.history(period=period)
        else:
            hist = self._yf_ticker.history(period="1y")

        if hist.empty:
            raise ValueError(
                f"No price data returned for {self.ticker}. "
                f"Check ticker symbol and date range."
            )

        # Clean up the DataFrame
        hist = hist.reset_index()

        # Ensure we have the columns we need
        required_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        # yfinance sometimes uses different column names
        if 'Date' not in hist.columns and hist.index.name == 'Date':
            hist = hist.reset_index()

        # Convert timezone-aware dates to timezone-naive for consistency
        if hasattr(hist['Date'].dtype, 'tz') and hist['Date'].dtype.tz is not None:
            hist['Date'] = hist['Date'].dt.tz_localize(None)

        hist = hist.sort_values('Date').reset_index(drop=True)

        return hist[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]

    def get_current_price(self) -> Dict:
        """
        Get current/latest price information.

        Returns:
            Dict with: price, previous_close, change, change_pct, volume, timestamp
        """
        info = self._yf_ticker.info
        hist = self._yf_ticker.history(period="2d")

        if hist.empty:
            raise ValueError(f"No current price data for {self.ticker}")

        latest = hist.iloc[-1]
        prev = hist.iloc[-2] if len(hist) > 1 else latest

        price = float(latest['Close'])
        prev_close = float(prev['Close'])
        change = price - prev_close
        change_pct = change / prev_close if prev_close != 0 else 0

        return {
            'ticker': self.ticker,
            'price': price,
            'previous_close': prev_close,
            'change': change,
            'change_pct': change_pct,
            'volume': int(latest['Volume']),
            'date': hist.index[-1].strftime('%Y-%m-%d'),
        }

    def get_returns(
        self,
        start: Optional[str] = None,
        end: Optional[str] = None,
        period: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Fetch price history and compute returns + volatility features.

        Returns DataFrame with:
        - Original OHLCV data
        - log_return: Daily log returns
        - simple_return: Daily simple returns
        - rv_5d, rv_20d, rv_60d: Realized volatility (annualized)
        - momentum_5d, momentum_20d: Price momentum

        Args:
            start, end, period: Same as get_history()

        Returns:
            DataFrame with price data + computed return/vol features
        """
        hist = self.get_history(start=start, end=end, period=period)

        # Compute returns
        hist['log_return'] = np.log(hist['Close'] / hist['Close'].shift(1))
        hist['simple_return'] = hist['Close'].pct_change()

        # Realized volatility (annualized)
        sqrt_252 = np.sqrt(252)
        hist['rv_5d'] = hist['log_return'].rolling(5).std() * sqrt_252
        hist['rv_20d'] = hist['log_return'].rolling(20).std() * sqrt_252
        hist['rv_60d'] = hist['log_return'].rolling(60).std() * sqrt_252

        # Momentum
        hist['momentum_5d'] = hist['Close'].pct_change(5)
        hist['momentum_20d'] = hist['Close'].pct_change(20)

        # Volume ratio
        hist['volume_ratio_20d'] = hist['Volume'] / hist['Volume'].rolling(20).mean()

        return hist


if __name__ == '__main__':  # pragma: no cover
    print("Price Feed — Live Test")
    print("=" * 70)

    feed = PriceFeed("LOW")

    # Current price
    current = feed.get_current_price()
    print(f"\n{current['ticker']} Current Price: ${current['price']:.2f}")
    print(f"  Change: ${current['change']:+.2f} ({current['change_pct']:+.2%})")
    print(f"  Volume: {current['volume']:,}")

    # Historical returns
    returns = feed.get_returns(period="6mo")
    print(f"\n6-Month History: {len(returns)} trading days")
    print(f"  Latest RV(20d): {returns['rv_20d'].iloc[-1]:.2%}")
    print(f"  Latest RV(60d): {returns['rv_60d'].iloc[-1]:.2%}")
    print(f"  20d Momentum: {returns['momentum_20d'].iloc[-1]:+.2%}")
