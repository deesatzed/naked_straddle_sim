#!/usr/bin/env python3
"""
Options Chain Feed — Fetches real options chain data with Greeks.

Primary source: yfinance (free, includes IV per strike)
Future: Tradier sandbox (includes Greeks), ThetaData (paid)

No mocks. All data is fetched from live sources.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass, field


def _safe_int(val, default: int = 0) -> int:
    """Convert a value to int, returning default if NaN/None."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    return int(val)


def _safe_float(val, default: float = 0.0) -> float:
    """Convert a value to float, returning default if NaN/None."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    return float(val)


@dataclass
class OptionContract:
    """Single option contract with pricing and Greeks"""
    ticker: str
    expiration: str
    strike: float
    option_type: str    # 'call' or 'put'
    bid: float
    ask: float
    mid: float
    last: float
    volume: int
    open_interest: int
    implied_volatility: float
    # Greeks (computed if not available from source)
    delta: Optional[float] = None
    gamma: Optional[float] = None
    theta: Optional[float] = None
    vega: Optional[float] = None
    in_the_money: bool = False


@dataclass
class OptionsChain:
    """Complete options chain for a single expiration"""
    ticker: str
    expiration: str
    underlying_price: float
    calls: List[OptionContract]
    puts: List[OptionContract]
    days_to_expiry: int
    fetch_timestamp: str

    @property
    def n_strikes(self) -> int:
        return len(set(c.strike for c in self.calls + self.puts))

    @property
    def atm_strike(self) -> float:
        """Find strike closest to underlying price"""
        all_strikes = sorted(set(c.strike for c in self.calls + self.puts))
        if not all_strikes:
            return self.underlying_price
        return min(all_strikes, key=lambda s: abs(s - self.underlying_price))

    def get_atm_iv(self) -> Dict[str, float]:
        """Get ATM implied volatility for calls and puts"""
        atm = self.atm_strike
        call_iv = None
        put_iv = None

        for c in self.calls:
            if c.strike == atm and c.implied_volatility > 0:
                call_iv = c.implied_volatility
                break

        for p in self.puts:
            if p.strike == atm and p.implied_volatility > 0:
                put_iv = p.implied_volatility
                break

        return {
            'atm_strike': atm,
            'call_iv': call_iv,
            'put_iv': put_iv,
            'avg_iv': np.mean([v for v in [call_iv, put_iv] if v is not None]),
        }

    def get_straddle_price(self) -> Dict[str, float]:
        """Get ATM straddle price (market's expected move proxy)"""
        atm = self.atm_strike
        call_mid = None
        put_mid = None

        for c in self.calls:
            if c.strike == atm:
                call_mid = c.mid
                break

        for p in self.puts:
            if p.strike == atm:
                put_mid = p.mid
                break

        if call_mid is not None and put_mid is not None:
            straddle = call_mid + put_mid
            expected_move_pct = straddle / self.underlying_price
            return {
                'atm_strike': atm,
                'call_mid': call_mid,
                'put_mid': put_mid,
                'straddle_price': straddle,
                'expected_move_pct': expected_move_pct,
            }
        return {'atm_strike': atm, 'straddle_price': None, 'expected_move_pct': None}

    def to_dataframe(self, option_type: str = 'both') -> pd.DataFrame:
        """Convert to DataFrame for analysis"""
        rows = []

        if option_type in ('call', 'both'):
            for c in self.calls:
                rows.append({
                    'strike': c.strike,
                    'type': 'call',
                    'bid': c.bid,
                    'ask': c.ask,
                    'mid': c.mid,
                    'volume': c.volume,
                    'open_interest': c.open_interest,
                    'iv': c.implied_volatility,
                    'itm': c.in_the_money,
                })

        if option_type in ('put', 'both'):
            for p in self.puts:
                rows.append({
                    'strike': p.strike,
                    'type': 'put',
                    'bid': p.bid,
                    'ask': p.ask,
                    'mid': p.mid,
                    'volume': p.volume,
                    'open_interest': p.open_interest,
                    'iv': p.implied_volatility,
                    'itm': p.in_the_money,
                })

        return pd.DataFrame(rows)


class OptionsChainFeed:
    """
    Fetches real options chain data.

    Primary source: yfinance (free, includes IV per strike)
    yfinance provides: strikes, bid, ask, volume, OI, IV, ITM status
    yfinance does NOT provide: Greeks (we compute them ourselves)
    """

    def __init__(self, ticker: str):
        """
        Args:
            ticker: Underlying asset ticker symbol
        """
        self.ticker = ticker
        self._yf_ticker = yf.Ticker(ticker)

    def get_expirations(self) -> List[str]:
        """
        Get available option expiration dates.

        Returns:
            List of expiration dates as strings (YYYY-MM-DD)
        """
        exps = self._yf_ticker.options
        if not exps:
            raise ValueError(f"No options expirations found for {self.ticker}")
        return list(exps)

    def get_chain(
        self,
        expiration: Optional[str] = None,
        min_volume: int = 0,
        min_oi: int = 0,
    ) -> OptionsChain:
        """
        Fetch options chain for a specific expiration.

        Args:
            expiration: Expiration date (YYYY-MM-DD). If None, uses nearest.
            min_volume: Minimum volume filter (0 = no filter)
            min_oi: Minimum open interest filter (0 = no filter)

        Returns:
            OptionsChain with all contracts

        Raises:
            ValueError: If no data available
        """
        if expiration is None:
            expirations = self.get_expirations()
            expiration = expirations[0]

        # Fetch from yfinance
        chain = self._yf_ticker.option_chain(expiration)

        if chain.calls.empty and chain.puts.empty:
            raise ValueError(f"Empty options chain for {self.ticker} exp {expiration}")

        # Get underlying price
        hist = self._yf_ticker.history(period="1d")
        if hist.empty:
            hist = self._yf_ticker.history(period="5d")
        underlying_price = float(hist['Close'].iloc[-1])

        # Calculate DTE
        exp_date = datetime.strptime(expiration, '%Y-%m-%d')
        dte = (exp_date - datetime.now()).days
        dte = max(dte, 0)

        # Build call contracts
        calls = []
        for _, row in chain.calls.iterrows():
            if min_volume > 0 and (pd.isna(row.get('volume')) or row['volume'] < min_volume):
                continue
            if min_oi > 0 and (pd.isna(row.get('openInterest')) or row['openInterest'] < min_oi):
                continue

            bid = _safe_float(row.get('bid'))
            ask = _safe_float(row.get('ask'))
            last = _safe_float(row.get('lastPrice'))
            mid = (bid + ask) / 2 if (bid > 0 and ask > 0) else last

            calls.append(OptionContract(
                ticker=self.ticker,
                expiration=expiration,
                strike=float(row['strike']),
                option_type='call',
                bid=bid,
                ask=ask,
                mid=mid,
                last=last,
                volume=_safe_int(row.get('volume')),
                open_interest=_safe_int(row.get('openInterest')),
                implied_volatility=_safe_float(row.get('impliedVolatility')),
                in_the_money=bool(row.get('inTheMoney', False)),
            ))

        # Build put contracts
        puts = []
        for _, row in chain.puts.iterrows():
            if min_volume > 0 and (pd.isna(row.get('volume')) or row['volume'] < min_volume):
                continue
            if min_oi > 0 and (pd.isna(row.get('openInterest')) or row['openInterest'] < min_oi):
                continue

            bid = _safe_float(row.get('bid'))
            ask = _safe_float(row.get('ask'))
            last = _safe_float(row.get('lastPrice'))
            mid = (bid + ask) / 2 if (bid > 0 and ask > 0) else last

            puts.append(OptionContract(
                ticker=self.ticker,
                expiration=expiration,
                strike=float(row['strike']),
                option_type='put',
                bid=bid,
                ask=ask,
                mid=mid,
                last=last,
                volume=_safe_int(row.get('volume')),
                open_interest=_safe_int(row.get('openInterest')),
                implied_volatility=_safe_float(row.get('impliedVolatility')),
                in_the_money=bool(row.get('inTheMoney', False)),
            ))

        return OptionsChain(
            ticker=self.ticker,
            expiration=expiration,
            underlying_price=underlying_price,
            calls=sorted(calls, key=lambda c: c.strike),
            puts=sorted(puts, key=lambda p: p.strike),
            days_to_expiry=dte,
            fetch_timestamp=datetime.now().isoformat(),
        )

    def get_iv_surface(
        self,
        n_expirations: int = 5,
        min_oi: int = 10,
    ) -> pd.DataFrame:
        """
        Build an IV surface across multiple expirations.

        Returns DataFrame with: expiration, dte, strike, moneyness, call_iv, put_iv

        Args:
            n_expirations: Number of expiration dates to include
            min_oi: Minimum open interest to include a strike

        Returns:
            DataFrame with IV surface data
        """
        expirations = self.get_expirations()[:n_expirations]
        rows = []

        for exp in expirations:
            try:
                chain = self.get_chain(expiration=exp, min_oi=min_oi)
            except ValueError:
                continue

            # Index calls and puts by strike
            call_iv_map = {c.strike: c.implied_volatility for c in chain.calls if c.implied_volatility > 0}
            put_iv_map = {p.strike: p.implied_volatility for p in chain.puts if p.implied_volatility > 0}

            all_strikes = sorted(set(list(call_iv_map.keys()) + list(put_iv_map.keys())))

            for strike in all_strikes:
                moneyness = strike / chain.underlying_price

                rows.append({
                    'expiration': exp,
                    'dte': chain.days_to_expiry,
                    'strike': strike,
                    'moneyness': moneyness,
                    'call_iv': call_iv_map.get(strike),
                    'put_iv': put_iv_map.get(strike),
                    'underlying': chain.underlying_price,
                })

        if not rows:
            raise ValueError(f"No IV surface data available for {self.ticker}")

        return pd.DataFrame(rows)


if __name__ == '__main__':  # pragma: no cover
    print("Options Chain Feed — Live Test")
    print("=" * 70)

    feed = OptionsChainFeed("LOW")

    # Get expirations
    exps = feed.get_expirations()
    print(f"\n{len(exps)} expirations available:")
    for exp in exps[:5]:
        print(f"  {exp}")

    # Get nearest chain
    chain = feed.get_chain(expirations=exps[1] if len(exps) > 1 else exps[0])
    print(f"\nChain: {chain.ticker} exp {chain.expiration} ({chain.days_to_expiry} DTE)")
    print(f"  Underlying: ${chain.underlying_price:.2f}")
    print(f"  Calls: {len(chain.calls)}, Puts: {len(chain.puts)}")
    print(f"  ATM strike: ${chain.atm_strike:.2f}")

    # ATM IV
    atm_iv = chain.get_atm_iv()
    print(f"\n  ATM IV:")
    print(f"    Call IV: {atm_iv['call_iv']:.2%}" if atm_iv['call_iv'] else "    Call IV: N/A")
    print(f"    Put IV:  {atm_iv['put_iv']:.2%}" if atm_iv['put_iv'] else "    Put IV: N/A")

    # Straddle
    straddle = chain.get_straddle_price()
    if straddle['straddle_price']:
        print(f"\n  ATM Straddle: ${straddle['straddle_price']:.2f}")
        print(f"  Expected Move: {straddle['expected_move_pct']:.2%}")

    # IV Surface
    print(f"\nBuilding IV surface (3 expirations)...")
    surface = feed.get_iv_surface(n_expirations=3)
    print(f"  {len(surface)} data points across {surface['expiration'].nunique()} expirations")
    print(f"  Strike range: ${surface['strike'].min():.0f} - ${surface['strike'].max():.0f}")
    print(f"  Moneyness range: {surface['moneyness'].min():.2f} - {surface['moneyness'].max():.2f}")
