"""
Data Ingestion Layer

Real data feeds for the distribution engine:
- price_feed: Historical and current price data (yfinance)
- macro_feed: Macroeconomic data from FRED API
- options_chain: Options chain data with Greeks (yfinance/Tradier)
- cache: Local SQLite cache with TTL (real data, stored locally)
- validator: Data quality and freshness validation
"""
