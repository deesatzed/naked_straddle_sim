#!/usr/bin/env python3
"""
Retail Sales Adapter - Retail Forecasting

Domain adapter for retail sales forecasting using the universal ACE core.

This adapter configures the universal forecasting system for retail-specific patterns:
- Weekly seasonality (weekend vs weekday shopping patterns)
- Promotional effects (sales events, discounts, holidays)
- Seasonal trends (back-to-school, holiday shopping, summer lulls)
- Inventory and pricing impacts

VALIDATED: First non-healthcare domain to prove universal core flexibility
"""

from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np

from ace_core.adapters.base import DomainAdapter, FeatureEngineeringConfig


class RetailAdapter(DomainAdapter):
    """
    Domain adapter for retail sales forecasting.

    Configures universal ACE core for retail-specific patterns and features.

    Usage:
        adapter = RetailAdapter()
        ensemble = adapter.create_ensemble(ar1_window=30)
        ensemble.initialize_models(train_data, train_df, start_date)
        results = ensemble.forecast_test_set(train_data, test_data, train_df, test_df, start_date)
    """

    @property
    def name(self) -> str:
        return "Retail Sales Forecasting"

    def get_target_column(self) -> str:
        """
        Retail forecasting targets daily sales volume or revenue.

        Returns:
            'sales' - Daily sales (units or revenue)
        """
        return 'sales'

    def get_strategy_config(self) -> Dict[str, List[str]]:
        """
        Retail-specific strategy recommendations based on sales patterns.

        Stable regimes (high AR1 ρ):
        - Predictable patterns, use simple models
        - Seasonal averages capture day-of-week shopping patterns
        - Trend models capture gradual sales growth

        Volatile regimes (low AR1 ρ):
        - Unpredictable patterns from promotions, events, external shocks
        - Promotion-aware models handle discount impacts
        - ML models (XGBoost) capture complex feature interactions
        - Robust estimators handle outliers from flash sales

        Transitioning regimes:
        - Seasonal shifts (e.g., holiday season starting)
        - Combine adaptive and seasonal models

        Returns:
            Dict mapping regime types to retail-specific strategies
        """
        return {
            'stable': [
                'naive_persistence',    # Tomorrow ≈ today (stable baseline periods)
                'seasonal_avg',         # Day-of-week averaging (weekly shopping patterns)
                'arima_auto',          # ARIMA with weekly seasonality
                'linear_trend'         # Long-term sales growth trends
            ],
            'volatile': [
                'xgboost_full',        # ML with promotion, price, inventory features
                'arima_auto',          # ARIMA can adapt to some volatility
                'promotion_aware',     # Promotion impact modeling
                'robust_seasonal',     # Seasonal model robust to outliers
                'event_adjusted'       # Special event (sale, holiday) adjustments
            ],
            'transitioning': [
                'arima_auto',          # Adaptive to changing patterns
                'seasonal_avg',        # Baseline weekly pattern
                'xgboost_full',        # Complex feature interactions
                'trend_seasonal'       # Combined trend + seasonal
            ]
        }

    def get_seasonal_period(self) -> int:
        """
        Retail sales exhibit strong weekly seasonality.

        Day-of-week patterns driven by:
        - Weekend shopping behavior (Sat/Sun peak)
        - Weekday work schedule effects
        - Paycheck cycles (biweekly patterns overlay)
        - Store hours and staffing

        Returns:
            7 (weekly seasonality)
        """
        return 7

    def get_value_units(self) -> str:
        """
        Sales measured in units or currency.

        Returns:
            "sales units" (could be $ revenue or item count depending on data)
        """
        return "sales units"

    def get_feature_config(self) -> Optional[FeatureEngineeringConfig]:
        """
        Retail-specific feature engineering for ML models.

        Include Features:
        - promo_* : Promotion types (discount, BOGO, clearance, etc.)
        - price_* : Price-related features (base price, discount %, etc.)
        - inventory_* : Stock levels and availability
        - category_* : Product category performance
        - day_of_week : Shopping pattern by day
        - is_weekend : Weekend vs weekday indicator

        Exclude:
        - Internal operational columns
        - Debug/test columns

        Holiday Effects:
        - Major holidays drive significant sales spikes
        - Pre-holiday shopping surges
        - Post-holiday returns/lulls

        Weather: NOT enabled by default (retail less weather-sensitive than outdoor industries)

        Returns:
            FeatureEngineeringConfig for retail domain
        """
        return FeatureEngineeringConfig(
            include_prefixes=[
                'promo_',       # Promotion indicators (promo_type, promo_discount, etc.)
                'price_',       # Price features (price_base, price_sale, price_discount_pct)
                'inventory_',   # Stock features (inventory_level, inventory_days, etc.)
                'category_'     # Category performance (category_electronics, category_apparel)
            ],
            include_keywords=[
                'sales',        # Historical sales (for lag features)
                'revenue',      # Revenue metrics
                'units_sold',   # Unit sales
                'discount',     # Discount amounts
                'price',        # Price points
                'stock'         # Stock availability
            ],
            exclude_patterns=[
                'internal_',    # Internal operational data
                'debug_',       # Debug columns
                'test_',        # Test columns
                'employee_'     # Employee-related data (not for forecasting)
            ],
            use_holiday_features=True,   # Holidays significantly impact retail
            use_weather_features=False,  # Not enabled by default
            latitude=None,
            longitude=None,
            weather_cache_dir='data/weather'
        )

    def get_performance_threshold(self) -> float:
        """
        Retail forecasting quality threshold.

        Based on retail industry benchmarks:
        - 5-10% MAPE is typical for daily retail forecasting
        - 5% MAPE is "excellent" performance
        - 10% MAPE is "acceptable" for volatile categories
        - 15% MAPE is "needs improvement"

        Returns:
            5.0% MAPE threshold for strategy learning
        """
        return 5.0

    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Retail-specific data preprocessing.

        Preprocessing steps:
        1. Ensure date column is datetime
        2. Sort by date (chronological)
        3. Handle negative sales (returns) - keep as-is or smooth
        4. Validate sales are reasonable
        5. Detect and flag outliers (flash sales, data errors)

        Args:
            df: Raw retail sales data

        Returns:
            pd.DataFrame: Preprocessed data
        """
        df = df.copy()

        # Ensure date column is datetime
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            # Sort chronologically
            df = df.sort_values('date').reset_index(drop=True)
        elif 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.sort_values('Date').reset_index(drop=True)

        # Validate sales column
        target_col = self.get_target_column()
        if target_col in df.columns:
            # Flag negative sales (returns) but keep them
            # In retail, returns are part of the pattern
            negative_count = (df[target_col] < 0).sum()
            if negative_count > 0:
                print(f"Info: {negative_count} days with negative sales (returns) detected - keeping as-is")

            # Check for unrealistic values (potential data errors)
            q99 = df[target_col].quantile(0.99)
            q01 = df[target_col].quantile(0.01)

            # Extreme outliers (>10x 99th percentile)
            extreme_high = df[target_col] > (q99 * 10)
            if extreme_high.any():
                print(f"Warning: {extreme_high.sum()} days with extremely high sales (>10x p99) - potential data errors")

            # Extreme outliers (<10x 1st percentile, negative)
            if q01 < 0:
                extreme_low = df[target_col] < (q01 * 10)
                if extreme_low.any():
                    print(f"Warning: {extreme_low.sum()} days with extremely negative sales (>10x p01) - potential data errors")

        return df

    def validate_data(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate retail sales data quality.

        Retail-specific validations:
        - Sales column present
        - Sufficient history (≥60 days for weekly + trend patterns)
        - Date column present and valid
        - Sales values reasonable (check for data quality)
        - No excessive missing data

        Args:
            df: Retail dataframe to validate

        Returns:
            Tuple of (is_valid, error_messages)
        """
        # Run base validations first
        is_valid, errors = super().validate_data(df)

        target_col = self.get_target_column()

        # Check for date column
        if 'date' not in df.columns and 'Date' not in df.columns:
            errors.append("No date column found (expected 'date' or 'Date')")

        # Check for sufficient history (60 days minimum for weekly patterns + trend)
        if len(df) < 60:
            errors.append(f"Insufficient history for robust forecasting: {len(df)} days (recommended ≥60 days)")

        # Validate sales range
        if target_col in df.columns:
            sales_values = df[target_col].dropna()
            if len(sales_values) > 0:
                mean_sales = sales_values.mean()
                max_sales = sales_values.max()
                min_sales = sales_values.min()
                std_sales = sales_values.std()

                # Check for suspiciously constant values (data feed error)
                if std_sales < 0.01 * abs(mean_sales):
                    errors.append(f"Sales suspiciously constant (std={std_sales:.2f}, mean={mean_sales:.2f})")

                # Check for all zeros (store closed, data error)
                if (sales_values == 0).all():
                    errors.append("All sales values are zero - possible data error or store closure")

                # Check for missing data gaps
                missing_pct = df[target_col].isnull().mean() * 100
                if missing_pct > 20:
                    errors.append(f"Excessive missing data: {missing_pct:.1f}% (maximum 20% allowed)")

        return (len(errors) == 0, errors)

    def get_recommended_models(self) -> List[str]:
        """
        Recommended baseline models for retail forecasting.

        Based on retail industry best practices:
        - seasonal_avg: Captures day-of-week shopping patterns (8-12% MAPE typical)
        - naive_persistence: Good for stable periods (baseline)
        - arima_auto: Industry standard for retail (6-10% MAPE typical)

        Returns:
            List of recommended model names
        """
        return [
            'seasonal_avg',       # Captures weekly shopping patterns
            'naive_persistence',  # Simple baseline for stable periods
            'arima_auto'          # Industry-standard time series model
        ]


if __name__ == '__main__':  # pragma: no cover
    """Demonstration of Retail Adapter"""

    print("Retail Sales Adapter - Configuration Demo")
    print("="*70)
    print()

    # Create adapter
    adapter = RetailAdapter()

    print(f"Domain: {adapter.name}")
    print(f"Target Column: {adapter.get_target_column()}")
    print(f"Seasonal Period: {adapter.get_seasonal_period()} days (weekly)")
    print(f"Value Units: {adapter.get_value_units()}")
    print(f"Performance Threshold: {adapter.get_performance_threshold()}% MAPE")
    print()

    print("Strategy Configuration:")
    print("-" * 70)
    for regime, strategies in adapter.get_strategy_config().items():
        print(f"\n{regime.upper()} Regime:")
        for strategy in strategies:
            print(f"  • {strategy}")
    print()

    print("Feature Engineering Configuration:")
    print("-" * 70)
    config = adapter.get_feature_config()
    if config:
        print(f"Include Prefixes: {config.include_prefixes}")
        print(f"Include Keywords: {config.include_keywords}")
        print(f"Exclude Patterns: {config.exclude_patterns}")
        print(f"Holiday Features: {config.use_holiday_features}")
        print(f"Weather Features: {config.use_weather_features}")
    print()

    print("Recommended Models:")
    print("-" * 70)
    for model in adapter.get_recommended_models():
        print(f"  • {model}")
    print()

    # Create pre-configured ensemble
    print("="*70)
    print("CREATING PRE-CONFIGURED ENSEMBLE")
    print("="*70)

    ensemble = adapter.create_ensemble(
        ar1_window=30,
        ar1_historical_window=90
    )

    print(f"✓ Retail ensemble created")
    print(f"  Target column: {ensemble.target_col}")
    print(f"  AR(1) window: 30 days")
    print(f"  Historical window: 90 days")
    print()

    # Create pre-configured regime detector
    detector = adapter.create_regime_detector(window_size=30)
    print(f"✓ Retail regime detector created")
    print(f"  Window size: 30 days")
    print()

    print("="*70)
    print("VALIDATION EXAMPLE")
    print("="*70)

    # Create sample retail dataframe
    sample_df = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=100, freq='D'),
        'sales': np.random.randint(800, 1200, 100)
    })

    # Validate
    is_valid, errors = adapter.validate_data(sample_df)

    if is_valid:
        print("✓ Sample data validation passed")
    else:
        print("✗ Validation errors:")
        for error in errors:
            print(f"  - {error}")

    # Preprocess
    processed_df = adapter.preprocess_data(sample_df)
    print(f"✓ Data preprocessed: {len(processed_df)} rows")
    print()

    print("="*70)
    print("USAGE SUMMARY")
    print("="*70)
    print("""
The Retail Adapter configures the universal ACE core for retail sales forecasting:

1. Strategy Recommendations:
   - Stable regimes: Simple models (naive, seasonal averages)
   - Volatile regimes: Complex models (XGBoost, promotion-aware, event-adjusted)
   - Captures weekly shopping patterns and promotional impacts

2. Feature Engineering:
   - Promotion types and discount percentages
   - Price features (base, sale, discount)
   - Inventory levels and stock availability
   - Product category performance
   - Holiday effects

3. Validation:
   - Ensures sufficient history (≥60 days recommended)
   - Validates sales ranges and detects data quality issues
   - Flags outliers and potential data errors

RETAIL BENCHMARK: Typical retail daily forecasting achieves 8-12% MAPE
    """)
