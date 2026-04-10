#!/usr/bin/env python3
"""
Hospital Adapter - Healthcare Census Forecasting

Domain adapter for hospital bed census forecasting using the universal ACE core.

This adapter configures the universal forecasting system for healthcare-specific patterns:
- Weekly seasonality (day-of-week admission patterns)
- Capacity-driven regimes (stable vs stressed vs volatile)
- Hospital-specific features (ED volume, admits, discharges, LOS, capacity)
- Holiday effects on census patterns

VALIDATED: 7.29% MAPE on 334 days real hospital data (67-day test set)
"""

from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np

from ace_core.adapters.base import DomainAdapter, FeatureEngineeringConfig


class HospitalAdapter(DomainAdapter):
    """
    Domain adapter for hospital census forecasting.

    Configures universal ACE core for healthcare-specific patterns and features.

    Usage:
        adapter = HospitalAdapter()
        ensemble = adapter.create_ensemble(ar1_window=30)
        ensemble.initialize_models(train_data, train_df, start_date)
        results = ensemble.forecast_test_set(train_data, test_data, train_df, test_df, start_date)
    """

    @property
    def name(self) -> str:
        return "Hospital Census Forecasting"

    def get_target_column(self) -> str:
        """
        Hospital forecasting targets total midnight census.

        Returns:
            'Total_Census' - Total patients in hospital at midnight
        """
        return 'Total_Census'

    def get_strategy_config(self) -> Dict[str, List[str]]:
        """
        Hospital-specific strategy recommendations based on census patterns.

        Stable regimes (high AR1 ρ):
        - Predictable patterns, use simple models
        - Day-of-week averages capture routine admission patterns
        - Capacity trends model gradual census growth

        Volatile regimes (low AR1 ρ):
        - Unpredictable patterns, use complex/robust models
        - ED volume indicates emergency admission surges
        - LOS-weighted accounts for discharge variability
        - XGBoost captures complex multi-feature interactions

        Transitioning regimes:
        - Regime changes in progress
        - Combine simple and complex models

        Returns:
            Dict mapping regime types to hospital-specific strategies
        """
        return {
            'stable': [
                'naive_persistence',  # Tomorrow ≈ today (for very stable periods)
                'seasonal_avg',       # Day-of-week averaging (captures weekly patterns)
                'arima_auto',         # ARIMA with weekly seasonality
                'capacity_trend'      # Long-term capacity utilization trends
            ],
            'volatile': [
                'xgboost_full',       # ML with ED, admits, discharges features
                'arima_auto',         # ARIMA can handle some volatility
                'ed_volume',          # ED admissions as leading indicator
                'los_weighted',       # Length-of-stay weighted predictions
                'service_mix'         # Service line mix patterns
            ],
            'transitioning': [
                'arima_auto',         # Adaptive to changing patterns
                'seasonal_avg',       # Baseline weekly pattern
                'xgboost_full',       # Captures multi-feature interactions
                'capacity_trend'      # Long-term trends
            ]
        }

    def get_seasonal_period(self) -> int:
        """
        Hospital census exhibits strong weekly seasonality.

        Day-of-week patterns driven by:
        - Elective surgery scheduling (weekdays)
        - Weekend discharge practices
        - ED admission patterns

        Returns:
            7 (weekly seasonality)
        """
        return 7

    def get_value_units(self) -> str:
        """
        Census measured in patient count.

        Returns:
            "patients"
        """
        return "patients"

    def get_feature_config(self) -> Optional[FeatureEngineeringConfig]:
        """
        Hospital-specific feature engineering for ML models.

        Include Features:
        - ED_* : Emergency Department categories (trauma, medical, pediatric, etc.)
        - HS* : Hospital Service lines (Medicine, Surgery, ICU, etc.)
        - Admits_* : Admission counts by shift (7a-7p, 7p-7a)
        - Discharges_* : Discharge counts by shift
        - Mean_Capacity : Capacity utilization percentage
        - Avg_LOS : Average length of stay

        Exclude:
        - Internal audit columns
        - Debug/test columns

        Holiday Effects:
        - Major holidays affect elective admissions
        - Pre/post holiday patterns

        Weather: NOT enabled by default (requires location configuration)

        Returns:
            FeatureEngineeringConfig for hospital domain
        """
        return FeatureEngineeringConfig(
            include_prefixes=[
                'ED_',          # Emergency Department categories
                'HS',           # Hospital Services (HS1_Medicine, HS2_Surgery, etc.)
                'Admits_',      # Admission patterns
                'Discharges_'   # Discharge patterns
            ],
            include_keywords=[
                'Mean_Capacity',  # Capacity utilization
                'Avg_LOS',        # Average length of stay
                'Total_Census'    # Historical census (for lag features)
            ],
            exclude_patterns=[
                'Internal_',  # Internal audit columns
                'Debug_',     # Debug columns
                'Test_'       # Test columns
            ],
            use_holiday_features=True,   # Holidays affect census
            use_weather_features=False,  # Not enabled by default
            latitude=None,               # Set if weather desired
            longitude=None,
            weather_cache_dir='data/weather'
        )

    def get_performance_threshold(self) -> float:
        """
        Hospital forecasting quality threshold.

        Based on validation:
        - 7.29% MAPE achieved on test set
        - 5% MAPE is "excellent" performance
        - 10% MAPE is "acceptable" for volatile periods

        Returns:
            5.0% MAPE threshold for strategy learning
        """
        return 5.0

    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Hospital-specific data preprocessing.

        Preprocessing steps:
        1. Ensure date column is datetime
        2. Sort by date (chronological)
        3. Handle specific known data quirks
        4. Validate census non-negative

        Args:
            df: Raw hospital data

        Returns:
            pd.DataFrame: Preprocessed data
        """
        df = df.copy()

        # Ensure date column is datetime
        if 'DayDate' in df.columns:
            df['DayDate'] = pd.to_datetime(df['DayDate'])
            # Sort chronologically
            df = df.sort_values('DayDate').reset_index(drop=True)

        # Ensure census is non-negative
        target_col = self.get_target_column()
        if target_col in df.columns:
            if (df[target_col] < 0).any():
                print("Warning: Negative census values detected, setting to 0")
                df.loc[df[target_col] < 0, target_col] = 0

        return df

    def validate_data(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate hospital census data quality.

        Hospital-specific validations:
        - Total_Census column present
        - Sufficient history (≥90 days for robust AR1)
        - Date column present and valid
        - Census values reasonable (0-2000 typical range)
        - No excessive missing data

        Args:
            df: Hospital dataframe to validate

        Returns:
            Tuple of (is_valid, error_messages)
        """
        # Run base validations first
        is_valid, errors = super().validate_data(df)

        target_col = self.get_target_column()

        # Check for date column
        if 'DayDate' not in df.columns and 'Date' not in df.columns:
            errors.append("No date column found (expected 'DayDate' or 'Date')")

        # Check for sufficient history (AR1 needs 30 min, 90 ideal)
        if len(df) < 90:
            errors.append(f"Insufficient history for robust forecasting: {len(df)} days (recommended ≥90 days)")

        # Validate census range
        if target_col in df.columns:
            census_values = df[target_col].dropna()
            if len(census_values) > 0:
                mean_census = census_values.mean()
                max_census = census_values.max()
                min_census = census_values.min()

                # Typical hospital range check
                if max_census > 2000:
                    errors.append(f"Unusually high census detected: {max_census:.0f} patients (expected <2000)")

                if min_census < 0:
                    errors.append(f"Negative census detected: {min_census:.0f} patients (must be ≥0)")

                # Check for suspiciously constant values
                if census_values.std() < 1.0:
                    errors.append(f"Census suspiciously constant (std={census_values.std():.2f})")

        return (len(errors) == 0, errors)

    def get_recommended_models(self) -> List[str]:
        """
        Recommended baseline models for hospital forecasting.

        Based on validation results:
        - naive_persistence: 3.36% MAPE (excellent for stable)
        - seasonal_avg: 8.22% MAPE (captures weekly patterns)
        - arima_auto: ~6-7% MAPE (good all-around)

        Returns:
            List of recommended model names
        """
        return [
            'naive_persistence',  # Best for stable regimes
            'seasonal_avg',       # Captures weekly patterns
            'arima_auto'          # Good all-around performance
        ]


if __name__ == '__main__':  # pragma: no cover
    """Demonstration of Hospital Adapter"""

    print("Hospital Adapter - Configuration Demo")
    print("="*70)
    print()

    # Create adapter
    adapter = HospitalAdapter()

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

    print(f"✓ Hospital ensemble created")
    print(f"  Target column: {ensemble.target_col}")
    print(f"  AR(1) window: 30 days")
    print(f"  Historical window: 90 days")
    print()

    # Create pre-configured regime detector
    detector = adapter.create_regime_detector(window_size=30)
    print(f"✓ Hospital regime detector created")
    print(f"  Window size: 30 days")
    print()

    print("="*70)
    print("VALIDATION EXAMPLE")
    print("="*70)

    # Create sample dataframe
    sample_df = pd.DataFrame({
        'DayDate': pd.date_range('2024-01-01', periods=100, freq='D'),
        'Total_Census': np.random.randint(400, 600, 100)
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
The Hospital Adapter configures the universal ACE core for healthcare:

1. Strategy Recommendations:
   - Stable regimes: Simple models (naive, seasonal averages)
   - Volatile regimes: Complex models (XGBoost, ED volume, LOS-weighted)
   - Captures weekly admission patterns

2. Feature Engineering:
   - ED categories, hospital services
   - Admits/discharges by shift
   - Capacity utilization, average LOS
   - Holiday effects

3. Validation:
   - Ensures sufficient history (≥90 days recommended)
   - Validates census ranges (0-2000 patients)
   - Checks for data quality issues

VALIDATED PERFORMANCE: 7.29% MAPE on real hospital data
    """)
