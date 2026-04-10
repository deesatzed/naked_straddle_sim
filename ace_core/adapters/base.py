#!/usr/bin/env python3
"""
Domain Adapter Base Class

Defines the interface for domain-specific configuration of the universal ACE forecasting system.

Domain adapters enable:
- Custom strategy recommendations for each regime type
- Domain-specific feature engineering (for ML models)
- Target column specification
- Seasonal period configuration
- Data preprocessing and validation

Each forecasting domain (retail, finance, energy, healthcare) implements
this interface to customize the universal core for domain-specific patterns.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import pandas as pd
import numpy as np


@dataclass
class FeatureEngineeringConfig:
    """
    Configuration for domain-specific feature engineering.

    Used by ML models (XGBoost, etc.) to know which features to create.
    """
    # Column patterns to include as features
    include_prefixes: List[str]  # e.g., ['ED_', 'Admits_'] for hospital
    include_keywords: List[str]  # e.g., ['Capacity', 'LOS'] for hospital
    exclude_patterns: List[str]  # e.g., ['Internal_', 'Debug_']

    # Additional engineered features
    use_holiday_features: bool = False
    use_weather_features: bool = False

    # Weather configuration (if enabled)
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    weather_cache_dir: str = 'data/weather'

    # Domain-specific transformations
    custom_features: Optional[List[str]] = None  # Custom feature names


class DomainAdapter(ABC):
    """
    Abstract base class for domain-specific adapters.

    Subclass this to create adapters for different forecasting domains:
    - HospitalAdapter: Healthcare census forecasting
    - RetailAdapter: Retail sales forecasting
    - FinanceAdapter: Financial asset forecasting
    - EnergyAdapter: Energy load forecasting
    - etc.

    Each adapter configures the universal ACE core for domain-specific patterns.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Human-readable name for this domain.

        Returns:
            str: Domain name (e.g., "Hospital Census", "Retail Sales")
        """
        pass

    @abstractmethod
    def get_target_column(self) -> str:
        """
        Get the target column name for forecasting.

        Returns:
            str: Column name in dataframe (e.g., 'Total_Census', 'sales', 'price')
        """
        pass

    @abstractmethod
    def get_strategy_config(self) -> Dict[str, List[str]]:
        """
        Get strategy recommendations for each regime type.

        Returns:
            Dict mapping regime types to recommended strategies:
            {
                'stable': ['naive_persistence', 'seasonal_avg', ...],
                'volatile': ['ml_complex', 'robust_estimator', ...],
                'transitioning': ['arima_auto', 'ensemble', ...]
            }
        """
        pass

    @abstractmethod
    def get_seasonal_period(self) -> int:
        """
        Get the primary seasonal period for this domain.

        Returns:
            int: Period length (7=weekly, 30=monthly, 24=daily-hourly, etc.)
        """
        pass

    def get_value_units(self) -> str:
        """
        Get the units for the target variable (for display).

        Returns:
            str: Units (e.g., "patients", "sales units", "MW", "USD")
        """
        return "units"

    def get_feature_config(self) -> Optional[FeatureEngineeringConfig]:
        """
        Get feature engineering configuration (optional).

        Only needed if using ML models like XGBoost that require
        domain-specific feature engineering.

        Returns:
            FeatureEngineeringConfig or None
        """
        return None

    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess data before forecasting (optional).

        Override this to apply domain-specific preprocessing:
        - Handle missing values
        - Remove outliers
        - Create derived columns
        - Filter invalid data

        Args:
            df: Raw dataframe

        Returns:
            pd.DataFrame: Preprocessed dataframe
        """
        return df

    def validate_data(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate that data meets domain requirements (optional).

        Override this to check domain-specific requirements:
        - Required columns present
        - Data quality thresholds met
        - Date ranges appropriate
        - Value ranges valid

        Args:
            df: Dataframe to validate

        Returns:
            Tuple of (is_valid, error_messages)
        """
        errors = []

        # Check target column exists
        target = self.get_target_column()
        if target not in df.columns:
            errors.append(f"Target column '{target}' not found in dataframe")

        # Check for sufficient data
        if len(df) < 30:
            errors.append(f"Insufficient data: {len(df)} rows (minimum 30 required)")

        # Check for missing values in target
        if target in df.columns:
            missing_pct = df[target].isnull().mean() * 100
            if missing_pct > 10:
                errors.append(f"Target column has {missing_pct:.1f}% missing values (maximum 10% allowed)")

        return (len(errors) == 0, errors)

    def create_ensemble(self, **kwargs):
        """
        Create a pre-configured ensemble forecaster for this domain.

        Convenience method that configures UniversalEnsembleForecaster
        with domain-specific settings.

        Args:
            **kwargs: Additional arguments passed to UniversalEnsembleForecaster

        Returns:
            UniversalEnsembleForecaster configured for this domain
        """
        from ace_core.core.universal_ensemble import UniversalEnsembleForecaster

        # Merge domain defaults with user overrides
        config = {
            'target_col': self.get_target_column(),
            'strategy_config': self.get_strategy_config(),
            **kwargs
        }

        return UniversalEnsembleForecaster(**config)

    def create_regime_detector(self, **kwargs):
        """
        Create a pre-configured regime detector for this domain.

        Args:
            **kwargs: Additional arguments passed to UniversalRegimeDetector

        Returns:
            UniversalRegimeDetector configured for this domain
        """
        from ace_core.core.regime_detector import UniversalRegimeDetector

        config = {
            'strategy_config': self.get_strategy_config(),
            **kwargs
        }

        return UniversalRegimeDetector(**config)

    def get_recommended_models(self) -> List[str]:
        """
        Get recommended baseline models for this domain (optional).

        Returns:
            List[str]: Model names (e.g., ['naive_persistence', 'seasonal_avg', 'arima_auto'])
        """
        return ['naive_persistence', 'seasonal_avg', 'arima_auto']

    def get_performance_threshold(self) -> float:
        """
        Get MAPE threshold for "good" predictions (optional).

        Returns:
            float: MAPE percentage (default 5.0%)
        """
        return 5.0


if __name__ == '__main__':  # pragma: no cover
    """Demonstration of how to implement a domain adapter"""

    print("Domain Adapter Interface - Implementation Example")
    print("="*70)
    print()

    # Example: Simple retail adapter
    class ExampleRetailAdapter(DomainAdapter):
        """Example retail sales adapter"""

        @property
        def name(self) -> str:
            return "Retail Sales Forecasting"

        def get_target_column(self) -> str:
            return "daily_sales"

        def get_strategy_config(self) -> Dict[str, List[str]]:
            return {
                'stable': ['naive_persistence', 'seasonal_avg', 'linear_trend'],
                'volatile': ['arima_auto', 'ensemble_weighted'],
                'transitioning': ['arima_auto', 'seasonal_avg']
            }

        def get_seasonal_period(self) -> int:
            return 7  # Weekly retail patterns

        def get_value_units(self) -> str:
            return "sales units"

        def get_feature_config(self) -> Optional[FeatureEngineeringConfig]:
            return FeatureEngineeringConfig(
                include_prefixes=['promo_', 'discount_'],
                include_keywords=['price', 'inventory'],
                exclude_patterns=['internal_'],
                use_holiday_features=True,
                use_weather_features=False
            )

    # Create adapter instance
    adapter = ExampleRetailAdapter()

    print(f"Domain: {adapter.name}")
    print(f"Target Column: {adapter.get_target_column()}")
    print(f"Seasonal Period: {adapter.get_seasonal_period()} days")
    print(f"Value Units: {adapter.get_value_units()}")
    print()

    print("Strategy Configuration:")
    for regime, strategies in adapter.get_strategy_config().items():
        print(f"  {regime}: {strategies}")
    print()

    print("Feature Engineering:")
    config = adapter.get_feature_config()
    if config:
        print(f"  Include prefixes: {config.include_prefixes}")
        print(f"  Include keywords: {config.include_keywords}")
        print(f"  Holidays: {config.use_holiday_features}")
    print()

    print("Creating ensemble forecaster...")
    ensemble = adapter.create_ensemble(ar1_window=30)
    print(f"✓ Ensemble configured for {adapter.name}")
    print(f"  Target column: {ensemble.target_col}")
    print()

    print("="*70)
    print("USAGE PATTERN:")
    print("="*70)
    print("""
1. Implement DomainAdapter for your domain
2. Override required methods (name, target_column, strategy_config, seasonal_period)
3. Optionally override feature_config, preprocess_data, validate_data
4. Use adapter.create_ensemble() to get pre-configured forecaster
5. Train and forecast with your domain data

The universal core adapts automatically to your domain!
    """)
