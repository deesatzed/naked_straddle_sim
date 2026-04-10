#!/usr/bin/env python3
"""
Zero-Config Forecasting Automation

Enables "upload CSV → instant forecast" with intelligent automatic configuration,
confidence-based decision making, and smart defaults.

Key Features:
- Automatic dataset analysis and configuration
- Confidence scoring (high confidence = auto-proceed, low = prompt user)
- Smart model selection based on dataset characteristics
- Actionable error messages with suggestions
- Progress indicators throughout workflow

Usage:
    forecaster = ZeroConfigForecaster()
    result = forecaster.auto_forecast('data.csv')

    if result.success:
        print(f"MAPE: {result.metrics['mape']:.2f}%")
    else:
        print(f"Error: {result.error_message}")
        for suggestion in result.suggestions:
            print(f"  - {suggestion}")
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple
from enum import Enum
from pathlib import Path
import warnings
import os

import pandas as pd
import numpy as np

from ace_core.analysis.dataset_analyzer import DatasetAnalyzer
from ace_core.ai.configuration_agent import ConfigurationAgent
from ace_core.core.universal_ensemble import UniversalEnsembleForecaster


# Feature flag - disable LLM mode in production if not validated
# Set ACE_ENABLE_LLM=true in environment to enable LLM mode
# See LLM_INTEGRATION_MANUAL_VALIDATION.md for validation procedures
ENABLE_LLM_MODE = os.getenv('ACE_ENABLE_LLM', 'false').lower() == 'true'


class ConfidenceLevel(Enum):
    """Confidence level for auto-configuration"""
    HIGH = "high"          # >80% confidence - auto-proceed
    MEDIUM = "medium"      # 60-80% confidence - proceed with warnings
    LOW = "low"            # <60% confidence - require user review


@dataclass
class AutoConfigResult:
    """Result of automatic forecasting workflow"""
    success: bool
    confidence_level: ConfidenceLevel

    # Data analysis
    dataset_rows: int = 0
    dataset_columns: int = 0
    target_column: Optional[str] = None
    date_column: Optional[str] = None

    # Configuration
    configuration: Optional[Dict[str, Any]] = None

    # Forecast results (if successful)
    predictions: Optional[List[Dict[str, Any]]] = None
    metrics: Optional[Dict[str, float]] = None

    # Error handling
    error_message: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)

    # Metadata
    analysis_confidence: float = 0.0
    config_confidence: float = 0.0
    overall_confidence: float = 0.0
    auto_proceeded: bool = False
    execution_time_seconds: float = 0.0


class ZeroConfigForecaster:
    """
    Zero-configuration forecasting automation.

    Automatically analyzes datasets, generates optimal configurations,
    and executes forecasts with minimal user input.
    """

    def __init__(
        self,
        auto_proceed_threshold: float = 0.8,
        use_llm: bool = False,
        api_provider: str = "openai",
        model: Optional[str] = None,
        enable_progress: bool = True
    ):
        """
        Initialize zero-config forecaster.

        Args:
            auto_proceed_threshold: Confidence threshold for auto-proceed (0-1)
            use_llm: Use LLM for configuration recommendations (requires ACE_ENABLE_LLM=true)
            api_provider: LLM provider ("openai" or "anthropic")
            model: LLM model name (optional)
            enable_progress: Show progress indicators
        """
        self.auto_proceed_threshold = auto_proceed_threshold
        self.api_provider = api_provider
        self.model = model
        self.enable_progress = enable_progress

        # Feature flag enforcement - disable LLM if not explicitly enabled
        if use_llm and not ENABLE_LLM_MODE:
            warnings.warn(
                "LLM mode is disabled via ACE_ENABLE_LLM environment variable. "
                "Falling back to heuristic mode. See LLM_INTEGRATION_MANUAL_VALIDATION.md "
                "for validation steps before enabling LLM mode in production.",
                UserWarning,
                stacklevel=2
            )
            use_llm = False

        self.use_llm = use_llm

        # Initialize components
        self.analyzer = DatasetAnalyzer()

        # Initialize configuration agent (will use heuristic if no API key)
        api_key = None
        if use_llm:
            if api_provider == 'openai':
                api_key = os.getenv('OPENAI_API_KEY')
            elif api_provider == 'anthropic':
                api_key = os.getenv('ANTHROPIC_API_KEY')

        self.config_agent = ConfigurationAgent(
            api_key=api_key,
            api_provider=api_provider,
            model=model or self._default_model(),
            enable_fallback=True
        )

    def _default_model(self) -> str:
        """Get default model for API provider"""
        if self.api_provider == 'openai':
            return 'gpt-4'
        else:
            return 'claude-3-5-sonnet-latest'

    def auto_forecast(
        self,
        dataset_path: str,
        horizon: Optional[int] = None,
        require_confirmation: bool = False
    ) -> AutoConfigResult:
        """
        Automatically analyze, configure, and forecast dataset.

        Args:
            dataset_path: Path to CSV, Excel, or Parquet file
            horizon: Forecast horizon (days), None = auto-select
            require_confirmation: Force user confirmation even if high confidence

        Returns:
            AutoConfigResult with forecast results or error details
        """
        import time
        start_time = time.time()

        result = AutoConfigResult(success=False, confidence_level=ConfidenceLevel.LOW)

        try:
            # Step 1: Load dataset
            if self.enable_progress:
                print("📊 Loading dataset...")

            df, load_error = self._load_dataset(dataset_path)
            if load_error:
                result.error_message = load_error
                result.suggestions = self._get_load_suggestions(dataset_path)
                return result

            result.dataset_rows = len(df)
            result.dataset_columns = len(df.columns)

            if self.enable_progress:
                print(f"   ✓ Loaded {result.dataset_rows:,} rows, {result.dataset_columns} columns")

            # Step 2: Analyze dataset
            if self.enable_progress:
                print("🔍 Analyzing dataset characteristics...")

            analysis, analysis_error = self._analyze_dataset(df)
            if analysis_error:
                result.error_message = analysis_error
                result.suggestions = self._get_analysis_suggestions(df)
                return result

            result.target_column = analysis.recommended_target
            result.date_column = analysis.date_column
            result.analysis_confidence = analysis.analysis_confidence

            if self.enable_progress:
                self._print_analysis_summary(analysis)

            # Step 3: Generate configuration
            if self.enable_progress:
                print("⚙️  Generating forecasting configuration...")

            config_rec, config_error = self._generate_configuration(analysis)
            if config_error:
                result.error_message = config_error
                result.suggestions = self._get_config_suggestions(analysis)
                return result

            config = config_rec.configuration
            result.configuration = config.to_dict()
            result.config_confidence = config.confidence

            # Override horizon if specified
            if horizon is not None:
                config.forecast_horizon = horizon
                result.configuration['forecast_config']['horizon'] = horizon

            if self.enable_progress:
                self._print_config_summary(config)

            # Step 4: Calculate overall confidence
            result.overall_confidence = self._calculate_overall_confidence(
                analysis.analysis_confidence,
                config.confidence,
                analysis.quality.score / 100,
                result.dataset_rows
            )
            result.confidence_level = self._get_confidence_level(result.overall_confidence)

            if self.enable_progress:
                print(f"\n📈 Overall Confidence: {result.overall_confidence:.0%} ({result.confidence_level.value.upper()})")

            # Step 5: Decide whether to auto-proceed
            should_proceed = self._should_auto_proceed(
                result.overall_confidence,
                require_confirmation
            )
            result.auto_proceeded = should_proceed

            if not should_proceed:
                # Low confidence - return configuration for user review
                result.success = False
                result.error_message = "Low confidence - please review configuration before forecasting"
                result.suggestions = [
                    "Review the auto-generated configuration",
                    f"Target column: {result.target_column}",
                    f"Date column: {result.date_column}",
                    f"Seasonal period: {config.seasonal_period}",
                    "Run 'ace-forecast configure' to adjust settings",
                    "Then run 'ace-forecast run' to execute forecast"
                ]
                return result

            # Step 6: Execute forecast
            if self.enable_progress:
                print("\n🚀 Executing forecast...")

            forecast_results, forecast_error = self._execute_forecast(df, config)
            if forecast_error:
                result.error_message = forecast_error
                result.suggestions = self._get_forecast_suggestions(config, df)
                return result

            result.predictions = forecast_results.get('predictions', [])
            result.metrics = forecast_results.get('metrics', {})
            result.success = True

            if self.enable_progress:
                print(f"   ✓ Forecast complete!")
                self._print_metrics_summary(result.metrics)

        except Exception as e:
            result.success = False
            result.error_message = f"Unexpected error: {str(e)}"
            result.suggestions = [
                "Check that your dataset is properly formatted",
                "Ensure all required columns are present",
                "Try running 'ace-forecast init' for detailed diagnostics",
                f"Error details: {type(e).__name__}"
            ]

        finally:
            result.execution_time_seconds = time.time() - start_time

        return result

    def _load_dataset(self, path: str) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
        """Load dataset with error handling"""
        try:
            path_obj = Path(path)

            if not path_obj.exists():
                return None, f"File not found: {path}"

            if path_obj.suffix == '.csv':
                df = pd.read_csv(path)
            elif path_obj.suffix in ['.xlsx', '.xls']:
                df = pd.read_excel(path)
            elif path_obj.suffix == '.parquet':
                df = pd.read_parquet(path)
            else:
                return None, f"Unsupported file format: {path_obj.suffix}"

            if len(df) == 0:
                return None, "Dataset is empty (0 rows)"

            if len(df.columns) == 0:
                return None, "Dataset has no columns"

            return df, None

        except Exception as e:
            return None, f"Failed to load dataset: {str(e)}"

    def _analyze_dataset(self, df: pd.DataFrame) -> Tuple[Any, Optional[str]]:
        """Analyze dataset with error handling"""
        try:
            analysis = self.analyzer.analyze(df)

            # Validate analysis results
            if not analysis.recommended_target:
                return None, "Could not detect target column for forecasting"

            if analysis.recommended_target not in df.columns:
                return None, f"Detected target column '{analysis.recommended_target}' not found in dataset"

            return analysis, None

        except Exception as e:
            return None, f"Dataset analysis failed: {str(e)}"

    def _generate_configuration(self, analysis: Any) -> Tuple[Any, Optional[str]]:
        """Generate configuration with error handling"""
        try:
            recommendation = self.config_agent.recommend_configuration(analysis)

            # Validate configuration
            config = recommendation.configuration
            if not config.target_column:
                return None, "Configuration missing target column"

            if not config.date_column:
                return None, "Configuration missing date column"

            return recommendation, None

        except Exception as e:
            return None, f"Configuration generation failed: {str(e)}"

    def _execute_forecast(
        self,
        df: pd.DataFrame,
        config: Any
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Execute forecast with error handling"""
        try:
            # Prepare data
            target_col = config.target_column
            date_col = config.date_column
            seasonal_period = config.seasonal_period
            horizon = config.forecast_horizon

            # Sort by date if date column available
            if date_col and date_col in df.columns:
                df[date_col] = pd.to_datetime(df[date_col])
                df = df.sort_values(date_col)
                start_date = df[date_col].iloc[0]
            else:
                start_date = pd.Timestamp('2024-01-01')

            # Extract target data
            target_data = df[target_col].values

            # Handle missing values
            if pd.isna(target_data).any():
                if config.handle_missing == 'forward_fill':
                    target_data = pd.Series(target_data).fillna(method='ffill').values
                elif config.handle_missing == 'interpolate':
                    target_data = pd.Series(target_data).interpolate().values
                elif config.handle_missing == 'drop':
                    target_data = target_data[~pd.isna(target_data)]

            # Split train/test
            test_size = min(0.2, horizon / len(target_data))  # 20% or horizon, whichever is smaller
            split = int(len(target_data) * (1 - test_size))
            train_data = target_data[:split]
            test_data = target_data[split:]

            # Select models based on dataset size
            enabled_models = self._select_models(len(train_data), config.enabled_models)

            # Create ensemble
            ensemble = UniversalEnsembleForecaster(
                target_col=target_col,
                ar1_window=config.ar1_window_size,
                ar1_historical_window=config.ar1_historical_window
            )

            # Initialize models
            ensemble.initialize_models(train_data, seasonal_period=seasonal_period)

            # Generate forecast
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore')  # Suppress ARIMA warnings
                results = ensemble.forecast_test_set(
                    train_data=train_data,
                    test_data=test_data,
                    start_date=start_date,
                    seasonal_period=seasonal_period
                )

            return results, None

        except Exception as e:
            return None, f"Forecast execution failed: {str(e)}"

    def _select_models(
        self,
        dataset_size: int,
        configured_models: List[str]
    ) -> List[str]:
        """
        Smart model selection based on dataset size.

        Small datasets (<100 rows): Use simple models only
        Medium datasets (100-500 rows): Use simple + ARIMA
        Large datasets (>500 rows): Use all configured models
        """
        if dataset_size < 100:
            # Small dataset - simple models only
            return ['naive_persistence', 'seasonal_avg']
        elif dataset_size < 500:
            # Medium dataset - no XGBoost (requires more data)
            return [m for m in configured_models if m != 'xgboost_full']
        else:
            # Large dataset - all models
            return configured_models

    def _calculate_overall_confidence(
        self,
        analysis_confidence: float,
        config_confidence: float,
        quality_score: float,
        dataset_rows: int
    ) -> float:
        """
        Calculate overall confidence score for auto-proceed decision.

        Factors:
        - Analysis confidence (40%)
        - Config confidence (30%)
        - Data quality (20%)
        - Dataset size (10%)
        """
        # Dataset size factor (sigmoid curve)
        size_factor = min(1.0, dataset_rows / 500)  # Maxes out at 500 rows

        # Weighted combination
        overall = (
            0.40 * analysis_confidence +
            0.30 * config_confidence +
            0.20 * quality_score +
            0.10 * size_factor
        )

        return overall

    def _get_confidence_level(self, confidence: float) -> ConfidenceLevel:
        """Convert confidence score to level"""
        if confidence >= 0.8:
            return ConfidenceLevel.HIGH
        elif confidence >= 0.6:
            return ConfidenceLevel.MEDIUM
        else:
            return ConfidenceLevel.LOW

    def _should_auto_proceed(
        self,
        confidence: float,
        require_confirmation: bool
    ) -> bool:
        """Decide whether to auto-proceed with forecast"""
        if require_confirmation:
            return False  # User requested manual confirmation

        return confidence >= self.auto_proceed_threshold

    # Error suggestion generators

    def _get_load_suggestions(self, path: str) -> List[str]:
        """Get suggestions for dataset loading errors"""
        suggestions = [
            "Verify file path is correct",
            "Check file format is CSV, Excel (.xlsx, .xls), or Parquet"
        ]

        path_obj = Path(path)
        if not path_obj.exists():
            # Find similar files
            parent = path_obj.parent
            if parent.exists():
                similar = [
                    f for f in parent.glob('*')
                    if f.suffix in ['.csv', '.xlsx', '.xls', '.parquet']
                ]
                if similar:
                    suggestions.append(f"Did you mean one of these files?")
                    for f in similar[:3]:
                        suggestions.append(f"  - {f.name}")

        return suggestions

    def _get_analysis_suggestions(self, df: pd.DataFrame) -> List[str]:
        """Get suggestions for analysis errors"""
        suggestions = [
            "Ensure dataset has at least one numeric column (for target)",
            "Ensure dataset has at least one date/timestamp column"
        ]

        # Check for numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            suggestions.append("⚠️  No numeric columns detected - add a numeric target column")
        else:
            suggestions.append(f"Numeric columns found: {', '.join(numeric_cols[:5])}")

        # Check for date columns
        date_like = [col for col in df.columns if any(
            keyword in col.lower() for keyword in ['date', 'time', 'day', 'month', 'year']
        )]
        if date_like:
            suggestions.append(f"Possible date columns: {', '.join(date_like)}")

        return suggestions

    def _get_config_suggestions(self, analysis: Any) -> List[str]:
        """Get suggestions for configuration errors"""
        return [
            "Review analysis results for data quality issues",
            "Ensure target column has sufficient data",
            "Check for missing values or outliers",
            f"Target candidates: {', '.join(analysis.target_candidates or ['None'])}"
        ]

    def _get_forecast_suggestions(
        self,
        config: Any,
        df: pd.DataFrame
    ) -> List[str]:
        """Get suggestions for forecast execution errors"""
        suggestions = [
            f"Verify target column '{config.target_column}' exists in dataset",
            "Check for missing values in target column",
            "Ensure dataset has sufficient historical data (30+ rows)"
        ]

        if config.target_column in df.columns:
            target_data = df[config.target_column]
            missing_pct = target_data.isna().sum() / len(target_data) * 100
            if missing_pct > 0:
                suggestions.append(f"⚠️  Target column has {missing_pct:.1f}% missing values")

        return suggestions

    # Progress display helpers

    def _print_analysis_summary(self, analysis: Any):
        """Print analysis summary"""
        print(f"   ✓ Target column: {analysis.recommended_target}")
        print(f"   ✓ Date column: {analysis.date_column or 'Not detected'}")

        if analysis.seasonality:
            print(f"   ✓ Seasonality: {analysis.seasonality.type.value} (period={analysis.seasonality.period})")

        if analysis.trend:
            print(f"   ✓ Trend: {analysis.trend.type.value}")

        print(f"   ✓ Data quality: {analysis.quality.score}/100")

    def _print_config_summary(self, config: Any):
        """Print configuration summary"""
        print(f"   ✓ Domain: {config.domain or 'custom'}")
        print(f"   ✓ Seasonal period: {config.seasonal_period} days")
        print(f"   ✓ Models: {', '.join(config.enabled_models)}")
        print(f"   ✓ Forecast horizon: {config.forecast_horizon} days")

    def _print_metrics_summary(self, metrics: Dict[str, float]):
        """Print forecast metrics summary"""
        print(f"\n📊 Forecast Accuracy:")
        print(f"   MAE:   {metrics.get('mae', 0):.2f}")
        print(f"   MAPE:  {metrics.get('mape', 0):.2f}%")
        print(f"   RMSE:  {metrics.get('rmse', 0):.2f}")
        print(f"   sMAPE: {metrics.get('smape', 0):.2f}%")


if __name__ == '__main__':  # pragma: no cover
    """Demo of zero-config forecasting"""

    print("Zero-Config Forecasting Demo")
    print("=" * 70)
    print()

    # Create sample dataset
    import numpy as np
    np.random.seed(42)
    n_days = 200
    dates = pd.date_range('2024-01-01', periods=n_days, freq='D')
    trend = np.linspace(1000, 1100, n_days)
    weekly = 200 * np.sin(2 * np.pi * np.arange(n_days) / 7)
    noise = np.random.normal(0, 50, n_days)

    df = pd.DataFrame({
        'date': dates,
        'sales': trend + weekly + noise,
        'price': np.random.uniform(10, 50, n_days)
    })
    df.to_csv('demo_retail.csv', index=False)

    # Test zero-config forecasting
    forecaster = ZeroConfigForecaster(enable_progress=True)
    result = forecaster.auto_forecast('demo_retail.csv')

    print()
    print("=" * 70)
    if result.success:
        print("✅ Zero-config forecasting successful!")
        print(f"   MAPE: {result.metrics['mape']:.2f}%")
        print(f"   Confidence: {result.overall_confidence:.0%}")
        print(f"   Execution time: {result.execution_time_seconds:.1f}s")
    else:
        print("❌ Zero-config forecasting failed")
        print(f"   Error: {result.error_message}")
        print(f"   Suggestions:")
        for suggestion in result.suggestions:
            print(f"     - {suggestion}")

    # Cleanup
    import os
    os.remove('demo_retail.csv')
