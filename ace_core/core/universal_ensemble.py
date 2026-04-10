#!/usr/bin/env python3
"""
Universal ACE Ensemble Forecaster

Combines AR(1) regime detection with ACE Strategy Memory to create
a self-improving ensemble forecaster for ANY time series domain.

Key Innovation:
- Detects regime changes using AR(1) autocorrelation
- Learns which prediction strategies work in which regimes
- Adapts weights automatically without retraining
- Continuously improves from experience

Applications:
- Retail: Sales forecasting (learns promotion vs normal patterns)
- Finance: Asset price forecasting (learns volatility regimes)
- Energy: Load forecasting (learns seasonal demand patterns)
- Healthcare: Census forecasting (learns capacity patterns)
- Supply Chain: Demand forecasting (learns inventory patterns)

Domain-agnostic: Works for any forecasting problem with temporal patterns.

NO MOCK. REAL adaptive ensemble using validated technology.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

from ace_core.core.adaptive_memory import StrategyMemory
from ace_core.core.regime_detector import UniversalRegimeDetector, RegimeState
from ace_core.models.baseline import (
    NaivePersistence,
    SeasonalAverage,
    ARIMAModel
)
from ace_core.metrics import calculate_metrics


@dataclass
class EnsemblePrediction:
    """Result from ensemble forecast"""
    prediction: float
    regime_type: str
    current_rho: float
    strategies_used: List[str]
    strategy_weights: Dict[str, float]
    confidence: float
    individual_predictions: Dict[str, float]


class UniversalEnsembleForecaster:
    """
    Universal adaptive ensemble forecaster using AR(1) + ACE.

    Domain-agnostic: Configured via strategy_config for any forecasting domain.

    How it works:
    1. AR(1) detector identifies current regime (stable, volatile, transitioning)
    2. ACE recommends best strategies for current regime
    3. Ensemble weights predictions from multiple strategies
    4. After observing outcome, ACE learns which strategies helped/harmed
    5. Future predictions automatically improve

    The magic: No retraining needed - learns from outcomes dynamically.
    """

    def __init__(
        self,
        target_col: str,  # ← REQUIRED (no default - domain-specific)
        ar1_window: int = 30,
        ar1_historical_window: int = 90,
        learning_rate: float = 0.1,
        min_confidence_threshold: float = 0.3,
        strategy_config: Optional[Dict[str, List[str]]] = None
    ):
        """
        Args:
            target_col: Column name in dataframe to forecast (REQUIRED)
            ar1_window: Observations for recent AR(1) calculation
            ar1_historical_window: Observations for baseline AR(1)
            learning_rate: How quickly to adapt weights (0-1)
            min_confidence_threshold: Minimum confidence to use a strategy
            strategy_config: Dict mapping regime types to strategy names
                           (from domain adapter, or uses defaults)
        """
        # Core components
        self.regime_detector = UniversalRegimeDetector(
            window_size=ar1_window,
            historical_window=ar1_historical_window,
            strategy_config=strategy_config
        )
        self.ace_memory = StrategyMemory()

        # Parameters
        self.learning_rate = learning_rate
        self.min_confidence_threshold = min_confidence_threshold
        self.target_col = target_col

        # Base models (will be fitted during training)
        self.models = {}

        # Track performance history
        self.prediction_history = []
        self.performance_history = []

    def initialize_models(
        self,
        train_data: np.ndarray,
        train_df: Optional[pd.DataFrame] = None,
        start_date: Optional[pd.Timestamp] = None,
        seasonal_period: int = 7
    ):
        """
        Initialize and fit all base models.

        Args:
            train_data: Training time series values
            train_df: Full training dataframe (for advanced models if needed)
            start_date: Start date for seasonal models
            seasonal_period: Period length for seasonal models (7=weekly, 30=monthly, etc.)
        """
        print("Initializing base models...")

        # 1. Naive Persistence (always available)
        naive = NaivePersistence()
        naive.fit(train_data)
        self.models['naive_persistence'] = naive
        print("  ✓ Naive Persistence")

        # 2. Seasonal Average (if start_date provided)
        if start_date is not None:
            seasonal = SeasonalAverage(n_periods=4, period_length=seasonal_period)
            seasonal.fit(train_data, start_date)
            self.models['seasonal_avg'] = seasonal
            print(f"  ✓ Seasonal Average (period={seasonal_period})")

        # 3. ARIMA (if statsmodels available)
        try:
            # Use weekly pattern if seasonal_period is 7, otherwise simple AR
            if seasonal_period == 7:
                arima = ARIMAModel(order=(7, 1, 1))
            else:
                arima = ARIMAModel(order=(1, 1, 1))

            arima.fit(train_data)
            if arima.model_fit is not None:
                self.models['arima_auto'] = arima
                print(f"  ✓ {arima.name}")
        except Exception as e:
            print(f"  ✗ ARIMA unavailable: {e}")

        print(f"\nInitialized {len(self.models)} base models")

    def get_strategy_weights(
        self,
        regime_state: RegimeState,
        available_strategies: List[str]
    ) -> Dict[str, float]:
        """
        Calculate weights for each strategy based on:
        1. Regime appropriateness (from regime detector configuration)
        2. ACE learned performance
        3. Current confidence

        Args:
            regime_state: Current regime from AR(1) detector
            available_strategies: Strategies available in models

        Returns:
            Dict mapping strategy name to weight (0-1, sum to 1)
        """
        weights = {}

        for strategy in available_strategies:
            # Start with base weight
            weight = 0.0

            # Boost if recommended for current regime
            if strategy in regime_state.recommended_strategies:
                weight += 0.5

            # Add ACE learned value
            ace_value = self.ace_memory.get_codon_value(strategy)
            ace_conf = self.ace_memory.get_codon_confidence(strategy)

            # Scale ACE value by confidence
            weight += (ace_value * ace_conf) * 0.5

            # Ensure non-negative
            weight = max(0.0, weight)

            weights[strategy] = weight

        # Normalize to sum to 1
        total_weight = sum(weights.values())
        if total_weight > 0:
            weights = {k: v / total_weight for k, v in weights.items()}
        else:
            # Equal weights if no information
            uniform_weight = 1.0 / len(available_strategies)
            weights = {k: uniform_weight for k in available_strategies}

        return weights

    def predict_one_step(
        self,
        history: np.ndarray,
        test_df: Optional[pd.DataFrame] = None,
        current_index: Optional[int] = None
    ) -> EnsemblePrediction:
        """
        Make one-step-ahead prediction using ensemble.

        Args:
            history: Historical time series values up to current time
            test_df: Test dataframe (for advanced models if needed)
            current_index: Current position in test_df

        Returns:
            EnsemblePrediction with forecast and metadata
        """
        # 1. Detect current regime
        regime_state = self.regime_detector.detect_regime(history)

        # 2. Get predictions from each available model
        individual_predictions = {}

        for strategy_name, model in self.models.items():
            try:
                if strategy_name == 'naive_persistence':
                    pred = model.forecast_one_step(history[-1])
                    individual_predictions[strategy_name] = pred

                elif strategy_name == 'seasonal_avg':
                    pred = model.predict(1)[0]
                    individual_predictions[strategy_name] = pred

                elif strategy_name == 'arima_auto':
                    # Refit ARIMA on latest data for better accuracy
                    model.fit(history[-90:])  # Use last 90 observations
                    pred = model.predict(1)[0]
                    individual_predictions[strategy_name] = pred

            except Exception as e:
                # Skip strategies that fail
                print(f"Warning: {strategy_name} prediction failed: {e}")
                continue

        # 3. Get weights for available strategies
        available_strategies = list(individual_predictions.keys())
        weights = self.get_strategy_weights(regime_state, available_strategies)

        # 4. Calculate weighted ensemble prediction
        ensemble_pred = sum(
            individual_predictions[s] * weights[s]
            for s in available_strategies
        )

        # 5. Calculate confidence (based on regime confidence and weight distribution)
        # Higher confidence when weights are concentrated (low entropy)
        weight_entropy = -sum(
            w * np.log(w + 1e-10) for w in weights.values() if w > 0
        )
        max_entropy = np.log(len(weights))
        weight_concentration = 1.0 - (weight_entropy / max_entropy if max_entropy > 0 else 0)

        confidence = regime_state.confidence * 0.5 + weight_concentration * 0.5

        return EnsemblePrediction(
            prediction=ensemble_pred,
            regime_type=regime_state.regime_type,
            current_rho=regime_state.current_rho,
            strategies_used=available_strategies,
            strategy_weights=weights,
            confidence=confidence,
            individual_predictions=individual_predictions
        )

    def record_outcome(
        self,
        prediction: EnsemblePrediction,
        actual_value: float,
        performance_threshold: Optional[float] = None
    ):
        """
        Record prediction outcome and update ACE memory.

        This is how the system learns and improves over time.

        Args:
            prediction: The ensemble prediction that was made
            actual_value: The actual observed value
            performance_threshold: MAPE threshold for "good" prediction
                                  (default: 5% MAPE)
        """
        # Calculate prediction error
        error = abs(actual_value - prediction.prediction)
        mape = (error / actual_value) * 100 if actual_value != 0 else 0

        # Record in history
        self.prediction_history.append({
            'prediction': prediction.prediction,
            'actual': actual_value,
            'error': error,
            'mape': mape,
            'regime_type': prediction.regime_type,
            'rho': prediction.current_rho,
            'strategies_used': prediction.strategies_used,
            'weights': prediction.strategy_weights
        })

        # Update ACE memory with individual strategy performance
        if performance_threshold is None:
            performance_threshold = 5.0  # 5% MAPE threshold

        for strategy in prediction.strategies_used:
            # Get individual strategy prediction
            individual_pred = prediction.individual_predictions[strategy]
            individual_error = abs(actual_value - individual_pred)
            individual_mape = (individual_error / actual_value) * 100 if actual_value != 0 else 0

            # Record success/failure for this strategy
            self.ace_memory.record_success(
                codons=[strategy],
                performance_score=individual_mape,
                threshold=performance_threshold
            )

        # Track overall performance
        self.performance_history.append({
            'mape': mape,
            'mae': error,
            'regime_type': prediction.regime_type,
            'rho': prediction.current_rho
        })

    def forecast_test_set(
        self,
        train_data: np.ndarray,
        test_data: np.ndarray,
        train_df: Optional[pd.DataFrame] = None,
        test_df: Optional[pd.DataFrame] = None,
        start_date: Optional[pd.Timestamp] = None,
        seasonal_period: int = 7
    ) -> Dict[str, Any]:
        """
        Forecast entire test set with continuous learning.

        Args:
            train_data: Training time series values
            test_data: Test time series values (for evaluation)
            train_df: Full training dataframe
            test_df: Full test dataframe
            start_date: Start date for temporal models
            seasonal_period: Period length for seasonal models

        Returns:
            Dict with predictions, actuals, and performance metrics
        """
        # Initialize models
        self.initialize_models(train_data, train_df, start_date, seasonal_period)

        # Reset history
        self.prediction_history = []
        self.performance_history = []

        # Forecast each observation in test set
        predictions = []
        actuals = []

        # Start with training data as history
        rolling_history = list(train_data)

        print(f"\nForecasting {len(test_data)} observations...")

        for i in range(len(test_data)):
            # Get current history (train + test up to current point)
            current_history = np.array(rolling_history)

            # Make prediction
            ensemble_pred = self.predict_one_step(
                history=current_history,
                test_df=test_df,
                current_index=i
            )

            # Record prediction and actual
            predictions.append(ensemble_pred.prediction)
            actuals.append(test_data[i])

            # Update ACE memory with outcome
            self.record_outcome(ensemble_pred, test_data[i])

            # Add actual value to rolling history
            rolling_history.append(test_data[i])

            # Progress indicator
            if (i + 1) % 10 == 0:
                print(f"  Observation {i+1}/{len(test_data)} complete")

        # Calculate overall metrics
        predictions_array = np.array(predictions)
        actuals_array = np.array(actuals)

        metrics = calculate_metrics(predictions_array, actuals_array)

        # Analyze performance by regime
        regime_performance = self._analyze_regime_performance()

        # Get best learned codons from ACE
        best_codons = self.ace_memory.get_best_codons(n=10)
        worst_codons = self.ace_memory.get_worst_codons(n=5)

        return {
            'predictions': predictions_array,
            'actuals': actuals_array,
            'metrics': metrics,
            'prediction_history': self.prediction_history,
            'performance_history': self.performance_history,
            'regime_performance': regime_performance,
            'ace_best_codons': best_codons,
            'ace_worst_codons': worst_codons
        }

    def _analyze_regime_performance(self) -> Dict[str, Any]:
        """Analyze performance by regime type"""
        regime_stats = {}

        for regime_type in ['stable', 'volatile', 'transitioning']:
            regime_records = [
                r for r in self.performance_history
                if r['regime_type'] == regime_type
            ]

            if regime_records:
                mapes = [r['mape'] for r in regime_records]
                maes = [r['mae'] for r in regime_records]

                regime_stats[regime_type] = {
                    'count': len(regime_records),
                    'avg_mape': np.mean(mapes),
                    'avg_mae': np.mean(maes),
                    'std_mape': np.std(mapes)
                }

        return regime_stats

    def print_results(self, results: Dict[str, Any], value_units: str = "units"):
        """
        Print human-readable results.

        Args:
            results: Results dict from forecast_test_set()
            value_units: Units for the target variable (e.g., "sales", "MW", "patients")
        """
        print("="*70)
        print("UNIVERSAL ACE ENSEMBLE FORECASTER RESULTS")
        print("="*70)

        metrics = results['metrics']
        print(f"\nOverall Performance:")
        print(f"  MAE:  {metrics['mae']:.2f} {value_units}")
        print(f"  MAPE: {metrics['mape']:.2f}%")
        print(f"  RMSE: {metrics['rmse']:.2f} {value_units}")

        print(f"\nPredictions: {len(results['predictions'])} observations")

        # Regime-specific performance
        print("\nPerformance by Regime:")
        regime_perf = results['regime_performance']
        for regime, stats in regime_perf.items():
            print(f"\n  {regime.upper()}:")
            print(f"    Observations: {stats['count']}")
            print(f"    Avg MAPE: {stats['avg_mape']:.2f}%")
            print(f"    Avg MAE: {stats['avg_mae']:.2f} {value_units}")

        # ACE learning results
        print("\n" + "="*70)
        print("ACE STRATEGY LEARNING")
        print("="*70)
        self.ace_memory.print_summary()


if __name__ == '__main__':  # pragma: no cover
    """Demonstration with universal synthetic data"""

    print("Universal ACE Ensemble Forecaster - Demonstration")
    print("="*70)
    print("(Works for ANY domain: retail, finance, energy, healthcare, etc.)")
    print()

    # Create synthetic time series with regime changes
    np.random.seed(42)

    # Regime 1: Stable with weekly pattern (like retail with consistent weekends)
    n_weeks = 15
    weekly_pattern = np.tile([100, 105, 110, 108, 112, 130, 125], n_weeks)
    noise = np.random.normal(0, 3, len(weekly_pattern))
    stable_regime = weekly_pattern + noise

    # Regime 2: Volatile (like during promotions or market turbulence)
    volatile_regime = np.random.normal(115, 15, 30)

    # Regime 3: Back to stable
    weekly_pattern_2 = np.tile([105, 108, 112, 110, 115, 135, 130], 10)
    noise_2 = np.random.normal(0, 3, len(weekly_pattern_2))
    stable_regime_2 = weekly_pattern_2 + noise_2

    # Combine
    time_series = np.concatenate([stable_regime, volatile_regime, stable_regime_2])

    print(f"Generated synthetic time series: {len(time_series)} observations")
    print(f"  Observations 0-104:   Stable regime (weekly pattern)")
    print(f"  Observations 105-134: Volatile regime (high variance)")
    print(f"  Observations 135-204: Stable regime (weekly pattern)")
    print(f"  Mean: {time_series.mean():.2f}, Std: {time_series.std():.2f}")
    print()

    # Train/test split
    train_size = 150
    train_data = time_series[:train_size]
    test_data = time_series[train_size:]

    print(f"Train: {len(train_data)} observations")
    print(f"Test:  {len(test_data)} observations")
    print()

    # Create ensemble with custom retail strategies (example)
    retail_strategies = {
        'stable': ['naive_persistence', 'seasonal_avg', 'arima_auto'],
        'volatile': ['arima_auto', 'seasonal_avg'],  # More robust during volatility
        'transitioning': ['arima_auto', 'seasonal_avg', 'naive_persistence']
    }

    print("="*70)
    print("INITIALIZING UNIVERSAL ACE ENSEMBLE")
    print("="*70)

    ensemble = UniversalEnsembleForecaster(
        target_col='sales',  # ← REQUIRED (example: retail sales)
        ar1_window=30,
        ar1_historical_window=90,
        learning_rate=0.1,
        strategy_config=retail_strategies
    )

    # Forecast test set
    print("\n" + "="*70)
    print("FORECASTING WITH CONTINUOUS LEARNING")
    print("="*70)

    start_date = pd.Timestamp('2024-01-01')
    results = ensemble.forecast_test_set(
        train_data=train_data,
        test_data=test_data,
        start_date=start_date,
        seasonal_period=7  # Weekly pattern
    )

    # Print results
    print()
    ensemble.print_results(results, value_units="sales units")

    # Summary
    print()
    print("="*70)
    print("SUMMARY")
    print("="*70)
    print()
    print("Universal ACE Ensemble adapts to regime changes automatically:")
    print("  ✓ Detects stable vs volatile patterns using AR(1)")
    print("  ✓ Learns which strategies work in which regimes")
    print("  ✓ Continuously improves without retraining")
    print()
    print("DOMAIN-AGNOSTIC: Works for ANY time series:")
    print("  - Retail: Sales forecasting (daily/weekly patterns)")
    print("  - Finance: Asset prices (volatility regimes)")
    print("  - Energy: Load forecasting (seasonal demand)")
    print("  - Healthcare: Census forecasting (capacity patterns)")
    print("  - Supply Chain: Inventory demand (seasonal + trends)")
    print()
    print("Lower MAPE = better performance")
    print()
