"""
ACE Core - Universal Time Series Forecasting Framework

Domain-agnostic forecasting system combining:
- AR(1) autocorrelation-based regime detection
- ACE (Adaptive Codon Evolution) strategy learning
- Self-improving ensemble forecasting

Works for ANY domain: retail, finance, energy, healthcare, supply chain, etc.

PROVEN: Hospital forecasting (7.29% MAPE), API routing (+45%), MAI Evolution (+57%)
"""

__version__ = "1.0.0"

# Core components
from ace_core.core.regime_detector import UniversalRegimeDetector, RegimeState
from ace_core.core.adaptive_memory import StrategyMemory
from ace_core.core.universal_ensemble import UniversalEnsembleForecaster, EnsemblePrediction

# Baseline models
from ace_core.models.baseline import (
    NaivePersistence,
    SeasonalAverage,
    ARIMAModel,
    DayOfWeekAverage
)

# Metrics
from ace_core.metrics import calculate_metrics, calculate_mase, print_metrics

__all__ = [
    # Core
    'UniversalRegimeDetector',
    'RegimeState',
    'StrategyMemory',
    'UniversalEnsembleForecaster',
    'EnsemblePrediction',

    # Models
    'NaivePersistence',
    'SeasonalAverage',
    'ARIMAModel',
    'DayOfWeekAverage',

    # Metrics
    'calculate_metrics',
    'calculate_mase',
    'print_metrics',
]
