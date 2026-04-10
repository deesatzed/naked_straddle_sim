"""
Universal Forecasting Models

Baseline models that work across any domain.
"""

from ace_core.models.baseline import (
    NaivePersistence,
    SeasonalAverage,
    ARIMAModel,
    DayOfWeekAverage,
    ForecastResult
)

__all__ = [
    'NaivePersistence',
    'SeasonalAverage',
    'ARIMAModel',
    'DayOfWeekAverage',
    'ForecastResult',
]
