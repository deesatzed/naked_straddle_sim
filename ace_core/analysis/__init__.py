"""
Dataset Analysis

Automatically analyze datasets to detect forecasting characteristics:
- Column types (date, numeric, categorical)
- Seasonality patterns (weekly, monthly, yearly)
- Trends (increasing, decreasing, stationary)
- Data quality (missing values, outliers, consistency)
"""

from ace_core.analysis.dataset_analyzer import (
    DatasetAnalyzer,
    AnalysisResult,
    ColumnInfo,
    SeasonalityInfo,
    TrendInfo,
    DataQualityScore
)

__all__ = [
    'DatasetAnalyzer',
    'AnalysisResult',
    'ColumnInfo',
    'SeasonalityInfo',
    'TrendInfo',
    'DataQualityScore'
]
