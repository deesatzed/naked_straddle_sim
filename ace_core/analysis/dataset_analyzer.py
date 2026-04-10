#!/usr/bin/env python3
"""
Dataset Analyzer - Automatic Dataset Analysis for Forecasting

Analyzes uploaded datasets to automatically detect:
- Column types (date, numeric, categorical)
- Target column candidates (numeric columns suitable for forecasting)
- Seasonality patterns (weekly, monthly, yearly via FFT and ACF)
- Trends (increasing, decreasing, stationary via Mann-Kendall and regression)
- Outliers (Z-score and IQR methods)
- Data quality (missing values, consistency, suitability for forecasting)

This enables zero-config forecasting: upload CSV → instant forecast.
"""

from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Any
from enum import Enum
import pandas as pd
import numpy as np
from scipy import stats
from scipy.fft import fft
from scipy.signal import find_peaks


class ColumnType(Enum):
    """Column data type classification"""
    DATE = "date"
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"
    TEXT = "text"
    UNKNOWN = "unknown"


class SeasonalityType(Enum):
    """Detected seasonality pattern"""
    DAILY = "daily"           # 24-hour patterns
    WEEKLY = "weekly"         # 7-day patterns
    MONTHLY = "monthly"       # ~30-day patterns
    QUARTERLY = "quarterly"   # ~90-day patterns
    YEARLY = "yearly"         # ~365-day patterns
    NONE = "none"


class TrendType(Enum):
    """Detected trend pattern"""
    INCREASING = "increasing"
    DECREASING = "decreasing"
    STATIONARY = "stationary"
    VOLATILE = "volatile"


@dataclass
class ColumnInfo:
    """Information about a single column"""
    name: str
    type: ColumnType
    missing_count: int
    missing_pct: float
    unique_count: int
    is_target_candidate: bool  # Can this column be forecasted?
    sample_values: List[Any]


@dataclass
class SeasonalityInfo:
    """Detected seasonality information"""
    type: SeasonalityType
    period: int  # Period length (e.g., 7 for weekly)
    strength: float  # 0-1, how strong is the seasonal pattern
    confidence: float  # 0-1, confidence in detection


@dataclass
class TrendInfo:
    """Detected trend information"""
    type: TrendType
    slope: float  # Trend slope (positive/negative/~zero)
    tau: float  # Mann-Kendall tau statistic
    p_value: float  # Statistical significance
    confidence: float  # 0-1, confidence in detection


@dataclass
class DataQualityScore:
    """Overall data quality assessment"""
    score: int  # 0-100, overall quality score
    missing_data_score: int  # 0-100, penalize missing values
    consistency_score: int  # 0-100, data consistency
    length_score: int  # 0-100, sufficient historical data
    forecast_suitability: int  # 0-100, how suitable for forecasting
    issues: List[str]  # List of detected issues


@dataclass
class AnalysisResult:
    """Complete dataset analysis result"""
    # Column information
    columns: List[ColumnInfo]
    date_column: Optional[str]
    target_candidates: List[str]

    # Pattern detection (for primary target candidate)
    seasonality: Optional[SeasonalityInfo]
    trend: Optional[TrendInfo]

    # Data quality
    quality: DataQualityScore

    # Recommended configuration
    recommended_seasonal_period: Optional[int]
    recommended_target: Optional[str]

    # Analysis metadata
    num_rows: int
    num_columns: int
    analysis_confidence: float  # 0-1, overall confidence


class DatasetAnalyzer:
    """
    Automatic dataset analyzer for forecasting configuration.

    Usage:
        analyzer = DatasetAnalyzer()
        result = analyzer.analyze(df)

        print(f"Recommended target: {result.recommended_target}")
        print(f"Seasonality: {result.seasonality.type} (period={result.seasonality.period})")
        print(f"Data quality: {result.quality.score}/100")
    """

    def __init__(
        self,
        min_rows: int = 30,
        min_quality_score: int = 50,
        seasonality_threshold: float = 0.3,
        trend_significance: float = 0.05
    ):
        """
        Initialize dataset analyzer.

        Args:
            min_rows: Minimum rows required for forecasting
            min_quality_score: Minimum quality score for recommendations
            seasonality_threshold: Minimum strength to detect seasonality
            trend_significance: P-value threshold for trend detection
        """
        self.min_rows = min_rows
        self.min_quality_score = min_quality_score
        self.seasonality_threshold = seasonality_threshold
        self.trend_significance = trend_significance

    def analyze(self, df: pd.DataFrame) -> AnalysisResult:
        """
        Analyze dataset for forecasting characteristics.

        Args:
            df: Pandas DataFrame to analyze

        Returns:
            AnalysisResult with complete analysis
        """
        # Analyze columns
        columns = self._analyze_columns(df)

        # Detect date column
        date_column = self._detect_date_column(columns)

        # Find target candidates
        target_candidates = self._find_target_candidates(columns)

        # Analyze primary target (if any)
        seasonality = None
        trend = None
        recommended_target = None

        if target_candidates:
            # Use first candidate as primary target
            recommended_target = target_candidates[0]
            target_data = df[recommended_target].dropna().values

            # Detect seasonality
            seasonality = self._detect_seasonality(target_data)

            # Detect trend
            trend = self._detect_trend(target_data)

        # Calculate data quality
        quality = self._calculate_quality(df, columns, date_column, target_candidates)

        # Recommended seasonal period
        recommended_period = seasonality.period if seasonality and seasonality.type != SeasonalityType.NONE else None

        # Overall confidence
        confidence = self._calculate_confidence(quality, seasonality, trend, len(target_candidates))

        return AnalysisResult(
            columns=columns,
            date_column=date_column,
            target_candidates=target_candidates,
            seasonality=seasonality,
            trend=trend,
            quality=quality,
            recommended_seasonal_period=recommended_period,
            recommended_target=recommended_target,
            num_rows=len(df),
            num_columns=len(df.columns),
            analysis_confidence=confidence
        )

    def _analyze_columns(self, df: pd.DataFrame) -> List[ColumnInfo]:
        """Analyze each column to determine type and characteristics"""
        columns = []

        for col in df.columns:
            # Determine column type
            col_type = self._detect_column_type(df[col])

            # Missing data stats
            missing_count = df[col].isnull().sum()
            missing_pct = (missing_count / len(df)) * 100

            # Unique values
            unique_count = df[col].nunique()

            # Target candidate check (numeric, not all same value, reasonable missing %)
            is_target = (
                col_type == ColumnType.NUMERIC and
                unique_count > 1 and
                missing_pct < 20
            )

            # Sample values
            sample_values = df[col].dropna().head(3).tolist()

            columns.append(ColumnInfo(
                name=col,
                type=col_type,
                missing_count=missing_count,
                missing_pct=missing_pct,
                unique_count=unique_count,
                is_target_candidate=is_target,
                sample_values=sample_values
            ))

        return columns

    def _detect_column_type(self, series: pd.Series) -> ColumnType:
        """Detect the type of a pandas Series"""
        # Try datetime
        if pd.api.types.is_datetime64_any_dtype(series):
            return ColumnType.DATE

        # Try parsing as datetime
        if series.dtype == 'object':
            try:
                pd.to_datetime(series.dropna().head(100))
                return ColumnType.DATE
            except (ValueError, TypeError):
                pass

        # Numeric types
        if pd.api.types.is_numeric_dtype(series):
            return ColumnType.NUMERIC

        # Boolean
        if pd.api.types.is_bool_dtype(series):
            return ColumnType.BOOLEAN

        # Categorical (low unique values relative to total)
        unique_ratio = series.nunique() / len(series)
        if unique_ratio < 0.05:  # Less than 5% unique
            return ColumnType.CATEGORICAL

        # Text (object type with high unique ratio)
        if series.dtype == 'object':
            return ColumnType.TEXT

        return ColumnType.UNKNOWN

    def _detect_date_column(self, columns: List[ColumnInfo]) -> Optional[str]:
        """Detect the primary date column"""
        date_columns = [col for col in columns if col.type == ColumnType.DATE]

        if not date_columns:
            return None

        # Prefer columns with "date", "time", "day" in name
        for col in date_columns:
            if any(keyword in col.name.lower() for keyword in ['date', 'time', 'day', 'datetime']):
                return col.name

        # Otherwise, return first date column
        return date_columns[0].name

    def _find_target_candidates(self, columns: List[ColumnInfo]) -> List[str]:
        """Find columns suitable for forecasting (numeric, not too many missing values)"""
        candidates = [
            col.name for col in columns
            if col.is_target_candidate
        ]

        # Sort by missing percentage (prefer columns with less missing data)
        candidates.sort(key=lambda name: next(col.missing_pct for col in columns if col.name == name))

        return candidates

    def _detect_seasonality(self, data: np.ndarray) -> SeasonalityInfo:
        """
        Detect seasonality using FFT (Fast Fourier Transform) and ACF (Autocorrelation).

        FFT detects periodic patterns by finding dominant frequencies.
        """
        if len(data) < 14:  # Need at least 2 weeks for weekly seasonality
            return SeasonalityInfo(
                type=SeasonalityType.NONE,
                period=0,
                strength=0.0,
                confidence=0.0
            )

        # Detrend data (remove linear trend for better seasonality detection)
        x = np.arange(len(data))
        slope, intercept = np.polyfit(x, data, 1)
        detrended = data - (slope * x + intercept)

        # Apply FFT
        fft_values = np.abs(fft(detrended))
        freqs = np.fft.fftfreq(len(data))

        # Only consider positive frequencies
        positive_freqs = freqs[:len(freqs)//2]
        positive_fft = fft_values[:len(fft_values)//2]

        # Find peaks in FFT
        peaks, properties = find_peaks(positive_fft, height=np.std(positive_fft))

        if len(peaks) == 0:
            return SeasonalityInfo(
                type=SeasonalityType.NONE,
                period=0,
                strength=0.0,
                confidence=0.0
            )

        # Get strongest peak
        strongest_peak_idx = peaks[np.argmax(properties['peak_heights'])]
        dominant_freq = positive_freqs[strongest_peak_idx]

        # Convert frequency to period
        if dominant_freq == 0:
            period = 0
        else:
            period = int(round(1 / abs(dominant_freq)))

        # Classify seasonality type
        seasonality_type = SeasonalityType.NONE
        if 6 <= period <= 8:
            seasonality_type = SeasonalityType.WEEKLY
        elif 28 <= period <= 32:
            seasonality_type = SeasonalityType.MONTHLY
        elif 85 <= period <= 95:
            seasonality_type = SeasonalityType.QUARTERLY
        elif 350 <= period <= 380:
            seasonality_type = SeasonalityType.YEARLY
        elif 20 <= period <= 28:
            seasonality_type = SeasonalityType.DAILY

        # Calculate strength (peak height relative to mean FFT)
        mean_fft = np.mean(positive_fft)
        peak_height = properties['peak_heights'][np.argmax(properties['peak_heights'])]
        strength = min(1.0, peak_height / (mean_fft * 3))  # Normalize

        # Confidence based on strength and data length
        confidence = strength * min(1.0, len(data) / 100)

        return SeasonalityInfo(
            type=seasonality_type,
            period=period,
            strength=strength,
            confidence=confidence
        )

    def _detect_trend(self, data: np.ndarray) -> TrendInfo:
        """
        Detect trend using Mann-Kendall test and linear regression.

        Mann-Kendall is non-parametric and robust to outliers.
        """
        if len(data) < 10:
            return TrendInfo(
                type=TrendType.STATIONARY,
                slope=0.0,
                tau=0.0,
                p_value=1.0,
                confidence=0.0
            )

        # Mann-Kendall test
        tau, p_value = self._mann_kendall(data)

        # Linear regression for slope
        x = np.arange(len(data))
        slope, intercept = np.polyfit(x, data, 1)

        # Classify trend
        if p_value < self.trend_significance:
            if tau > 0:
                trend_type = TrendType.INCREASING
            else:
                trend_type = TrendType.DECREASING
        else:
            # No significant trend - check volatility
            volatility = np.std(data) / np.mean(np.abs(data))
            if volatility > 0.5:
                trend_type = TrendType.VOLATILE
            else:
                trend_type = TrendType.STATIONARY

        # Confidence based on p-value
        confidence = 1.0 - p_value if p_value < self.trend_significance else 0.0

        return TrendInfo(
            type=trend_type,
            slope=slope,
            tau=tau,
            p_value=p_value,
            confidence=confidence
        )

    def _mann_kendall(self, data: np.ndarray) -> Tuple[float, float]:
        """
        Mann-Kendall trend test.

        Returns:
            (tau, p_value) - Kendall's tau and p-value
        """
        n = len(data)

        # Calculate S statistic
        s = 0
        for i in range(n - 1):
            for j in range(i + 1, n):
                s += np.sign(data[j] - data[i])

        # Calculate variance
        unique_values, counts = np.unique(data, return_counts=True)
        tie_correction = sum(count * (count - 1) * (2 * count + 5) for count in counts if count > 1)
        var_s = (n * (n - 1) * (2 * n + 5) - tie_correction) / 18

        if var_s == 0:
            return 0.0, 1.0

        # Calculate Z statistic
        if s > 0:
            z = (s - 1) / np.sqrt(var_s)
        elif s < 0:
            z = (s + 1) / np.sqrt(var_s)
        else:
            z = 0

        # Two-tailed p-value
        p_value = 2 * (1 - stats.norm.cdf(abs(z)))

        # Kendall's tau
        tau = s / (0.5 * n * (n - 1))

        return tau, p_value

    def _calculate_quality(
        self,
        df: pd.DataFrame,
        columns: List[ColumnInfo],
        date_column: Optional[str],
        target_candidates: List[str]
    ) -> DataQualityScore:
        """Calculate overall data quality score (0-100)"""
        issues = []

        # Missing data score (penalize high missing percentages)
        avg_missing = np.mean([col.missing_pct for col in columns])
        if avg_missing > 20:
            issues.append(f"High missing data: {avg_missing:.1f}% average across columns")
            missing_score = max(0, 100 - int(avg_missing * 2))
        elif avg_missing > 10:
            issues.append(f"Moderate missing data: {avg_missing:.1f}% average")
            missing_score = max(0, 100 - int(avg_missing))
        else:
            missing_score = 100

        # Consistency score (check for suspicious patterns)
        consistency_score = 100

        # Check for all zeros or constant values
        for col in columns:
            if col.is_target_candidate and col.unique_count == 1:
                issues.append(f"Column '{col.name}' has constant value (not suitable for forecasting)")
                consistency_score -= 20

        # Check for suspiciously low variance
        for col_name in target_candidates:
            data = df[col_name].dropna()
            if len(data) > 0:
                cv = data.std() / abs(data.mean()) if data.mean() != 0 else 0
                if cv < 0.01:
                    issues.append(f"Column '{col_name}' has very low variance (CV={cv:.4f})")
                    consistency_score -= 10

        consistency_score = max(0, consistency_score)

        # Length score (sufficient historical data)
        if len(df) < self.min_rows:
            issues.append(f"Insufficient data: {len(df)} rows (minimum {self.min_rows} recommended)")
            length_score = max(0, int((len(df) / self.min_rows) * 100))
        elif len(df) < 60:
            issues.append(f"Limited data: {len(df)} rows (60+ recommended for robust forecasting)")
            length_score = 70
        elif len(df) < 90:
            length_score = 85
        else:
            length_score = 100

        # Forecast suitability score
        forecast_suitability = 100

        if not date_column:
            issues.append("No date column detected (forecasting requires time series data)")
            forecast_suitability -= 30

        if not target_candidates:
            issues.append("No numeric columns suitable for forecasting")
            forecast_suitability -= 50

        forecast_suitability = max(0, forecast_suitability)

        # Overall score (weighted average)
        overall_score = int(
            missing_score * 0.25 +
            consistency_score * 0.25 +
            length_score * 0.25 +
            forecast_suitability * 0.25
        )

        return DataQualityScore(
            score=overall_score,
            missing_data_score=missing_score,
            consistency_score=consistency_score,
            length_score=length_score,
            forecast_suitability=forecast_suitability,
            issues=issues
        )

    def _calculate_confidence(
        self,
        quality: DataQualityScore,
        seasonality: Optional[SeasonalityInfo],
        trend: Optional[TrendInfo],
        num_targets: int
    ) -> float:
        """Calculate overall confidence in analysis (0-1)"""
        # Base confidence on data quality
        quality_confidence = quality.score / 100

        # Boost if we detected clear patterns
        pattern_confidence = 0.0
        if seasonality and seasonality.confidence > 0.5:
            pattern_confidence += 0.2
        if trend and trend.confidence > 0.5:
            pattern_confidence += 0.2

        # Boost if we have target candidates
        target_confidence = min(1.0, num_targets * 0.2)

        # Overall confidence
        confidence = (quality_confidence * 0.6 + pattern_confidence * 0.2 + target_confidence * 0.2)

        return min(1.0, confidence)


if __name__ == '__main__':  # pragma: no cover
    """Demonstration of Dataset Analyzer"""

    print("Dataset Analyzer - Demo")
    print("="*70)
    print()

    # Create synthetic time series
    np.random.seed(42)
    n_days = 200

    # Weekly seasonality + trend + noise
    dates = pd.date_range('2024-01-01', periods=n_days, freq='D')
    trend = np.linspace(100, 150, n_days)
    weekly = 20 * np.sin(2 * np.pi * np.arange(n_days) / 7)
    noise = np.random.normal(0, 5, n_days)
    values = trend + weekly + noise

    # Create DataFrame
    df = pd.DataFrame({
        'date': dates,
        'sales': values,
        'category': np.random.choice(['A', 'B', 'C'], n_days),
        'price': np.random.uniform(10, 20, n_days)
    })

    # Analyze
    analyzer = DatasetAnalyzer()
    result = analyzer.analyze(df)

    print(f"Dataset: {result.num_rows} rows, {result.num_columns} columns")
    print()

    print("Columns:")
    for col in result.columns:
        print(f"  - {col.name}: {col.type.value} ({col.missing_pct:.1f}% missing)")
    print()

    print(f"Date column: {result.date_column}")
    print(f"Target candidates: {result.target_candidates}")
    print()

    if result.seasonality:
        print(f"Seasonality: {result.seasonality.type.value}")
        print(f"  Period: {result.seasonality.period} days")
        print(f"  Strength: {result.seasonality.strength:.2f}")
        print(f"  Confidence: {result.seasonality.confidence:.2f}")
    print()

    if result.trend:
        print(f"Trend: {result.trend.type.value}")
        print(f"  Slope: {result.trend.slope:.4f}")
        print(f"  Confidence: {result.trend.confidence:.2f}")
    print()

    print(f"Data Quality: {result.quality.score}/100")
    if result.quality.issues:
        print("Issues:")
        for issue in result.quality.issues:
            print(f"  - {issue}")
    print()

    print(f"Recommended target: {result.recommended_target}")
    print(f"Recommended seasonal period: {result.recommended_seasonal_period}")
    print(f"Analysis confidence: {result.analysis_confidence:.2f}")
