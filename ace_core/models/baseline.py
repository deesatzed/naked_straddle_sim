#!/usr/bin/env python3
"""
Universal Baseline Forecasting Models

Industry-standard forecasting approaches that work across any domain:
- Naive Persistence (tomorrow = today)
- Seasonal Average (e.g., next Monday = average of recent Mondays)
- ARIMA (Auto-Regressive Integrated Moving Average)

Domain-agnostic - works for retail sales, energy load, financial metrics,
healthcare census, or any time series forecasting problem.

These are competitive baselines that more complex models must beat.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')


@dataclass
class ForecastResult:
    """Results from a forecasting model"""
    model_name: str
    predictions: np.ndarray
    actual: np.ndarray
    mae: float
    mape: float
    rmse: float
    training_time: float  # seconds


class NaivePersistence:
    """
    Simplest baseline: tomorrow = today

    Surprisingly effective for stable regimes (high autocorrelation).
    This is the minimum performance threshold - any model should beat this.

    Domain-agnostic: Works for any time series with persistence.
    """

    def __init__(self):
        self.name = "Naive Persistence"
        self.last_value = None

    def fit(self, train_data: np.ndarray):
        """Store last value from training data"""
        self.last_value = train_data[-1]

    def predict(self, n_steps: int = 1) -> np.ndarray:
        """Predict n steps ahead (all same as last value)"""
        return np.full(n_steps, self.last_value)

    def forecast_one_step(self, current_value: float) -> float:
        """One-step ahead forecast"""
        return current_value


class SeasonalAverage:
    """
    Seasonal naive: Next occurrence = average of recent occurrences

    Examples:
    - Weekly pattern: Next Monday = average of last N Mondays
    - Monthly pattern: Next January = average of last N Januaries
    - Hourly pattern: Next 9am = average of recent 9am hours

    Captures seasonality common across many domains:
    - Retail: Weekly sales patterns (weekends vs weekdays)
    - Energy: Daily load patterns (peak hours vs off-peak)
    - Finance: Day-of-month patterns (paydays, month-end)
    - Healthcare: Day-of-week admission patterns

    Domain-agnostic: Works for any seasonal time series.
    """

    def __init__(self, n_periods: int = 4, period_length: int = 7):
        """
        Args:
            n_periods: Number of recent periods to average (e.g., last 4 weeks)
            period_length: Length of seasonal period (e.g., 7 for weekly, 24 for daily-hourly)
        """
        self.name = f"Seasonal Average (period={period_length})"
        self.n_periods = n_periods
        self.period_length = period_length
        self.seasonal_averages = {}

    def fit(self, train_data: np.ndarray, start_date: Optional[pd.Timestamp] = None):
        """
        Calculate average for each position in the seasonal cycle.

        Args:
            train_data: Training time series values
            start_date: Start date (optional, used to align with calendar if provided)
        """
        # If start_date provided, create DataFrame for easier seasonal indexing
        if start_date is not None:
            df = pd.DataFrame({
                'value': train_data,
                'date': pd.date_range(start=start_date, periods=len(train_data), freq='D')
            })

            # For daily data with weekly seasonality, use day of week
            if self.period_length == 7:
                df['seasonal_index'] = df['date'].dt.dayofweek
            # For monthly data, use day of month
            elif self.period_length == 30 or self.period_length == 31:
                df['seasonal_index'] = df['date'].dt.day
            # Generic: use modulo
            else:
                df['seasonal_index'] = np.arange(len(df)) % self.period_length

            # Calculate average for each seasonal index
            for idx in range(self.period_length):
                idx_data = df[df['seasonal_index'] == idx]['value'].values
                # Use last n_periods worth
                recent_data = idx_data[-self.n_periods:] if len(idx_data) > self.n_periods else idx_data
                self.seasonal_averages[idx] = np.mean(recent_data) if len(recent_data) > 0 else train_data[-1]

            self.last_date = df['date'].iloc[-1]
        else:
            # Without dates, use simple modulo indexing
            for idx in range(self.period_length):
                # Get all values at this seasonal index
                idx_values = train_data[idx::self.period_length]
                # Use last n_periods
                recent_values = idx_values[-self.n_periods:] if len(idx_values) > self.n_periods else idx_values
                self.seasonal_averages[idx] = np.mean(recent_values) if len(recent_values) > 0 else train_data[-1]

            self.last_index = len(train_data) - 1

    def predict(self, n_steps: int = 1) -> np.ndarray:
        """Predict n steps ahead using seasonal averages"""
        predictions = []

        if hasattr(self, 'last_date'):
            # Use date-based prediction
            current_date = self.last_date
            for _ in range(n_steps):
                current_date += pd.Timedelta(days=1)

                if self.period_length == 7:
                    seasonal_idx = current_date.dayofweek
                elif self.period_length == 30 or self.period_length == 31:
                    seasonal_idx = current_date.day
                else:
                    # Fallback to modulo
                    days_since_start = (current_date - self.last_date).days
                    seasonal_idx = days_since_start % self.period_length

                predictions.append(self.seasonal_averages.get(seasonal_idx, self.seasonal_averages[0]))
        else:
            # Use index-based prediction
            for i in range(n_steps):
                seasonal_idx = (self.last_index + 1 + i) % self.period_length
                predictions.append(self.seasonal_averages.get(seasonal_idx, list(self.seasonal_averages.values())[0]))

        return np.array(predictions)


# Alias for common use case
DayOfWeekAverage = lambda: SeasonalAverage(n_periods=4, period_length=7)


class ARIMAModel:
    """
    ARIMA (Auto-Regressive Integrated Moving Average)

    Industry standard for time series forecasting.
    Assumes stationarity (or achieves it through differencing).

    ARIMA(p,d,q):
    - p: Auto-regressive order (use past p values)
    - d: Differencing order (make series stationary)
    - q: Moving average order (use past q forecast errors)

    Common configurations:
    - ARIMA(1,0,0): Simple AR(1) - tomorrow depends on today
    - ARIMA(7,1,1): Weekly pattern with differencing (good for many domains)
    - ARIMA(0,1,1): Simple exponential smoothing

    Domain-agnostic: Works for any time series, though performance varies.

    Requires: statsmodels library (pip install statsmodels)
    """

    def __init__(self, order: Tuple[int, int, int] = (7, 1, 1)):
        """
        Args:
            order: ARIMA(p,d,q) order tuple
        """
        self.name = f"ARIMA{order}"
        self.order = order
        self.model = None
        self.model_fit = None

    def fit(self, train_data: np.ndarray):
        """Fit ARIMA model to training data"""
        try:
            from statsmodels.tsa.arima.model import ARIMA

            self.model = ARIMA(train_data, order=self.order)
            self.model_fit = self.model.fit()

        except ImportError:
            print("WARNING: statsmodels not installed. ARIMA model unavailable.")
            print("Install with: pip install statsmodels")
            self.model_fit = None
        except Exception as e:
            print(f"WARNING: ARIMA fit failed: {e}")
            print("This can happen with insufficient data or inappropriate order.")
            self.model_fit = None

    def predict(self, n_steps: int = 1) -> np.ndarray:
        """Predict n steps ahead"""
        if self.model_fit is None:
            # Fallback to zeros if ARIMA failed
            return np.full(n_steps, 0.0)

        try:
            forecast = self.model_fit.forecast(steps=n_steps)
            return np.array(forecast)
        except Exception as e:
            print(f"WARNING: ARIMA prediction failed: {e}")
            return np.full(n_steps, 0.0)


if __name__ == '__main__':  # pragma: no cover
    """Demonstration with universal synthetic data"""

    print("Universal Baseline Models - Demonstration")
    print("="*70)
    print()

    # Create synthetic time series with weekly pattern (could be from any domain)
    np.random.seed(42)
    n_days = 100
    trend = np.linspace(100, 120, n_days)  # Upward trend
    weekly_pattern = 10 * np.sin(2 * np.pi * np.arange(n_days) / 7)  # Weekly seasonality
    noise = np.random.normal(0, 2, n_days)
    time_series = trend + weekly_pattern + noise

    print(f"Generated synthetic time series: {n_days} observations")
    print(f"  Mean: {time_series.mean():.2f}")
    print(f"  Std:  {time_series.std():.2f}")
    print(f"  Min:  {time_series.min():.2f}")
    print(f"  Max:  {time_series.max():.2f}")
    print()

    # Train/test split
    train_size = 80
    train_data = time_series[:train_size]
    test_data = time_series[train_size:]

    print(f"Train: {len(train_data)} observations")
    print(f"Test:  {len(test_data)} observations")
    print()

    # 1. Naive Persistence
    print("="*70)
    print("1. NAIVE PERSISTENCE BASELINE")
    print("="*70)

    naive = NaivePersistence()
    naive.fit(train_data)

    # Predict for each day in test set
    naive_preds = []
    for i in range(len(test_data)):
        if i == 0:
            pred = naive.predict(1)[0]
        else:
            pred = test_data[i-1]  # Use actual previous value
        naive_preds.append(pred)

    naive_preds = np.array(naive_preds)

    from ace_core.metrics import calculate_metrics
    metrics = calculate_metrics(naive_preds, test_data)
    print(f"  MAE:  {metrics['mae']:.2f}")
    print(f"  MAPE: {metrics['mape']:.2f}%")
    print(f"  RMSE: {metrics['rmse']:.2f}")
    print()

    # 2. Seasonal Average (weekly)
    print("="*70)
    print("2. SEASONAL AVERAGE (WEEKLY)")
    print("="*70)

    seasonal = SeasonalAverage(n_periods=4, period_length=7)
    seasonal.fit(train_data)
    seasonal_preds = seasonal.predict(len(test_data))

    metrics = calculate_metrics(seasonal_preds, test_data)
    print(f"  MAE:  {metrics['mae']:.2f}")
    print(f"  MAPE: {metrics['mape']:.2f}%")
    print(f"  RMSE: {metrics['rmse']:.2f}")
    print()

    # 3. ARIMA
    print("="*70)
    print("3. ARIMA(7,1,1)")
    print("="*70)

    arima = ARIMAModel(order=(7, 1, 1))
    arima.fit(train_data)

    if arima.model_fit is not None:
        arima_preds = arima.predict(len(test_data))
        metrics = calculate_metrics(arima_preds, test_data)
        print(f"  MAE:  {metrics['mae']:.2f}")
        print(f"  MAPE: {metrics['mape']:.2f}%")
        print(f"  RMSE: {metrics['rmse']:.2f}")
    else:
        print("  ARIMA model not available (statsmodels not installed)")

    print()

    # Summary
    print("="*70)
    print("SUMMARY:")
    print("="*70)
    print()
    print("These baseline models work across ANY forecasting domain:")
    print("  - Retail sales forecasting")
    print("  - Energy load forecasting")
    print("  - Financial metrics forecasting")
    print("  - Healthcare demand forecasting")
    print("  - Supply chain forecasting")
    print("  - Any time series with patterns")
    print()
    print("Lower MAPE = better performance")
    print("Any advanced model (XGBoost, LSTM, etc.) should beat these baselines.")
    print()
