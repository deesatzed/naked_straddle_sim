#!/usr/bin/env python3
"""
Universal Forecasting Metrics

Calculate accuracy metrics for any forecasting problem.
Domain-agnostic - works for retail, finance, energy, healthcare, any time series.

Metrics included:
- MAE (Mean Absolute Error)
- MAPE (Mean Absolute Percentage Error)
- RMSE (Root Mean Squared Error)
- sMAPE (Symmetric Mean Absolute Percentage Error)
- MASE (Mean Absolute Scaled Error)
"""

import numpy as np
from typing import Dict, Optional


def calculate_metrics(
    predictions: np.ndarray,
    actual: np.ndarray,
    naive_forecast: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Calculate forecast accuracy metrics.

    Args:
        predictions: Forecast values
        actual: Actual observed values
        naive_forecast: Naive persistence forecast (for MASE calculation)

    Returns:
        Dict with metrics: mae, mape, rmse, smape, mase (if naive_forecast provided)
    """
    # Remove any NaN values
    mask = ~(np.isnan(predictions) | np.isnan(actual))
    pred = predictions[mask]
    act = actual[mask]

    if len(pred) == 0:
        return {
            'mae': np.inf,
            'mape': np.inf,
            'rmse': np.inf,
            'smape': np.inf,
            'mase': np.inf
        }

    # Mean Absolute Error
    mae = float(np.mean(np.abs(pred - act)))

    # Mean Absolute Percentage Error
    # Avoid division by zero
    mape = float(np.mean(np.abs((act - pred) / np.where(act != 0, act, 1))) * 100)

    # Root Mean Squared Error
    rmse = float(np.sqrt(np.mean((pred - act) ** 2)))

    # Symmetric Mean Absolute Percentage Error
    # More robust than MAPE (symmetric, bounded)
    smape = float(np.mean(2.0 * np.abs(pred - act) / (np.abs(pred) + np.abs(act))) * 100)

    metrics = {
        'mae': mae,
        'mape': mape,
        'rmse': rmse,
        'smape': smape
    }

    # MASE (Mean Absolute Scaled Error) - requires naive forecast
    if naive_forecast is not None:
        naive_mask = ~(np.isnan(naive_forecast) | np.isnan(actual))
        naive_pred = naive_forecast[naive_mask]
        naive_act = actual[naive_mask]

        if len(naive_pred) > 0:
            naive_mae = np.mean(np.abs(naive_act - naive_pred))
            if naive_mae > 0:
                mase = float(mae / naive_mae)
                metrics['mase'] = mase
            else:
                metrics['mase'] = np.inf
        else:
            metrics['mase'] = np.inf
    else:
        metrics['mase'] = np.inf

    return metrics


def calculate_mase(
    predictions: np.ndarray,
    actual: np.ndarray,
    train_data: np.ndarray,
    seasonality: int = 1
) -> float:
    """
    Calculate MASE (Mean Absolute Scaled Error).

    MASE is scale-free and well-behaved (no division by zero issues like MAPE).
    Recommended as primary metric for forecasting competitions (M4, M5).

    Args:
        predictions: Forecast values
        actual: Actual observed values
        train_data: Training data (for calculating naive forecast MAE)
        seasonality: Seasonal period (1 for non-seasonal, 7 for weekly, etc.)

    Returns:
        MASE value (lower is better, <1 means better than naive)
    """
    # Calculate MAE of predictions
    mae_forecast = np.mean(np.abs(actual - predictions))

    # Calculate MAE of naive forecast on training data
    # Naive forecast: tomorrow = today (or same day last week for seasonal)
    if seasonality == 1:
        # Non-seasonal naive: tomorrow = today
        naive_errors = np.abs(np.diff(train_data))
    else:
        # Seasonal naive: tomorrow = same day last period
        naive_errors = np.abs(train_data[seasonality:] - train_data[:-seasonality])

    mae_naive = np.mean(naive_errors)

    if mae_naive == 0:
        return np.inf  # Perfect naive forecast (constant series)

    mase = mae_forecast / mae_naive
    return float(mase)


def print_metrics(metrics: Dict[str, float], model_name: str = "Model"):
    """Print formatted metrics"""
    print(f"{model_name} Performance:")
    if 'mase' in metrics and np.isfinite(metrics['mase']):
        print(f"  MASE:  {metrics['mase']:.3f} (primary metric)")
    if 'smape' in metrics and np.isfinite(metrics['smape']):
        print(f"  sMAPE: {metrics['smape']:.2f}%")
    if 'mae' in metrics and np.isfinite(metrics['mae']):
        print(f"  MAE:   {metrics['mae']:.2f}")
    if 'mape' in metrics and np.isfinite(metrics['mape']):
        print(f"  MAPE:  {metrics['mape']:.2f}%")
    if 'rmse' in metrics and np.isfinite(metrics['rmse']):
        print(f"  RMSE:  {metrics['rmse']:.2f}")


if __name__ == '__main__':  # pragma: no cover
    """Demonstration of universal metrics"""

    print("Universal Forecasting Metrics Demo")
    print("="*70)
    print()

    # Example data (could be from any domain: retail sales, energy load, etc.)
    actual = np.array([100, 105, 103, 108, 110, 107, 112, 115])
    predictions = np.array([98, 106, 104, 107, 111, 108, 111, 116])
    naive = np.array([100, 100, 105, 103, 108, 110, 107, 112])  # Naive persistence

    print("Example Forecast Evaluation:")
    print(f"  Actual:      {actual}")
    print(f"  Predictions: {predictions}")
    print(f"  Naive:       {naive}")
    print()

    # Calculate metrics
    metrics = calculate_metrics(predictions, actual, naive)

    print_metrics(metrics, "Universal Forecaster")
    print()

    print("="*70)
    print("METRIC INTERPRETATION:")
    print("="*70)
    print()
    print("MASE (Mean Absolute Scaled Error):")
    print("  - Scale-free, works across domains")
    print("  - < 1.0 = Better than naive persistence")
    print("  - Recommended as primary metric (M4/M5 competitions)")
    print()
    print("sMAPE (Symmetric Mean Absolute Percentage Error):")
    print("  - More robust than MAPE")
    print("  - Symmetric (treats over/under-prediction equally)")
    print("  - Bounded 0-200%")
    print()
    print("MAE (Mean Absolute Error):")
    print("  - Easy to interpret (same units as target)")
    print("  - Not scale-free (can't compare across datasets)")
    print()
    print("MAPE (Mean Absolute Percentage Error):")
    print("  - Percentage-based (intuitive)")
    print("  - Problems: undefined at zero, asymmetric, scale-dependent")
    print()
    print("RMSE (Root Mean Squared Error):")
    print("  - Penalizes large errors more heavily")
    print("  - Same units as target")
    print()
