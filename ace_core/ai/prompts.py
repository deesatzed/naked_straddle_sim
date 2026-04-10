#!/usr/bin/env python3
"""
LLM Prompt Templates for Forecasting Configuration

Provides prompt templates for:
- Dataset analysis interpretation
- Forecasting configuration recommendations
- Strategy selection guidance
- Model parameter tuning

Templates designed for both OpenAI GPT-4 and Anthropic Claude.
"""

from typing import Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class PromptTemplate:
    """Structured prompt template with system and user messages"""
    system: str
    user: str

    def format(self, **kwargs) -> Dict[str, str]:
        """Format template with variables"""
        return {
            'system': self.system.format(**kwargs),
            'user': self.user.format(**kwargs)
        }


# System prompt for forecasting configuration
SYSTEM_PROMPT = """You are an expert forecasting consultant specializing in time series analysis and ACE (Adaptive Codon Evolution) forecasting systems.

Your role is to analyze dataset characteristics and recommend optimal forecasting configurations. You have deep expertise in:
- Seasonal pattern identification (daily, weekly, monthly, yearly)
- Trend analysis (increasing, decreasing, stationary)
- Domain-specific forecasting patterns (retail, healthcare, energy, finance)
- AR(1) autocorrelation regime detection
- Ensemble forecasting strategies
- Data quality assessment

When providing recommendations:
1. Be specific and actionable
2. Explain your reasoning clearly
3. Consider both statistical patterns AND domain knowledge
4. Recommend conservative defaults when uncertain
5. Highlight data quality issues that could impact accuracy
6. Provide confidence scores (0-1) for your recommendations

Respond ONLY with valid JSON following the provided schema. Do not include any text outside the JSON structure."""


def create_analysis_prompt(analysis_result: Any) -> PromptTemplate:
    """
    Create prompt for dataset analysis interpretation.

    Args:
        analysis_result: AnalysisResult from DatasetAnalyzer

    Returns:
        PromptTemplate for LLM
    """

    # Extract key information from analysis result
    num_rows = analysis_result.num_rows
    num_columns = analysis_result.num_columns
    date_column = analysis_result.date_column or "NOT DETECTED"
    target_column = analysis_result.recommended_target or "NOT DETECTED"
    target_candidates = analysis_result.target_candidates or []

    # Seasonality info
    if analysis_result.seasonality:
        seasonality_type = analysis_result.seasonality.type.value
        seasonality_period = analysis_result.seasonality.period
        seasonality_strength = analysis_result.seasonality.strength
        seasonality_confidence = analysis_result.seasonality.confidence
    else:
        seasonality_type = "none"
        seasonality_period = 0
        seasonality_strength = 0.0
        seasonality_confidence = 0.0

    # Trend info
    if analysis_result.trend:
        trend_type = analysis_result.trend.type.value
        trend_slope = analysis_result.trend.slope
        trend_confidence = analysis_result.trend.confidence
    else:
        trend_type = "unknown"
        trend_slope = 0.0
        trend_confidence = 0.0

    # Data quality
    quality_score = analysis_result.quality.score
    quality_issues = analysis_result.quality.issues or []

    # Columns info
    columns_summary = []
    for col in analysis_result.columns:
        columns_summary.append({
            'name': col.name,
            'type': col.type.value,
            'missing_pct': round(col.missing_pct, 2),
            'unique_count': col.unique_count,
            'is_target_candidate': col.is_target_candidate
        })

    user_prompt = f"""Analyze this time series dataset and recommend optimal forecasting configuration.

DATASET SUMMARY:
- Rows: {num_rows}
- Columns: {num_columns}
- Date Column: {date_column}
- Recommended Target: {target_column}
- All Target Candidates: {', '.join(target_candidates) if target_candidates else 'None'}

COLUMNS:
{chr(10).join([f"  - {col['name']}: {col['type']} ({col['missing_pct']}% missing, {col['unique_count']} unique)" for col in columns_summary])}

DETECTED PATTERNS:
- Seasonality: {seasonality_type} (period={seasonality_period}, strength={seasonality_strength:.2f}, confidence={seasonality_confidence:.2f})
- Trend: {trend_type} (slope={trend_slope:.4f}, confidence={trend_confidence:.2f})

DATA QUALITY:
- Overall Score: {quality_score}/100
- Issues: {', '.join(quality_issues) if quality_issues else 'None detected'}

Based on this analysis, provide forecasting configuration recommendations in JSON format following this schema:

{{
  "target_column": "string (column to forecast)",
  "date_column": "string (date/timestamp column)",
  "seasonal_period": "integer (primary seasonal period)",
  "domain": "string (hospital|retail|energy|finance|weather|custom)",
  "adapter_config": {{
    "adapter_name": "string (HospitalAdapter|RetailAdapter|etc.)"
  }},
  "ar1_config": {{
    "window_size": "integer (30 recommended)",
    "historical_window": "integer (90 recommended)",
    "stable_threshold": "float (0.7 default)",
    "volatile_threshold": "float (0.5 default)"
  }},
  "models": {{
    "enabled_models": ["naive_persistence", "seasonal_avg", "arima_auto"]
  }},
  "data_preprocessing": {{
    "handle_missing": "forward_fill|interpolate|drop|none",
    "handle_outliers": "clip|remove|none"
  }},
  "forecast_config": {{
    "horizon": "integer (7 default)"
  }},
  "confidence": "float (0-1, your confidence in this configuration)",
  "rationale": "string (explain your configuration choices)",
  "warnings": ["array of data quality warnings"],
  "recommendations": ["array of recommendations for improving accuracy"]
}}

Provide ONLY the JSON response, no additional text."""

    return PromptTemplate(
        system=SYSTEM_PROMPT,
        user=user_prompt
    )


def create_configuration_prompt(
    analysis_result: Any,
    user_preferences: Optional[Dict[str, Any]] = None
) -> PromptTemplate:
    """
    Create prompt with user preferences for configuration refinement.

    Args:
        analysis_result: AnalysisResult from DatasetAnalyzer
        user_preferences: Optional dict with user's configuration preferences

    Returns:
        PromptTemplate for LLM
    """
    # Base prompt
    base_template = create_analysis_prompt(analysis_result)

    if user_preferences:
        # Add user preferences to prompt
        prefs_text = "\n\nUSER PREFERENCES:"
        for key, value in user_preferences.items():
            prefs_text += f"\n  - {key}: {value}"

        base_template.user += prefs_text
        base_template.user += "\n\nPlease incorporate these preferences into your recommendations while ensuring forecasting quality."

    return base_template


# Fallback prompt for simple cases
SIMPLE_CONFIG_PROMPT = PromptTemplate(
    system=SYSTEM_PROMPT,
    user="""Recommend forecasting configuration for this dataset:

TARGET: {target_column}
DATE: {date_column}
ROWS: {num_rows}
SEASONALITY: {seasonality_type} (period={seasonal_period})
TREND: {trend_type}

Provide JSON configuration following the schema."""
)


if __name__ == '__main__':  # pragma: no cover
    """Demo of prompt generation"""

    print("LLM Prompt Templates - Demo")
    print("="*70)
    print()

    # Create mock analysis result
    from ace_core.analysis.dataset_analyzer import (
        AnalysisResult, ColumnInfo, SeasonalityInfo, TrendInfo,
        DataQualityScore, ColumnType, SeasonalityType, TrendType
    )

    # Mock columns
    columns = [
        ColumnInfo(
            name='date',
            type=ColumnType.DATE,
            missing_count=0,
            missing_pct=0.0,
            unique_count=200,
            is_target_candidate=False,
            sample_values=['2024-01-01', '2024-01-02', '2024-01-03']
        ),
        ColumnInfo(
            name='sales',
            type=ColumnType.NUMERIC,
            missing_count=0,
            missing_pct=0.0,
            unique_count=198,
            is_target_candidate=True,
            sample_values=[1050.2, 1123.5, 998.7]
        )
    ]

    # Mock seasonality
    seasonality = SeasonalityInfo(
        type=SeasonalityType.WEEKLY,
        period=7,
        strength=0.85,
        confidence=0.92
    )

    # Mock trend
    trend = TrendInfo(
        type=TrendType.INCREASING,
        slope=0.45,
        tau=0.78,
        p_value=0.001,
        confidence=0.95
    )

    # Mock quality
    quality = DataQualityScore(
        score=95,
        missing_data_score=100,
        consistency_score=95,
        length_score=100,
        forecast_suitability=100,
        issues=['Limited historical data (200 days)']
    )

    # Create analysis result
    result = AnalysisResult(
        columns=columns,
        date_column='date',
        target_candidates=['sales'],
        seasonality=seasonality,
        trend=trend,
        quality=quality,
        recommended_seasonal_period=7,
        recommended_target='sales',
        num_rows=200,
        num_columns=2,
        analysis_confidence=0.88
    )

    # Generate prompt
    prompt = create_analysis_prompt(result)

    print("SYSTEM PROMPT:")
    print("-" * 70)
    print(prompt.system[:500] + "...\n")

    print("USER PROMPT:")
    print("-" * 70)
    print(prompt.user)
    print()

    print("="*70)
    print("Prompt generated successfully!")
    print("Ready for LLM API integration.")
