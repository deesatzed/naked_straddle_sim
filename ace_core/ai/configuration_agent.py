#!/usr/bin/env python3
"""
LLM Configuration Agent

Provides LLM-powered automatic forecasting configuration with:
- OpenAI GPT-4 integration
- Anthropic Claude integration
- Fallback to heuristic configuration
- Confidence-based auto-configuration
- Secure API key handling

Usage:
    agent = ConfigurationAgent(api_key=os.getenv('OPENAI_API_KEY'))
    config = agent.recommend_configuration(analysis_result)

    if config.confidence > 0.7:
        # Auto-proceed with high confidence
        ensemble = create_ensemble_from_config(config)
    else:
        # Request user review
        print(f"Warning: Low confidence ({config.confidence:.2f})")
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
import json
import os


@dataclass
class ForecastConfiguration:
    """Complete forecasting configuration"""
    # Required fields
    target_column: str
    date_column: str
    seasonal_period: int

    # Optional fields
    domain: Optional[str] = None
    adapter_name: Optional[str] = None

    # AR(1) configuration
    ar1_window_size: int = 30
    ar1_historical_window: int = 90
    ar1_stable_threshold: float = 0.7
    ar1_volatile_threshold: float = 0.5

    # Model configuration
    enabled_models: List[str] = field(default_factory=lambda: [
        'naive_persistence', 'seasonal_avg', 'arima_auto'
    ])

    # Data preprocessing
    handle_missing: str = 'forward_fill'
    handle_outliers: str = 'none'

    # Forecast parameters
    forecast_horizon: int = 7

    # Metadata
    confidence: float = 0.0
    rationale: str = ""
    warnings: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    source: str = "heuristic"  # "llm" or "heuristic"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'target_column': self.target_column,
            'date_column': self.date_column,
            'seasonal_period': self.seasonal_period,
            'domain': self.domain,
            'adapter_name': self.adapter_name,
            'ar1_config': {
                'window_size': self.ar1_window_size,
                'historical_window': self.ar1_historical_window,
                'stable_threshold': self.ar1_stable_threshold,
                'volatile_threshold': self.ar1_volatile_threshold
            },
            'models': {
                'enabled_models': self.enabled_models
            },
            'data_preprocessing': {
                'handle_missing': self.handle_missing,
                'handle_outliers': self.handle_outliers
            },
            'forecast_config': {
                'horizon': self.forecast_horizon
            },
            'confidence': self.confidence,
            'rationale': self.rationale,
            'warnings': self.warnings,
            'recommendations': self.recommendations,
            'source': self.source
        }


@dataclass
class ConfigurationRecommendation:
    """Configuration recommendation with metadata"""
    configuration: ForecastConfiguration
    llm_used: bool
    api_provider: Optional[str]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    response_time_ms: int = 0


class ConfigurationAgent:
    """
    LLM-powered forecasting configuration agent.

    Integrates with OpenAI or Anthropic APIs to provide intelligent
    configuration recommendations based on dataset analysis.

    Gracefully degrades to heuristic configuration if LLM unavailable.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_provider: str = "openai",
        model: str = "gpt-4",
        enable_fallback: bool = True,
        cache_responses: bool = True
    ):
        """
        Initialize configuration agent.

        Args:
            api_key: OpenAI or Anthropic API key (reads from env if None)
            api_provider: "openai" or "anthropic"
            model: Model name ("gpt-4", "gpt-4-turbo", "claude-3-5-sonnet-latest")
            enable_fallback: Fall back to heuristic if LLM fails
            cache_responses: Cache LLM responses (NYI)
        """
        self.api_provider = api_provider
        self.model = model
        self.enable_fallback = enable_fallback
        self.cache_responses = cache_responses

        # Get API key from parameter or environment
        if api_key is None:
            if api_provider == "openai":
                api_key = os.getenv('OPENAI_API_KEY')
            elif api_provider == "anthropic":
                api_key = os.getenv('ANTHROPIC_API_KEY')

        self.api_key = api_key

        # Initialize API client if available
        self.client = None
        if self.api_key:
            try:
                if api_provider == "openai":
                    import openai
                    self.client = openai.OpenAI(api_key=self.api_key)
                elif api_provider == "anthropic":
                    import anthropic
                    self.client = anthropic.Anthropic(api_key=self.api_key)
            except ImportError:
                print(f"Warning: {api_provider} library not installed. Falling back to heuristic configuration.")
            except Exception as e:
                print(f"Warning: Could not initialize {api_provider} client: {e}")

    def recommend_configuration(
        self,
        analysis_result: Any,
        user_preferences: Optional[Dict[str, Any]] = None
    ) -> ConfigurationRecommendation:
        """
        Recommend forecasting configuration based on dataset analysis.

        Args:
            analysis_result: AnalysisResult from DatasetAnalyzer
            user_preferences: Optional user configuration preferences

        Returns:
            ConfigurationRecommendation with optimal configuration
        """
        # Try LLM first if available
        if self.client is not None:
            try:
                return self._recommend_with_llm(analysis_result, user_preferences)
            except Exception as e:
                print(f"Warning: LLM recommendation failed: {e}")
                if self.enable_fallback:
                    print("Falling back to heuristic configuration...")
                else:
                    raise

        # Fallback to heuristic configuration
        return self._recommend_heuristic(analysis_result, user_preferences)

    def _recommend_with_llm(
        self,
        analysis_result: Any,
        user_preferences: Optional[Dict[str, Any]] = None
    ) -> ConfigurationRecommendation:
        """Generate configuration using LLM"""
        import time
        from ace_core.ai.prompts import create_analysis_prompt

        # Generate prompt
        prompt_template = create_analysis_prompt(analysis_result)

        start_time = time.time()

        # Call LLM
        if self.api_provider == "openai":
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": prompt_template.system},
                    {"role": "user", "content": prompt_template.user}
                ],
                temperature=0.3,  # Lower temperature for more consistent configs
                response_format={"type": "json_object"}
            )

            response_text = response.choices[0].message.content
            prompt_tokens = response.usage.prompt_tokens
            completion_tokens = response.usage.completion_tokens

        elif self.api_provider == "anthropic":
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2000,
                temperature=0.3,
                system=prompt_template.system,
                messages=[
                    {"role": "user", "content": prompt_template.user}
                ]
            )

            response_text = response.content[0].text
            prompt_tokens = response.usage.input_tokens
            completion_tokens = response.usage.output_tokens

        else:
            raise ValueError(f"Unknown API provider: {self.api_provider}")

        response_time_ms = int((time.time() - start_time) * 1000)

        # Parse JSON response
        config_dict = json.loads(response_text)

        # Create ForecastConfiguration from LLM response
        config = self._parse_llm_response(config_dict, analysis_result)
        config.source = "llm"

        return ConfigurationRecommendation(
            configuration=config,
            llm_used=True,
            api_provider=self.api_provider,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            response_time_ms=response_time_ms
        )

    def _parse_llm_response(
        self,
        config_dict: Dict[str, Any],
        analysis_result: Any
    ) -> ForecastConfiguration:
        """Parse LLM JSON response into ForecastConfiguration"""

        # Extract AR(1) config
        ar1_config = config_dict.get('ar1_config', {})

        # Extract models config
        models_config = config_dict.get('models', {})

        # Extract preprocessing config
        preprocessing = config_dict.get('data_preprocessing', {})

        # Extract forecast config
        forecast_config = config_dict.get('forecast_config', {})

        # Extract adapter config
        adapter_config = config_dict.get('adapter_config', {})

        return ForecastConfiguration(
            target_column=config_dict.get('target_column', analysis_result.recommended_target),
            date_column=config_dict.get('date_column', analysis_result.date_column),
            seasonal_period=config_dict.get('seasonal_period', analysis_result.recommended_seasonal_period or 7),
            domain=config_dict.get('domain'),
            adapter_name=adapter_config.get('adapter_name'),
            ar1_window_size=ar1_config.get('window_size', 30),
            ar1_historical_window=ar1_config.get('historical_window', 90),
            ar1_stable_threshold=ar1_config.get('stable_threshold', 0.7),
            ar1_volatile_threshold=ar1_config.get('volatile_threshold', 0.5),
            enabled_models=models_config.get('enabled_models', ['naive_persistence', 'seasonal_avg', 'arima_auto']),
            handle_missing=preprocessing.get('handle_missing', 'forward_fill'),
            handle_outliers=preprocessing.get('handle_outliers', 'none'),
            forecast_horizon=forecast_config.get('horizon', 7),
            confidence=config_dict.get('confidence', 0.5),
            rationale=config_dict.get('rationale', 'LLM-generated configuration'),
            warnings=config_dict.get('warnings', []),
            recommendations=config_dict.get('recommendations', [])
        )

    def _recommend_heuristic(
        self,
        analysis_result: Any,
        user_preferences: Optional[Dict[str, Any]] = None
    ) -> ConfigurationRecommendation:
        """Generate configuration using heuristic rules (fallback)"""

        # Determine domain from target column name
        target = analysis_result.recommended_target or ""
        domain = None
        adapter_name = None

        if 'census' in target.lower() or 'patient' in target.lower():
            domain = 'hospital'
            adapter_name = 'HospitalAdapter'
        elif 'sales' in target.lower() or 'revenue' in target.lower():
            domain = 'retail'
            adapter_name = 'RetailAdapter'
        elif 'load' in target.lower() or 'power' in target.lower() or 'energy' in target.lower():
            domain = 'energy'
            adapter_name = 'EnergyAdapter'
        else:
            domain = 'custom'
            adapter_name = 'RetailAdapter'  # Default fallback

        # Determine seasonal period
        if analysis_result.seasonality and analysis_result.seasonality.confidence > 0.5:
            seasonal_period = analysis_result.seasonality.period
        else:
            seasonal_period = 7  # Default to weekly

        # Determine confidence based on data quality and pattern strength
        base_confidence = analysis_result.quality.score / 100

        if analysis_result.seasonality and analysis_result.seasonality.confidence > 0.7:
            base_confidence += 0.1
        if analysis_result.trend and analysis_result.trend.confidence > 0.7:
            base_confidence += 0.1

        confidence = min(1.0, base_confidence)

        # Generate warnings and recommendations
        warnings = list(analysis_result.quality.issues)
        recommendations = []

        if analysis_result.num_rows < 90:
            recommendations.append("Collect more historical data (90+ days recommended for robust forecasting)")

        if not analysis_result.seasonality or analysis_result.seasonality.confidence < 0.5:
            recommendations.append("Weak seasonal pattern detected - consider domain expert review")

        # Build configuration
        config = ForecastConfiguration(
            target_column=analysis_result.recommended_target or analysis_result.target_candidates[0],
            date_column=analysis_result.date_column or "date",
            seasonal_period=seasonal_period,
            domain=domain,
            adapter_name=adapter_name,
            confidence=confidence,
            rationale=(
                f"Heuristic configuration based on detected {domain} domain, "
                f"{'weekly' if seasonal_period == 7 else str(seasonal_period) + '-period'} seasonality, "
                f"and {analysis_result.trend.type.value if analysis_result.trend else 'unknown'} trend."
            ),
            warnings=warnings,
            recommendations=recommendations,
            source="heuristic"
        )

        return ConfigurationRecommendation(
            configuration=config,
            llm_used=False,
            api_provider=None
        )


if __name__ == '__main__':  # pragma: no cover
    """Demo of configuration agent"""

    print("LLM Configuration Agent - Demo")
    print("="*70)
    print()

    # Create mock analysis result
    from ace_core.analysis.dataset_analyzer import DatasetAnalyzer
    import pandas as pd
    import numpy as np

    # Create synthetic data
    np.random.seed(42)
    n_days = 200
    dates = pd.date_range('2024-01-01', periods=n_days, freq='D')
    trend = np.linspace(100, 150, n_days)
    weekly = 20 * np.sin(2 * np.pi * np.arange(n_days) / 7)
    noise = np.random.normal(0, 5, n_days)
    values = trend + weekly + noise

    df = pd.DataFrame({
        'date': dates,
        'sales': values
    })

    # Analyze
    analyzer = DatasetAnalyzer()
    result = analyzer.analyze(df)

    print(f"Dataset analyzed: {result.num_rows} rows, target={result.recommended_target}")
    print()

    # Test heuristic configuration (no API key)
    print("Testing Heuristic Configuration (fallback):")
    print("-" * 70)

    agent = ConfigurationAgent(api_key=None)  # No API key = heuristic only
    recommendation = agent.recommend_configuration(result)

    print(f"LLM Used: {recommendation.llm_used}")
    print(f"Source: {recommendation.configuration.source}")
    print(f"Confidence: {recommendation.configuration.confidence:.2f}")
    print(f"Domain: {recommendation.configuration.domain}")
    print(f"Adapter: {recommendation.configuration.adapter_name}")
    print(f"Seasonal Period: {recommendation.configuration.seasonal_period}")
    print(f"Rationale: {recommendation.configuration.rationale}")
    print()

    # Test LLM configuration (if API key available)
    openai_key = os.getenv('OPENAI_API_KEY')
    if openai_key:
        print("Testing OpenAI Configuration:")
        print("-" * 70)

        try:
            llm_agent = ConfigurationAgent(api_key=openai_key, api_provider="openai", model="gpt-4")
            llm_recommendation = llm_agent.recommend_configuration(result)

            print(f"LLM Used: {llm_recommendation.llm_used}")
            print(f"API Provider: {llm_recommendation.api_provider}")
            print(f"Response Time: {llm_recommendation.response_time_ms}ms")
            print(f"Tokens: {llm_recommendation.prompt_tokens} prompt + {llm_recommendation.completion_tokens} completion")
            print(f"Confidence: {llm_recommendation.configuration.confidence:.2f}")
            print(f"Rationale: {llm_recommendation.configuration.rationale[:200]}...")
        except Exception as e:
            print(f"LLM test skipped: {e}")
    else:
        print("Skipping LLM test (no OPENAI_API_KEY in environment)")

    print()
    print("="*70)
    print("Configuration agent ready!")
