"""
AI Configuration

LLM-powered automatic forecasting configuration:
- Dataset analysis interpretation
- Forecasting strategy recommendations
- Model selection and parameter tuning
- Confidence-based auto-configuration
"""

from ace_core.ai.configuration_agent import (
    ConfigurationAgent,
    ForecastConfiguration,
    ConfigurationRecommendation
)
from ace_core.ai.prompts import (
    PromptTemplate,
    create_analysis_prompt,
    create_configuration_prompt
)

__all__ = [
    'ConfigurationAgent',
    'ForecastConfiguration',
    'ConfigurationRecommendation',
    'PromptTemplate',
    'create_analysis_prompt',
    'create_configuration_prompt'
]
