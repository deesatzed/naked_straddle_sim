#!/usr/bin/env python3
"""
ACE Forecaster CLI Implementation

Interactive command-line interface for dataset analysis, configuration, and forecasting.
"""

import click
import json
import yaml
from pathlib import Path
from typing import Optional, Dict, Any
import sys

try:
    import pandas as pd
    import numpy as np
except ImportError:
    print("Error: Required dependencies not found. Please install with: pip install -e .[full]")
    sys.exit(1)

from ace_core.analysis.dataset_analyzer import DatasetAnalyzer
from ace_core.ai.configuration_agent import ConfigurationAgent
from ace_core.automation import ZeroConfigForecaster


@click.group()
@click.version_option(version='0.2.0', prog_name='ace-forecast')
def cli():
    """
    ACE Forecaster - Universal Time Series Forecasting with AI Configuration

    Analyze datasets, configure forecasting parameters, and run predictions
    with zero-config or interactive mode.

    Quick start:
        1. ace-forecast init your-data.csv
        2. ace-forecast configure (optional - adjust recommendations)
        3. ace-forecast run
    """
    pass


@cli.command()
@click.argument('dataset', type=click.Path(exists=True))
@click.option('--output', '-o', type=click.Path(), default='forecast_config.yaml',
              help='Output configuration file (YAML or JSON)')
@click.option('--use-llm/--no-llm', default=False,
              help='Use LLM for configuration (requires API key)')
@click.option('--api-provider', type=click.Choice(['openai', 'anthropic']),
              default='openai', help='LLM API provider')
@click.option('--model', type=str, default=None,
              help='LLM model (e.g., gpt-4, claude-3-5-sonnet-latest)')
def init(dataset: str, output: str, use_llm: bool, api_provider: str, model: Optional[str]):
    """
    Analyze dataset and generate initial configuration.

    DATASET: Path to CSV, Excel, or Parquet file with time series data

    Examples:
        ace-forecast init hospital_census.csv
        ace-forecast init sales.csv --use-llm --api-provider openai
        ace-forecast init energy.csv -o energy_config.json
    """
    click.echo("=" * 70)
    click.echo("ACE Forecaster - Dataset Analysis and Configuration")
    click.echo("=" * 70)
    click.echo()

    # Load dataset
    click.echo(f"Loading dataset: {dataset}")
    try:
        df = _load_dataset(dataset)
        click.echo(f"✓ Loaded {len(df)} rows, {len(df.columns)} columns")
    except Exception as e:
        click.echo(f"✗ Error loading dataset: {e}", err=True)
        sys.exit(1)

    click.echo()

    # Analyze dataset
    click.echo("Analyzing dataset characteristics...")
    click.echo("  - Detecting column types")
    click.echo("  - Identifying date and target columns")
    click.echo("  - Analyzing seasonality (FFT)")
    click.echo("  - Detecting trends (Mann-Kendall)")
    click.echo("  - Assessing data quality")
    click.echo()

    try:
        analyzer = DatasetAnalyzer()
        analysis = analyzer.analyze(df)
        click.echo(f"✓ Analysis complete (confidence: {analysis.analysis_confidence:.2%})")
    except Exception as e:
        click.echo(f"✗ Analysis failed: {e}", err=True)
        sys.exit(1)

    click.echo()

    # Display analysis summary
    _display_analysis_summary(analysis)

    click.echo()

    # Generate configuration
    click.echo("Generating forecasting configuration...")

    try:
        if use_llm:
            click.echo(f"  Using {api_provider.upper()} LLM for recommendations...")

            # Get API key from environment
            import os
            if api_provider == 'openai':
                api_key = os.getenv('OPENAI_API_KEY')
                default_model = 'gpt-4'
            else:
                api_key = os.getenv('ANTHROPIC_API_KEY')
                default_model = 'claude-3-5-sonnet-latest'

            if not api_key:
                click.echo(f"  ⚠️  No {api_provider.upper()}_API_KEY found in environment", fg='yellow')
                click.echo("  Falling back to heuristic configuration...")
                use_llm = False
            else:
                agent = ConfigurationAgent(
                    api_key=api_key,
                    api_provider=api_provider,
                    model=model or default_model
                )

        if not use_llm:
            click.echo("  Using heuristic configuration (fast, no API key needed)")
            agent = ConfigurationAgent(api_key=None)

        recommendation = agent.recommend_configuration(analysis)
        config = recommendation.configuration

        if recommendation.llm_used:
            click.echo(f"✓ LLM configuration complete ({recommendation.response_time_ms}ms)")
            click.echo(f"  Provider: {recommendation.api_provider}")
            click.echo(f"  Tokens: {recommendation.prompt_tokens} prompt + {recommendation.completion_tokens} completion")
        else:
            click.echo(f"✓ Heuristic configuration complete")

    except Exception as e:
        click.echo(f"✗ Configuration failed: {e}", err=True)
        sys.exit(1)

    click.echo()

    # Display configuration summary
    _display_configuration_summary(config)

    # Save configuration
    click.echo()
    click.echo(f"Saving configuration to: {output}")

    try:
        config_dict = config.to_dict()
        config_dict['dataset_path'] = dataset  # Add dataset path for run command

        if output.endswith('.json'):
            with open(output, 'w') as f:
                json.dump(config_dict, f, indent=2)
        else:
            with open(output, 'w') as f:
                yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

        click.echo(f"✓ Configuration saved")
    except Exception as e:
        click.echo(f"✗ Save failed: {e}", err=True)
        sys.exit(1)

    click.echo()
    click.echo("=" * 70)
    click.echo("Next steps:")
    click.echo(f"  1. Review configuration: cat {output}")
    click.echo(f"  2. Adjust if needed:    ace-forecast configure {output}")
    click.echo(f"  3. Run forecast:        ace-forecast run {output}")
    click.echo("=" * 70)


@cli.command()
@click.argument('config_file', type=click.Path(exists=True))
@click.option('--interactive/--no-interactive', default=True,
              help='Interactive mode for adjustments')
def configure(config_file: str, interactive: bool):
    """
    Review and adjust forecasting configuration.

    CONFIG_FILE: Path to existing configuration file (YAML or JSON)

    Examples:
        ace-forecast configure forecast_config.yaml
        ace-forecast configure config.json --no-interactive
    """
    click.echo("=" * 70)
    click.echo("ACE Forecaster - Configuration Review")
    click.echo("=" * 70)
    click.echo()

    # Load configuration
    click.echo(f"Loading configuration: {config_file}")
    try:
        config_dict = _load_config(config_file)
        click.echo(f"✓ Configuration loaded")
    except Exception as e:
        click.echo(f"✗ Load failed: {e}", err=True)
        sys.exit(1)

    click.echo()

    # Display current configuration
    _display_config_dict(config_dict)

    if not interactive:
        click.echo()
        click.echo("Non-interactive mode - configuration displayed only")
        return

    click.echo()
    click.echo("=" * 70)
    click.echo("Interactive Configuration Adjustment")
    click.echo("=" * 70)
    click.echo()

    # Interactive adjustment
    if click.confirm("Do you want to adjust the configuration?", default=False):
        config_dict = _interactive_config_adjustment(config_dict)

        # Save adjusted configuration
        click.echo()
        if click.confirm(f"Save changes to {config_file}?", default=True):
            try:
                if config_file.endswith('.json'):
                    with open(config_file, 'w') as f:
                        json.dump(config_dict, f, indent=2)
                else:
                    with open(config_file, 'w') as f:
                        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

                click.echo(f"✓ Configuration saved to {config_file}")
            except Exception as e:
                click.echo(f"✗ Save failed: {e}", err=True)
    else:
        click.echo("Configuration unchanged")


@cli.command()
@click.argument('config_file', type=click.Path(exists=True))
@click.option('--horizon', '-h', type=int, default=None,
              help='Override forecast horizon (days)')
@click.option('--output', '-o', type=click.Path(), default='forecast_results.json',
              help='Output file for forecast results')
@click.option('--plot/--no-plot', default=False,
              help='Generate forecast plot (requires matplotlib)')
def run(config_file: str, horizon: Optional[int], output: str, plot: bool):
    """
    Execute forecast with current configuration.

    CONFIG_FILE: Path to configuration file (YAML or JSON)

    Examples:
        ace-forecast run forecast_config.yaml
        ace-forecast run config.json --horizon 14 --plot
        ace-forecast run config.yaml -o results.json
    """
    click.echo("=" * 70)
    click.echo("ACE Forecaster - Forecast Execution")
    click.echo("=" * 70)
    click.echo()

    # Load configuration
    click.echo(f"Loading configuration: {config_file}")
    try:
        config_dict = _load_config(config_file)
        click.echo(f"✓ Configuration loaded")
    except Exception as e:
        click.echo(f"✗ Load failed: {e}", err=True)
        sys.exit(1)

    # Override horizon if specified
    if horizon is not None:
        config_dict.setdefault('forecast_config', {})['horizon'] = horizon
        click.echo(f"  Overriding horizon: {horizon} days")

    click.echo()

    # Load dataset
    dataset_path = config_dict.get('dataset_path')
    if not dataset_path:
        click.echo("✗ No dataset_path in configuration", err=True)
        click.echo("  Run 'ace-forecast init' first or add dataset_path to config", err=True)
        sys.exit(1)

    click.echo(f"Loading dataset: {dataset_path}")
    try:
        df = _load_dataset(dataset_path)
        click.echo(f"✓ Loaded {len(df)} rows")
    except Exception as e:
        click.echo(f"✗ Load failed: {e}", err=True)
        sys.exit(1)

    click.echo()

    # Execute forecast
    click.echo("Executing forecast...")
    click.echo("  - Initializing models")
    click.echo("  - Training ensemble")
    click.echo("  - Generating predictions")
    click.echo()

    try:
        results = _execute_forecast(df, config_dict)
        click.echo(f"✓ Forecast complete")
    except Exception as e:
        click.echo(f"✗ Forecast failed: {e}", err=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)

    click.echo()

    # Display results summary
    _display_forecast_results(results)

    # Save results
    click.echo()
    click.echo(f"Saving results to: {output}")
    try:
        with open(output, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        click.echo(f"✓ Results saved")
    except Exception as e:
        click.echo(f"✗ Save failed: {e}", err=True)

    # Plot if requested
    if plot:
        click.echo()
        _plot_forecast(df, results, config_dict)

    click.echo()
    click.echo("=" * 70)
    click.echo("Forecast complete!")
    click.echo(f"  Results: {output}")
    if plot:
        click.echo(f"  Plot: forecast_plot.png")
    click.echo("=" * 70)


@cli.command()
@click.option('--verbose', '-v', is_flag=True, help='Show detailed adapter information')
def adapters(verbose: bool):
    """
    List available domain adapters.

    Examples:
        ace-forecast adapters
        ace-forecast adapters --verbose
    """
    click.echo("=" * 70)
    click.echo("ACE Forecaster - Available Domain Adapters")
    click.echo("=" * 70)
    click.echo()

    # List available adapters
    available_adapters = [
        {
            'name': 'HospitalAdapter',
            'domain': 'Hospital Census Forecasting',
            'target': 'Total_Census',
            'seasonality': 7,
            'description': 'Forecast hospital bed census with healthcare-specific strategies'
        },
        {
            'name': 'RetailAdapter',
            'domain': 'Retail Sales Forecasting',
            'target': 'sales',
            'seasonality': 7,
            'description': 'Forecast retail sales with promotion and trend awareness'
        },
        {
            'name': 'EnergyAdapter',
            'domain': 'Energy Load Forecasting',
            'target': 'load_mw',
            'seasonality': 7,
            'description': 'Forecast electricity load with weather and daylight patterns'
        }
    ]

    for adapter in available_adapters:
        click.echo(f"📊 {adapter['name']}")
        click.echo(f"   Domain: {adapter['domain']}")
        if verbose:
            click.echo(f"   Target Column: {adapter['target']}")
            click.echo(f"   Seasonal Period: {adapter['seasonality']} days")
            click.echo(f"   Description: {adapter['description']}")
        click.echo()

    click.echo(f"Total: {len(available_adapters)} adapters available")
    click.echo()
    click.echo("To use an adapter, specify the domain in your configuration or")
    click.echo("let the AI configuration agent detect it automatically.")


@cli.command()
@click.argument('dataset', type=click.Path(exists=True))
@click.option('--horizon', '-h', type=int, default=None,
              help='Forecast horizon (days), auto-selected if not specified')
@click.option('--output', '-o', type=click.Path(), default='zero_config_results.json',
              help='Output file for results')
@click.option('--save-config', type=click.Path(), default=None,
              help='Save generated configuration to file')
@click.option('--use-llm/--no-llm', default=False,
              help='Use LLM for configuration (requires API key)')
@click.option('--api-provider', type=click.Choice(['openai', 'anthropic']),
              default='openai', help='LLM API provider')
@click.option('--require-confirmation', is_flag=True,
              help='Require confirmation even if high confidence')
def forecast(
    dataset: str,
    horizon: Optional[int],
    output: str,
    save_config: Optional[str],
    use_llm: bool,
    api_provider: str,
    require_confirmation: bool
):
    """
    Zero-config forecasting: Analyze, configure, and forecast in one command.

    This command automatically:
    - Loads and analyzes your dataset
    - Generates optimal configuration
    - Executes forecast
    - Displays results

    High confidence (>80%) = auto-proceeds
    Low confidence (<80%) = prompts for review

    DATASET: Path to CSV, Excel, or Parquet file

    Examples:
        # Zero-config forecast (fully automatic)
        ace-forecast forecast sales.csv

        # With LLM configuration
        ace-forecast forecast hospital_census.csv --use-llm

        # Custom horizon and save config
        ace-forecast forecast energy.csv --horizon 14 --save-config energy_config.yaml

        # Require manual confirmation
        ace-forecast forecast data.csv --require-confirmation
    """
    click.echo()
    click.echo("=" * 70)
    click.echo("ACE FORECASTER - ZERO-CONFIG MODE")
    click.echo("=" * 70)
    click.echo()

    # Create zero-config forecaster
    forecaster = ZeroConfigForecaster(
        auto_proceed_threshold=0.8,
        use_llm=use_llm,
        api_provider=api_provider,
        enable_progress=True
    )

    # Execute auto-forecast
    result = forecaster.auto_forecast(
        dataset_path=dataset,
        horizon=horizon,
        require_confirmation=require_confirmation
    )

    click.echo()
    click.echo("=" * 70)

    if result.success:
        # Success - display results
        click.echo("✅ ZERO-CONFIG FORECASTING SUCCESSFUL")
        click.echo("=" * 70)
        click.echo()
        click.echo(f"📊 Dataset: {dataset}")
        click.echo(f"   Rows: {result.dataset_rows:,}")
        click.echo(f"   Target: {result.target_column}")
        click.echo(f"   Date: {result.date_column}")
        click.echo()
        click.echo(f"📈 Forecast Accuracy:")
        click.echo(f"   MAE:   {result.metrics['mae']:.2f}")
        click.echo(f"   MAPE:  {result.metrics['mape']:.2f}%")
        click.echo(f"   RMSE:  {result.metrics['rmse']:.2f}")
        click.echo(f"   sMAPE: {result.metrics['smape']:.2f}%")
        click.echo()
        click.echo(f"⚡ Performance:")
        click.echo(f"   Confidence: {result.overall_confidence:.0%} ({result.confidence_level.value.upper()})")
        click.echo(f"   Execution time: {result.execution_time_seconds:.1f}s")
        click.echo(f"   Auto-proceeded: {'Yes' if result.auto_proceeded else 'No'}")
        click.echo()

        # Save results
        click.echo(f"💾 Saving results to: {output}")
        try:
            results_dict = {
                'success': result.success,
                'dataset': {
                    'path': dataset,
                    'rows': result.dataset_rows,
                    'columns': result.dataset_columns,
                    'target_column': result.target_column,
                    'date_column': result.date_column
                },
                'configuration': result.configuration,
                'metrics': result.metrics,
                'predictions': result.predictions,
                'metadata': {
                    'confidence_level': result.confidence_level.value,
                    'overall_confidence': result.overall_confidence,
                    'analysis_confidence': result.analysis_confidence,
                    'config_confidence': result.config_confidence,
                    'auto_proceeded': result.auto_proceeded,
                    'execution_time_seconds': result.execution_time_seconds
                }
            }

            with open(output, 'w') as f:
                json.dump(results_dict, f, indent=2, default=str)
            click.echo(f"   ✓ Results saved")
        except Exception as e:
            click.echo(f"   ✗ Save failed: {e}", err=True)

        # Save configuration if requested
        if save_config:
            click.echo(f"💾 Saving configuration to: {save_config}")
            try:
                if save_config.endswith('.json'):
                    with open(save_config, 'w') as f:
                        json.dump(result.configuration, f, indent=2)
                else:
                    with open(save_config, 'w') as f:
                        yaml.dump(result.configuration, f, default_flow_style=False, sort_keys=False)
                click.echo(f"   ✓ Configuration saved")
            except Exception as e:
                click.echo(f"   ✗ Save failed: {e}", err=True)

    else:
        # Failure - display error and suggestions
        click.echo("❌ ZERO-CONFIG FORECASTING FAILED")
        click.echo("=" * 70)
        click.echo()
        click.echo(f"Error: {result.error_message}")
        click.echo()

        if result.suggestions:
            click.echo("💡 Suggestions:")
            for suggestion in result.suggestions:
                click.echo(f"   - {suggestion}")
            click.echo()

        if result.warnings:
            click.echo("⚠️  Warnings:")
            for warning in result.warnings:
                click.echo(f"   - {warning}")
            click.echo()

        # If low confidence, save config for manual review
        if result.configuration and save_config:
            click.echo(f"💾 Saving configuration for manual review: {save_config}")
            try:
                if save_config.endswith('.json'):
                    with open(save_config, 'w') as f:
                        json.dump(result.configuration, f, indent=2)
                else:
                    with open(save_config, 'w') as f:
                        yaml.dump(result.configuration, f, default_flow_style=False, sort_keys=False)
                click.echo(f"   ✓ Configuration saved - review and run manually")
            except Exception as e:
                click.echo(f"   ✗ Save failed: {e}", err=True)

    click.echo()
    click.echo("=" * 70)


# Helper functions

def _load_dataset(path: str) -> pd.DataFrame:
    """Load dataset from CSV, Excel, or Parquet"""
    path_obj = Path(path)

    if path_obj.suffix == '.csv':
        return pd.read_csv(path)
    elif path_obj.suffix in ['.xlsx', '.xls']:
        return pd.read_excel(path)
    elif path_obj.suffix == '.parquet':
        return pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file format: {path_obj.suffix}")


def _load_config(path: str) -> Dict[str, Any]:
    """Load configuration from YAML or JSON"""
    with open(path, 'r') as f:
        if path.endswith('.json'):
            return json.load(f)
        else:
            return yaml.safe_load(f)


def _display_analysis_summary(analysis):
    """Display dataset analysis summary"""
    click.echo("Dataset Analysis Summary:")
    click.echo("-" * 70)
    click.echo(f"  Rows: {analysis.num_rows}")
    click.echo(f"  Columns: {analysis.num_columns}")
    click.echo(f"  Date Column: {analysis.date_column or 'NOT DETECTED'}")
    click.echo(f"  Target Column: {analysis.recommended_target or 'NOT DETECTED'}")
    click.echo()

    if analysis.seasonality:
        click.echo(f"  Seasonality: {analysis.seasonality.type.value}")
        click.echo(f"    Period: {analysis.seasonality.period} time units")
        click.echo(f"    Strength: {analysis.seasonality.strength:.2f}")
        click.echo(f"    Confidence: {analysis.seasonality.confidence:.2%}")
    else:
        click.echo(f"  Seasonality: None detected")
    click.echo()

    if analysis.trend:
        click.echo(f"  Trend: {analysis.trend.type.value}")
        click.echo(f"    Slope: {analysis.trend.slope:.4f}")
        click.echo(f"    Confidence: {analysis.trend.confidence:.2%}")
    else:
        click.echo(f"  Trend: None detected")
    click.echo()

    click.echo(f"  Data Quality: {analysis.quality.score}/100")
    if analysis.quality.issues:
        click.echo(f"    Issues:")
        for issue in analysis.quality.issues:
            click.echo(f"      ⚠️  {issue}")


def _display_configuration_summary(config):
    """Display configuration summary"""
    click.echo("Configuration Summary:")
    click.echo("-" * 70)
    click.echo(f"  Source: {config.source}")
    click.echo(f"  Confidence: {config.confidence:.2%}")
    click.echo()
    click.echo(f"  Target Column: {config.target_column}")
    click.echo(f"  Date Column: {config.date_column}")
    click.echo(f"  Seasonal Period: {config.seasonal_period} days")
    click.echo(f"  Domain: {config.domain or 'custom'}")
    if config.adapter_name:
        click.echo(f"  Adapter: {config.adapter_name}")
    click.echo()
    click.echo(f"  Enabled Models: {', '.join(config.enabled_models)}")
    click.echo(f"  Forecast Horizon: {config.forecast_horizon} days")
    click.echo()

    if config.rationale:
        click.echo(f"  Rationale:")
        click.echo(f"    {config.rationale}")

    if config.warnings:
        click.echo()
        click.echo(f"  ⚠️  Warnings:")
        for warning in config.warnings:
            click.echo(f"    - {warning}")

    if config.recommendations:
        click.echo()
        click.echo(f"  💡 Recommendations:")
        for rec in config.recommendations:
            click.echo(f"    - {rec}")


def _display_config_dict(config_dict: Dict[str, Any]):
    """Display configuration dictionary"""
    click.echo("Current Configuration:")
    click.echo("-" * 70)

    # Core settings
    click.echo(f"  Target Column: {config_dict.get('target_column')}")
    click.echo(f"  Date Column: {config_dict.get('date_column')}")
    click.echo(f"  Seasonal Period: {config_dict.get('seasonal_period')}")
    click.echo(f"  Domain: {config_dict.get('domain', 'custom')}")
    click.echo()

    # Models
    models = config_dict.get('models', {})
    enabled = models.get('enabled_models', [])
    click.echo(f"  Enabled Models: {', '.join(enabled)}")
    click.echo()

    # Forecast config
    forecast_config = config_dict.get('forecast_config', {})
    click.echo(f"  Forecast Horizon: {forecast_config.get('horizon', 7)} days")
    click.echo(f"  Confidence: {config_dict.get('confidence', 0.0):.2%}")


def _interactive_config_adjustment(config_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Interactive configuration adjustment"""
    click.echo("Adjust configuration settings (press Enter to keep current value):")
    click.echo()

    # Target column
    current = config_dict.get('target_column', '')
    new_value = click.prompt(f"Target column", default=current, type=str)
    if new_value != current:
        config_dict['target_column'] = new_value

    # Seasonal period
    current = config_dict.get('seasonal_period', 7)
    new_value = click.prompt(f"Seasonal period (days)", default=current, type=int)
    if new_value != current:
        config_dict['seasonal_period'] = new_value

    # Forecast horizon
    forecast_config = config_dict.setdefault('forecast_config', {})
    current = forecast_config.get('horizon', 7)
    new_value = click.prompt(f"Forecast horizon (days)", default=current, type=int)
    if new_value != current:
        forecast_config['horizon'] = new_value

    # Domain
    current = config_dict.get('domain', 'custom')
    new_value = click.prompt(
        f"Domain",
        default=current,
        type=click.Choice(['hospital', 'retail', 'energy', 'finance', 'custom'])
    )
    if new_value != current:
        config_dict['domain'] = new_value

    click.echo()
    click.echo("✓ Configuration adjusted")

    return config_dict


def _execute_forecast(df: pd.DataFrame, config_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Execute forecast with configuration"""
    from ace_core.core.universal_ensemble import UniversalEnsembleForecaster

    # Extract configuration
    target_col = config_dict['target_column']
    date_col = config_dict.get('date_column')
    seasonal_period = config_dict.get('seasonal_period', 7)
    horizon = config_dict.get('forecast_config', {}).get('horizon', 7)

    # Prepare data
    if date_col and date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col)
        start_date = df[date_col].iloc[0]
    else:
        start_date = pd.Timestamp('2024-01-01')

    target_data = df[target_col].values

    # Split train/test (80/20)
    split = int(len(target_data) * 0.8)
    train_data = target_data[:split]
    test_data = target_data[split:]

    # Create ensemble
    ensemble = UniversalEnsembleForecaster(
        target_col=target_col,
        ar1_window=config_dict.get('ar1_config', {}).get('window_size', 30),
        ar1_historical_window=config_dict.get('ar1_config', {}).get('historical_window', 90)
    )

    # Initialize models
    ensemble.initialize_models(train_data, seasonal_period=seasonal_period)

    # Generate forecast
    results = ensemble.forecast_test_set(
        train_data=train_data,
        test_data=test_data,
        start_date=start_date,
        seasonal_period=seasonal_period
    )

    # Add configuration to results
    results['configuration'] = config_dict

    return results


def _display_forecast_results(results: Dict[str, Any]):
    """Display forecast results summary"""
    metrics = results.get('metrics', {})

    click.echo("Forecast Results:")
    click.echo("-" * 70)
    click.echo(f"  MAE:   {metrics.get('mae', 0):.2f}")
    click.echo(f"  MAPE:  {metrics.get('mape', 0):.2f}%")
    click.echo(f"  RMSE:  {metrics.get('rmse', 0):.2f}")
    click.echo(f"  sMAPE: {metrics.get('smape', 0):.2f}%")
    if 'mase' in metrics:
        click.echo(f"  MASE:  {metrics.get('mase', 0):.4f}")


def _plot_forecast(df: pd.DataFrame, results: Dict[str, Any], config_dict: Dict[str, Any]):
    """Generate forecast plot"""
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
    except ImportError:
        click.echo("⚠️  matplotlib not installed - skipping plot")
        return

    click.echo("Generating forecast plot...")

    target_col = config_dict['target_column']
    actual = df[target_col].values

    predictions = results.get('predictions', [])
    pred_values = [p['prediction'] for p in predictions]

    # Calculate split point
    split = len(actual) - len(pred_values)

    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot training data
    ax.plot(range(split), actual[:split], label='Training Data', color='blue', alpha=0.7)

    # Plot test data
    ax.plot(range(split, len(actual)), actual[split:], label='Actual', color='green', linewidth=2)

    # Plot predictions
    ax.plot(range(split, len(actual)), pred_values, label='Forecast', color='red', linestyle='--', linewidth=2)

    ax.set_xlabel('Time')
    ax.set_ylabel(target_col)
    ax.set_title('ACE Forecast Results')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('forecast_plot.png', dpi=150)
    click.echo("✓ Plot saved to forecast_plot.png")


if __name__ == '__main__':
    cli()
