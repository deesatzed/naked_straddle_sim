#!/usr/bin/env python3
"""
ACE Forecaster CLI

Command-line interface for ACE (Adaptive Codon Evolution) forecasting.

Commands:
    ace-forecast init       Analyze dataset and generate initial configuration
    ace-forecast configure  Review and adjust configuration interactively
    ace-forecast run        Execute forecast with current configuration
    ace-forecast adapters   List available domain adapters
"""

from ace_core.cli.main import cli

__all__ = ['cli']
