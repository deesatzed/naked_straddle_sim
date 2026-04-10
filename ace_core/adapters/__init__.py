"""
Domain Adapters

Configure universal ACE core for specific forecasting domains.

Available Adapters:
- HospitalAdapter: Healthcare census forecasting
- RetailAdapter: Retail sales forecasting
- (More adapters coming in future tasks)
"""

from ace_core.adapters.base import DomainAdapter, FeatureEngineeringConfig
from ace_core.adapters.hospital import HospitalAdapter
from ace_core.adapters.retail import RetailAdapter

__all__ = [
    'DomainAdapter',
    'FeatureEngineeringConfig',
    'HospitalAdapter',
    'RetailAdapter',
]
