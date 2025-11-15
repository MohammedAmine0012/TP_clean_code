"""
Default settings and configurations for models and workflows.
"""

from typing import Dict, Any
from .constants import DEFAULT_RANDOM_STATE

DEFAULT_CONFIG: Dict[str, Any] = {
    'logistic_regression': {
        'max_iter': 1000,
        'random_state': DEFAULT_RANDOM_STATE
    },
    'random_forest': {
        'n_estimators': 100,
        'max_depth': 10,
        'random_state': DEFAULT_RANDOM_STATE
    },
    'dataset': {
        'csv_path': 'datasets/clinical_data.csv'
    },
    'training': {
        'save_models': True,
        'output_dir': 'saved_models'
    }
}

