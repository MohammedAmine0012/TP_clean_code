"""
Constants used throughout the application.
"""

from typing import Dict, Any

PATHS = {
    'DATASET': 'datasets/clinical_data.csv',
    'MODELS_DIR': 'saved_models',
    'TARGET_COLUMN': 'infected'
}

MODEL_NAMES = {
    'LOGISTIC_REGRESSION': 'logistic_regression',
    'RANDOM_FOREST': 'random_forest'
}

DEFAULT_RANDOM_STATE = 42

CLASS_LABELS = {
    'NOT_INFECTED': 0,
    'INFECTED': 1,
    'NAMES': ['Not Infected', 'Infected']
}

DISPLAY_CONSTANTS = {
    'SEPARATOR_LENGTH': 70,
    'SUBSEPARATOR_LENGTH': 60,
    'PREDICTION_SAMPLE_SIZE': 5
}

