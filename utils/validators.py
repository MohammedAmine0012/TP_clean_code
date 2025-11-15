"""
Input validation utilities.
"""

import numpy as np
from typing import Union, List, Tuple
from ml_models.abstract_model import MLModel


def validate_training_data(X: Union[np.ndarray, List], y: Union[np.ndarray, List]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Validate training data.
    
    Args:
        X: Feature array
        y: Target array
    
    Returns:
        Validated X and y as numpy arrays
    
    Raises:
        ValueError: If data is invalid
    """
    if X is None or y is None:
        raise ValueError("X and y cannot be None. Provide training data.")
    
    X = np.asarray(X)
    y = np.asarray(y)
    
    if len(X) == 0 or len(y) == 0:
        raise ValueError("X and y cannot be empty.")
    
    if len(X) != len(y):
        raise ValueError(f"X and y must have the same length. Got X: {len(X)}, y: {len(y)}")
    
    return X, y


def validate_model(model: MLModel) -> None:
    """
    Validate that model is an instance of MLModel.
    
    Args:
        model: Model instance to validate
    
    Raises:
        TypeError: If model is not an instance of MLModel
    """
    if not isinstance(model, MLModel):
        raise TypeError("Model must be an instance of MLModel")


def validate_input_data(X: Union[np.ndarray, List]) -> np.ndarray:
    """
    Validate and format input data.
    
    Args:
        X: Input data
    
    Returns:
        Validated numpy array
    
    Raises:
        ValueError: If input is invalid
    """
    if X is None:
        raise ValueError("Input X cannot be None")
    
    X = np.asarray(X)
    
    if len(X) == 0:
        raise ValueError("Input X cannot be empty")
    
    if X.ndim == 1:
        X = X.reshape(1, -1)
    
    return X

