from abc import ABC, abstractmethod
from typing import Union, List
import numpy as np


class MLModel(ABC):
    """
    Aaabstract base class for all machine learning models.
    All models must implement the _build_estimator method.
    """
    
    def __init__(self):
        """Initialize the model."""
        self.is_trained = False
        self.estimator = None
        self._build_estimator()
    
    @abstractmethod
    def _build_estimator(self) -> None:
        """Build the underlying estimator. Must be implemented by subclasses."""
        pass
    
    def fit(self, X: Union[np.ndarray, List], y: Union[np.ndarray, List]) -> 'MLModel':
        """
        Train the model on the given data.
        
        Args:
            X: Feature array of shape (n_samples, n_features)
            y: Target array of shape (n_samples,)
        
        Returns:
            self: Returns self for method chaining
        """
        X = self._validate_input(X)
        y = np.asarray(y)
        
        self.estimator.fit(X, y)
        self.is_trained = True
        
        return self
    
    def predict(self, X: Union[np.ndarray, List]) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X: Feature array of shape (n_samples, n_features)
        
        Returns:
            predictions: Array of predictions of shape (n_samples,)
        """
        self._check_trained()
        X = self._validate_input(X)
        
        return self.estimator.predict(X)
    
    def predict_proba(self, X: Union[np.ndarray, List]) -> np.ndarray:
        """
        Predict class probabilities (if supported by the model).
        
        Args:
            X: Feature array of shape (n_samples, n_features)
        
        Returns:
            probabilities: Array of class probabilities of shape (n_samples, n_classes)
        """
        self._check_trained()
        X = self._validate_input(X)
        
        if not hasattr(self.estimator, 'predict_proba'):
            raise NotImplementedError("predict_proba not implemented for this model")
        
        return self.estimator.predict_proba(X)
    
    def get_estimator(self):
        """
        Get the underlying estimator object.
        
        Returns:
            The trained estimator object
        """
        if not self.is_trained:
            raise ValueError("Model has not been trained yet. Call fit() first.")
        return self.estimator
    
    def _check_trained(self) -> None:
        """Check if the model has been trained."""
        if not self.is_trained:
            raise ValueError("Model has not been trained yet. Call fit() first.")
    
    def _validate_input(self, X: Union[np.ndarray, List]) -> np.ndarray:
        """Validate input data."""
        if X is None or len(X) == 0:
            raise ValueError("Input X cannot be None or empty.")
        return np.asarray(X)

