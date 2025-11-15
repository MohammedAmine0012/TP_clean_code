from typing import Any
from sklearn.linear_model import LogisticRegression
from .abstract_model import MLModel
from config.settings import DEFAULT_CONFIG


class LogisticRegressionClassifier(MLModel):
    """
    Logistic Regression classifier for binary classification.
    Wrapper around sklearn's LogisticRegression.
    """
    
    def __init__(self, max_iter: int = None, random_state: int = None, **kwargs: Any):
        """
        Initialize the Logistic Regression classifier.
        
        Args:
            max_iter: Maximum number of iterations for solver convergence
            random_state: Random state for reproducibility
            **kwargs: Additional arguments to pass to sklearn LogisticRegression
        """
        config = DEFAULT_CONFIG['logistic_regression']
        self.max_iter = max_iter if max_iter is not None else config['max_iter']
        self.random_state = random_state if random_state is not None else config['random_state']
        self.kwargs = kwargs
        super().__init__()
    
    def _build_estimator(self) -> None:
        """Build the LogisticRegression estimator."""
        self.estimator = LogisticRegression(
            max_iter=self.max_iter,
            random_state=self.random_state,
            **self.kwargs
        )
    
    def get_weights(self) -> Any:
        """
        Get the model coefficients (weights).
        
        Returns:
            coefficients: Array of feature coefficients
        """
        self._check_trained()
        return self.estimator.coef_[0]
    
    def get_bias(self) -> float:
        """
        Get the model intercept (bias term).
        
        Returns:
            intercept: Intercept value
        """
        self._check_trained()
        return self.estimator.intercept_[0]

