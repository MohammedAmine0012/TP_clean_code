import os
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from typing import Union, Optional, Dict, Any
from ml_models.abstract_model import MLModel
from ml_models.data_loader import ClinicalDataLoader
from utils.validators import validate_model, validate_input_data
from utils.logger import Logger, NullLogger
from utils.formatter import OutputFormatter
from config.constants import PATHS, CLASS_LABELS


class ModelEvaluator:
    """
    Model evaluator class for model inference and evaluation.
    Loads models and performs predictions with optional evaluation metrics.
    """
    
    def __init__(self, models_dir: str = None, logger: Optional[Logger] = None):
        """
        Initialize the evaluator.
        
        Args:
            models_dir: Directory path where trained models are saved
            logger: Logger instance for output (None for no logging)
        """
        self.models_dir = models_dir or PATHS['MODELS_DIR']
        self.logger = logger if logger is not None else NullLogger()
        self.formatter = OutputFormatter()
        self.model: Optional[MLModel] = None
        self.is_loaded = False
    
    def load(self, model_path: Optional[str] = None, model: Optional[MLModel] = None) -> 'ModelEvaluator':
        """
        Load a model for inference.
        
        Args:
            model_path: Path to a saved model file (.pkl)
            model: Pre-loaded model instance (MLModel)
        
        Returns:
            self: Returns self for method chaining
        """
        if model_path and model:
            raise ValueError("Provide either model_path or model, not both.")
        
        if model_path:
            self._load_from_path(model_path)
        elif model:
            self._load_from_model(model)
        else:
            raise ValueError("Must provide either model_path or model")
        
        return self
    
    def _load_from_path(self, model_path: str) -> None:
        """Load model from file path."""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        loaded = joblib.load(model_path)
        validate_model(loaded)
        
        self.model = loaded
        self.is_loaded = True
        self.logger.info(f"Model loaded from: {model_path}")
        self.logger.info(f"Model type: {self.model.__class__.__name__}")
    
    def _load_from_model(self, model: MLModel) -> None:
        """Load model from instance."""
        validate_model(model)
        
        if not model.is_trained:
            raise ValueError("Model must be trained before inference. Call fit() first.")
        
        self.model = model
        self.is_loaded = True
        self.logger.info(f"Model loaded: {self.model.__class__.__name__}")
    
    def predict(self, X: Union[np.ndarray, list]) -> np.ndarray:
        """
        Perform inference on input data.
        
        Args:
            X: Feature array of shape (n_samples, n_features)
        
        Returns:
            predictions: Array of predictions of shape (n_samples,)
        """
        self._check_loaded()
        X = validate_input_data(X)
        return self.model.predict(X)
    
    def predict_proba(self, X: Union[np.ndarray, list]) -> np.ndarray:
        """
        Get prediction probabilities.
        
        Args:
            X: Feature array of shape (n_samples, n_features)
        
        Returns:
            probabilities: Array of class probabilities
        """
        self._check_loaded()
        X = validate_input_data(X)
        
        try:
            return self.model.predict_proba(X)
        except NotImplementedError:
            raise NotImplementedError("This model does not support predict_proba")
    
    def evaluate(
        self,
        X: Union[np.ndarray, list],
        y: Union[np.ndarray, list],
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluate model performance on test data with metrics.
        
        Args:
            X: Feature array of shape (n_samples, n_features)
            y: True labels array of shape (n_samples,)
            verbose: Whether to print detailed metrics
        
        Returns:
            metrics: Dictionary containing evaluation metrics
        """
        self._check_loaded()
        X = validate_input_data(X)
        y = np.asarray(y)
        
        predictions = self.predict(X)
        metrics = self._calculate_metrics(y, predictions)
        
        if verbose:
            self._print_metrics(metrics, y, predictions)
        
        return metrics
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
        """Calculate evaluation metrics."""
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
        }
    
    def evaluate_with_dataset(
        self,
        csv_path: Optional[str] = None,
        data_loader: Optional[ClinicalDataLoader] = None,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluate model on a dataset.
        
        Args:
            csv_path: Path to CSV file (will load dataset if provided)
            data_loader: Pre-loaded data loader instance
            verbose: Whether to print detailed metrics
        
        Returns:
            metrics: Dictionary containing evaluation metrics
        """
        if csv_path and data_loader:
            raise ValueError("Provide either csv_path or data_loader, not both.")
        
        if csv_path:
            data_loader = ClinicalDataLoader(csv_path, logger=self.logger)
            data_loader.load()
            data_loader.prepare()
        elif not data_loader:
            raise ValueError("Must provide either csv_path or data_loader")
        
        X, y = data_loader.get_features_and_target()
        return self.evaluate(X, y, verbose=verbose)
    
    def predict_single(
        self,
        patient_data: Union[np.ndarray, list],
        return_proba: bool = False
    ) -> Union[int, Dict[str, Any]]:
        """
        Make prediction for a single patient.
        
        Args:
            patient_data: Single patient's feature array
            return_proba: Whether to return probability scores
        
        Returns:
            If return_proba=False: prediction (0 or 1)
            If return_proba=True: dict with 'prediction' and 'probability'
        """
        self._check_loaded()
        X = validate_input_data(patient_data)
        prediction = self.predict(X)[0]
        
        if return_proba:
            return self._format_prediction_with_proba(prediction, X)
        
        return int(prediction)
    
    def _format_prediction_with_proba(self, prediction: int, X: np.ndarray) -> Dict[str, Any]:
        """Format prediction with probability information."""
        try:
            proba = self.predict_proba(X)[0]
            return {
                'prediction': int(prediction),
                'probability': {
                    'class_0': float(proba[0]),
                    'class_1': float(proba[1])
                },
                'confidence': float(proba[1])
            }
        except NotImplementedError:
            return {
                'prediction': int(prediction),
                'probability': None,
                'confidence': None
            }
    
    def _check_loaded(self) -> None:
        """Check if model is loaded."""
        if not self.is_loaded or self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")
    
    def _print_metrics(self, metrics: Dict[str, Any], y_true: np.ndarray, y_pred: np.ndarray) -> None:
        """Print evaluation metrics in a readable format."""
        self.logger.info("")
        self.logger.separator(60)
        self.logger.info("Model Evaluation Results")
        self.logger.separator(60)
        self.logger.info(f"\nAccuracy:  {metrics['accuracy']:.4f}")
        self.logger.info(f"Precision: {metrics['precision']:.4f}")
        self.logger.info(f"Recall:    {metrics['recall']:.4f}")
        self.logger.info(f"F1 Score:  {metrics['f1_score']:.4f}")
        
        cm = np.array(metrics['confusion_matrix'])
        self.logger.info(f"\n{self.formatter.format_confusion_matrix(cm)}")
        
        self.logger.info("\nClassification Report:")
        self.logger.info(
            classification_report(
                y_true,
                y_pred,
                target_names=CLASS_LABELS['NAMES']
            )
        )
        self.logger.separator(60)
    
    def get_model(self) -> MLModel:
        """
        Get the loaded model.
        
        Returns:
            The loaded model instance
        """
        self._check_loaded()
        return self.model
