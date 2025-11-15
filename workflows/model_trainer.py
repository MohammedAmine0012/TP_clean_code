import os
import joblib
from typing import Optional
from datetime import datetime
from ml_models.abstract_model import MLModel
from utils.validators import validate_training_data, validate_model
from utils.logger import Logger, NullLogger
from config.constants import PATHS
from config.settings import DEFAULT_CONFIG


class ModelTrainer:
    """
    Model trainer class to train models and save them.
    Handles the training pipeline from model training to model saving.
    """
    
    def __init__(self, output_dir: str = None, logger: Optional[Logger] = None):
        """
        Initialize the trainer.
        
        Args:
            output_dir: Directory path where trained models will be saved
            logger: Logger instance for output (None for no logging)
        """
        self.output_dir = output_dir or PATHS['MODELS_DIR']
        self.logger = logger if logger is not None else NullLogger()
        self._create_output_directory()
    
    def _create_output_directory(self) -> None:
        """Create the output directory if it doesn't exist."""
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            self.logger.info(f"Created directory: {self.output_dir}")
    
    def train(
        self,
        model: MLModel,
        X,
        y,
        model_name: Optional[str] = None,
        save_model: bool = True
    ) -> Optional[str]:
        """
        Train a model on the provided data and optionally save it.
        
        Args:
            model: An instance of a model that extends MLModel
            X: Feature array of shape (n_samples, n_features)
            y: Target array of shape (n_samples,)
            model_name: Name for the model (used for saving). If None, uses model class name
            save_model: Whether to save the trained model to disk
        
        Returns:
            filepath: Path to saved model if save_model=True, else None
        """
        validate_model(model)
        X, y = validate_training_data(X, y)
        
        self._log_training_start(model)
        model.fit(X, y)
        self.logger.info("Model trained successfully!")
        
        if save_model:
            model_name = model_name or model.__class__.__name__
            filepath = self.save(model, model_name)
            return filepath
        return None
    
    def _log_training_start(self, model: MLModel) -> None:
        """Log training start information."""
        self.logger.separator()
        self.logger.info(f"Training model: {model.__class__.__name__}")
        self.logger.separator()
    
    def save(self, model: MLModel, model_name: str) -> str:
        """
        Save a trained model to disk.
        
        Args:
            model: Trained model instance
            model_name: Name for the model file (without extension)
        
        Returns:
            filepath: Path to the saved model file
        """
        if not model.is_trained:
            raise ValueError("Model must be trained before saving. Call fit() first.")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{model_name}_{timestamp}.pkl"
        filepath = os.path.join(self.output_dir, filename)
        
        joblib.dump(model, filepath)
        self.logger.info(f"\nModel saved to: {filepath}")
        return filepath
    
    def load(self, filepath: str) -> MLModel:
        """
        Load a saved model from disk.
        
        Args:
            filepath: Path to the saved model file
        
        Returns:
            model: Loaded model instance
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model = joblib.load(filepath)
        self.logger.info(f"Model loaded from: {filepath}")
        return model


if __name__ == "__main__":
    from ml_models import LogisticRegressionClassifier, RandomForestClassifier
    from ml_models.data_loader import ClinicalDataLoader
    from utils.logger import Logger
    
    logger = Logger()
    trainer = ModelTrainer(logger=logger)
    
    loader = ClinicalDataLoader(logger=logger)
    loader.load()
    loader.prepare()
    X, y = loader.get_features_and_target()
    
    logger.separator()
    logger.info("Training Logistic Regression")
    logger.separator()
    lr_model = LogisticRegressionClassifier()
    trainer.train(lr_model, X, y, model_name="logistic_regression")
    
    logger.separator()
    logger.info("Training Random Forest")
    logger.separator()
    rf_model = RandomForestClassifier()
    trainer.train(rf_model, X, y, model_name="random_forest")
