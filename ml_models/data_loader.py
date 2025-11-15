from typing import Tuple, Optional, List
import pandas as pd
import numpy as np
from config.constants import PATHS
from utils.logger import Logger, NullLogger


class ClinicalDataLoader:
    """
    Data loader for clinical respiratory infection prediction dataset.
    Loads the dataset and separates features from target variable.
    """
    
    def __init__(self, csv_path: str = None, logger: Optional[Logger] = None):
        """
        Initialize the data loader.
        
        Args:
            csv_path: Path to the CSV file containing the dataset
            logger: Logger instance for output (None for no logging)
        """
        self.csv_path = csv_path or PATHS['DATASET']
        self.target_column = PATHS['TARGET_COLUMN']
        self.logger = logger if logger is not None else NullLogger()
        
        self.raw_data: Optional[pd.DataFrame] = None
        self.features: Optional[np.ndarray] = None
        self.target: Optional[np.ndarray] = None
        self.column_names: Optional[List[str]] = None
        
    def load(self) -> None:
        """Load the dataset from CSV file."""
        self.raw_data = pd.read_csv(self.csv_path)
        self.logger.info(f"Dataset loaded successfully from: {self.csv_path}")
        self.logger.info(f"Dataset shape: {self.raw_data.shape}")
        
    def prepare(self) -> None:
        """Prepare the dataset by separating features and target."""
        if self.raw_data is None:
            raise ValueError("Dataset not loaded. Call load() first.")
        
        self.target = self.raw_data[self.target_column].values
        feature_df = self.raw_data.drop(columns=[self.target_column])
        self.features = feature_df.values
        self.column_names = feature_df.columns.tolist()
        
        self._log_preparation_stats()
        
    def _log_preparation_stats(self) -> None:
        """Log dataset preparation statistics."""
        self.logger.info(f"\nFeatures shape: {self.features.shape}")
        self.logger.info(f"Target shape: {self.target.shape}")
        self.logger.info(f"\nNumber of features: {len(self.column_names)}")
        self.logger.info(f"Feature names: {self.column_names}")
        self.logger.info("\nTarget distribution:")
        
        unique, counts = np.unique(self.target, return_counts=True)
        for label, count in zip(unique, counts):
            percentage = count / len(self.target) * 100
            self.logger.info(f"  Class {label}: {count} samples ({percentage:.1f}%)")
        
    def get_features_and_target(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get the prepared features and target.
        
        Returns:
            tuple: (X, y) where X is features array and y is target array
        """
        if self.features is None or self.target is None:
            raise ValueError("Dataset not prepared. Call prepare() first.")
        
        return self.features, self.target
    
    def get_feature_columns(self) -> List[str]:
        """
        Get the list of feature column names.
        
        Returns:
            list: List of feature column names
        """
        if self.column_names is None:
            raise ValueError("Dataset not prepared. Call prepare() first.")
        
        return self.column_names


if __name__ == "__main__":
    logger = Logger()
    loader = ClinicalDataLoader(logger=logger)
    loader.load()
    loader.prepare()
    
    X, y = loader.get_features_and_target()
    logger.separator()
    logger.info("Dataset ready for training!")
    logger.separator()
    logger.info(f"X shape: {X.shape}")
    logger.info(f"y shape: {y.shape}")
