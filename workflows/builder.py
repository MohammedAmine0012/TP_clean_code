from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Any, Dict

import numpy as np

from ml_models import LogisticRegressionClassifier, RandomForestClassifier, MLModel
from ml_models.data_loader import ClinicalDataLoader
from workflows.model_trainer import ModelTrainer
from workflows.model_evaluator import ModelEvaluator
from utils.logger import Logger, NullLogger
from config.constants import PATHS
from config.settings import DEFAULT_CONFIG
from ml_models.strategies import ModelStrategy


@dataclass
class VirusDiagnosisSystem:
    """
    Final product built by VirusModelBuilder.
    Encapsulates all artifacts of the ML pipeline for diagnosis.
    """
    model: MLModel
    data_loader: ClinicalDataLoader
    trainer: ModelTrainer
    evaluator: ModelEvaluator
    X: np.ndarray
    y: np.ndarray
    metrics: Optional[Dict[str, Any]] = None

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_single(self, features: np.ndarray) -> int:
        return int(self.model.predict(features.reshape(1, -1))[0])

    def evaluate(self, verbose: bool = True) -> Dict[str, Any]:
        self.metrics = self.evaluator.evaluate(self.X, self.y, verbose=verbose)
        return self.metrics


class VirusModelBuilder:
    """
    Builder that constructs the VirusDiagnosisSystem step by step.
    """

    def __init__(self, logger: Optional[Logger] = None):
        self.logger = logger if logger is not None else NullLogger()
        # parts
        self._data_loader: Optional[ClinicalDataLoader] = None
        self._X: Optional[np.ndarray] = None
        self._y: Optional[np.ndarray] = None
        self._trainer: Optional[ModelTrainer] = None
        self._evaluator: Optional[ModelEvaluator] = None
        self._model: Optional[MLModel] = None
        self._metrics: Optional[Dict[str, Any]] = None

    # Dataset stage
    def with_dataset(self, csv_path: Optional[str] = None) -> VirusModelBuilder:
        path = csv_path or PATHS['DATASET']
        self._data_loader = ClinicalDataLoader(csv_path=path, logger=self.logger)
        return self

    def load_and_prepare(self) -> VirusModelBuilder:
        if self._data_loader is None:
            self.with_dataset()
        self.logger.info("Loading dataset...")
        self._data_loader.load()
        self._data_loader.prepare()
        self._X, self._y = self._data_loader.get_features_and_target()
        return self

    # Model stage
    def with_logistic_regression(self, **kwargs) -> VirusModelBuilder:
        cfg = {**DEFAULT_CONFIG['logistic_regression'], **kwargs}
        self._model = LogisticRegressionClassifier(**cfg)
        return self

    def with_random_forest(self, **kwargs) -> VirusModelBuilder:
        cfg = {**DEFAULT_CONFIG['random_forest'], **kwargs}
        self._model = RandomForestClassifier(**cfg)
        return self

    def with_model(self, model: MLModel) -> VirusModelBuilder:
        self._model = model
        return self

    def with_strategy(self, strategy: ModelStrategy, overrides: Optional[Dict[str, Any]] = None) -> VirusModelBuilder:
        """Select a model via a Strategy implementation."""
        self._model = strategy.build(overrides=overrides)
        return self

    # Training stage
    def train(self, save_model: bool = False, model_name: Optional[str] = None) -> VirusModelBuilder:
        if self._X is None or self._y is None:
            raise ValueError("Data not prepared. Call load_and_prepare() first.")
        if self._model is None:
            raise ValueError("Model not set. Choose a model before training.")
        self._trainer = ModelTrainer(logger=self.logger)
        self.logger.info("Training model...")
        self._trainer.train(self._model, self._X, self._y, model_name=model_name, save_model=save_model)
        return self

    # Evaluation stage
    def evaluate(self, verbose: bool = True) -> VirusModelBuilder:
        if self._model is None or not self._model.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        self._evaluator = ModelEvaluator(logger=self.logger)
        self._evaluator.load(model=self._model)
        self._metrics = self._evaluator.evaluate(self._X, self._y, verbose=verbose)
        return self

    # Final build
    def build(self) -> VirusDiagnosisSystem:
        if any(part is None for part in [self._model, self._data_loader, self._trainer, self._evaluator, self._X, self._y]):
            raise ValueError("Builder is incomplete. Ensure dataset, model, training, and evaluation are done before build().")
        return VirusDiagnosisSystem(
            model=self._model,
            data_loader=self._data_loader,
            trainer=self._trainer,
            evaluator=self._evaluator,
            X=self._X,
            y=self._y,
            metrics=self._metrics,
        )
