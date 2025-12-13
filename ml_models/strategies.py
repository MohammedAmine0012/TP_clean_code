from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from .abstract_model import MLModel
from .lr_classifier import LogisticRegressionClassifier
from .rf_classifier import RandomForestClassifier
from .svm_classifier import SVMClassifier
from config.settings import DEFAULT_CONFIG


class ModelStrategy(ABC):
    """Abstract strategy for building an MLModel instance."""

    @abstractmethod
    def build(self, overrides: Optional[Dict[str, Any]] = None) -> MLModel:
        """Return a configured MLModel instance."""
        raise NotImplementedError


class LogisticRegressionStrategy(ModelStrategy):
    def build(self, overrides: Optional[Dict[str, Any]] = None) -> MLModel:
        cfg = {**DEFAULT_CONFIG.get('logistic_regression', {}), **(overrides or {})}
        return LogisticRegressionClassifier(**cfg)


class RandomForestStrategy(ModelStrategy):
    def build(self, overrides: Optional[Dict[str, Any]] = None) -> MLModel:
        cfg = {**DEFAULT_CONFIG.get('random_forest', {}), **(overrides or {})}
        return RandomForestClassifier(**cfg)


class SVMStrategy(ModelStrategy):
    def build(self, overrides: Optional[Dict[str, Any]] = None) -> MLModel:
        # Allow missing DEFAULT_CONFIG['svm'] by using overrides only
        base = DEFAULT_CONFIG.get('svm', {})
        cfg = {**base, **(overrides or {})}
        return SVMClassifier(**cfg)
