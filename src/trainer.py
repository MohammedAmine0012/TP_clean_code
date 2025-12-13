"""
Trainer script refactored to use the Builder pattern for constructing
an end-to-end virus diagnosis system.
Also includes a direct training flow mirroring ModelTrainer logic.
"""

import os
import sys
from typing import Any, Dict

# Ensure project root is on path when running directly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from workflows.builder import VirusModelBuilder  # noqa: E402
from workflows.model_trainer import ModelTrainer  # noqa: E402
from workflows.model_evaluator import ModelEvaluator  # noqa: E402
from ml_models.data_loader import ClinicalDataLoader  # noqa: E402
from ml_models import LogisticRegressionClassifier  # noqa: E402
from utils.logger import Logger  # noqa: E402
from ml_models.strategies import (  # noqa: E402
    LogisticRegressionStrategy,
    SVMStrategy,
)


def train_with_model_trainer(logger: Logger) -> Dict[str, Any]:
    """Direct procedural flow using ModelTrainer and ModelEvaluator."""
    # Load and prepare data
    loader = ClinicalDataLoader(logger=logger)
    loader.load()
    loader.prepare()
    X, y = loader.get_features_and_target()

    # Choose and train model
    model = LogisticRegressionClassifier()
    trainer = ModelTrainer(logger=logger)
    trainer.train(model, X, y, model_name="logistic_regression", save_model=False)

    # Evaluate
    evaluator = ModelEvaluator(logger=logger)
    evaluator.load(model=model)
    metrics = evaluator.evaluate(X, y, verbose=True)
    return metrics


def train_with_builder(logger: Logger) -> Dict[str, Any]:
    """Builder-based flow to construct the full diagnosis system."""
    builder = (
        VirusModelBuilder(logger=logger)
        .with_dataset()               # choose dataset (defaults to config path)
        .load_and_prepare()           # load & prepare data
        # Choose model via Strategy (no if/else):
        .with_strategy(LogisticRegressionStrategy())
        .train(save_model=False)      # train; set save_model=True to persist
        .evaluate(verbose=True)       # evaluate and print metrics
    )
    system = builder.build()
    return system.metrics or {}


def train_with_builder_svm(logger: Logger) -> Dict[str, Any]:
    """Example: Use SVM via Strategy with optional overrides."""
    builder = (
        VirusModelBuilder(logger=logger)
        .with_dataset()
        .load_and_prepare()
        .with_strategy(SVMStrategy(), overrides={"C": 1.0, "kernel": "rbf"})
        .train(save_model=False)
        .evaluate(verbose=True)
    )
    system = builder.build()
    return system.metrics or {}


def main() -> Dict[str, Any]:
    logger = Logger()

    logger.separator()
    logger.info("Running direct ModelTrainer flow...")
    logger.separator()
    metrics_direct = train_with_model_trainer(logger)

    logger.separator()
    logger.info("Running Builder-based flow...")
    logger.separator()
    metrics_builder = train_with_builder(logger)

    return {
        "direct_trainer": metrics_direct,
        "builder": metrics_builder,
    }


if __name__ == "__main__":
    main()
