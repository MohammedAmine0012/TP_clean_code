"""
Main application entry point for the clinical prediction system.
Demonstrates the complete pipeline: training and evaluation.
"""

import sys
import os
from typing import Dict, Any, Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from workflows.model_trainer import ModelTrainer
from workflows.model_evaluator import ModelEvaluator
from ml_models import LogisticRegressionClassifier, RandomForestClassifier
from ml_models.data_loader import ClinicalDataLoader
from utils.logger import Logger
from utils.formatter import OutputFormatter
from config.constants import DISPLAY_CONSTANTS, CLASS_LABELS
from config.settings import DEFAULT_CONFIG


def load_dataset(logger: Logger) -> Tuple[ClinicalDataLoader, Any, Any]:
    """Load and prepare dataset."""
    logger.info("\n[1/4] Loading Dataset...")
    logger.subseparator()
    
    loader = ClinicalDataLoader(logger=logger)
    loader.load()
    loader.prepare()
    X, y = loader.get_features_and_target()
    feature_columns = loader.get_feature_columns()
    
    logger.info(f"\nDataset loaded with {len(X)} samples and {len(feature_columns)} features")
    return loader, X, y


def train_models(X: Any, y: Any, logger: Logger) -> Tuple[Any, Any, str, str]:
    """Train all models."""
    logger.info("\n[2/4] Training Models...")
    logger.subseparator()
    
    trainer = ModelTrainer(logger=logger)
    lr_config = DEFAULT_CONFIG['logistic_regression']
    rf_config = DEFAULT_CONFIG['random_forest']
    
    logger.info("\n>>> Training Logistic Regression Model:")
    lr_model = LogisticRegressionClassifier(**lr_config)
    lr_model_path = trainer.train(
        lr_model,
        X, y,
        model_name="logistic_regression",
        save_model=True
    )
    
    logger.info("\n>>> Training Random Forest Model:")
    rf_model = RandomForestClassifier(**rf_config)
    rf_model_path = trainer.train(
        rf_model,
        X, y,
        model_name="random_forest",
        save_model=True
    )
    
    return lr_model, rf_model, lr_model_path, rf_model_path


def evaluate_models(
    lr_model: Any,
    rf_model: Any,
    X: Any,
    y: Any,
    logger: Logger
) -> Tuple[Dict[str, Any], Dict[str, Any], ModelEvaluator, ModelEvaluator]:
    """Evaluate all models."""
    logger.info("\n[3/4] Evaluating Models...")
    logger.subseparator()
    
    logger.info("\n>>> Evaluating Logistic Regression Model:")
    evaluator_lr = ModelEvaluator(logger=logger)
    evaluator_lr.load(model=lr_model)
    lr_metrics = evaluator_lr.evaluate(X, y, verbose=True)
    
    logger.info("\n>>> Evaluating Random Forest Model:")
    evaluator_rf = ModelEvaluator(logger=logger)
    evaluator_rf.load(model=rf_model)
    rf_metrics = evaluator_rf.evaluate(X, y, verbose=True)
    
    return lr_metrics, rf_metrics, evaluator_lr, evaluator_rf


def compare_models(
    lr_metrics: Dict[str, Any],
    rf_metrics: Dict[str, Any],
    logger: Logger
) -> str:
    """Compare models and return best model name."""
    logger.info("")
    logger.separator()
    logger.info("Model Comparison Summary")
    logger.separator()
    
    formatter = OutputFormatter()
    metrics_dict = {
        'Logistic Regression': lr_metrics,
        'Random Forest': rf_metrics
    }
    logger.info("\n" + formatter.format_metrics_table(metrics_dict))
    
    best_model_name = (
        "Logistic Regression"
        if lr_metrics['accuracy'] >= rf_metrics['accuracy']
        else "Random Forest"
    )
    logger.info(f"\n>>> Best Model (by accuracy): {best_model_name}")
    
    return best_model_name


def demonstrate_predictions(
    best_evaluator: ModelEvaluator,
    X: Any,
    y: Any,
    logger: Logger
) -> None:
    """Demonstrate single patient predictions."""
    logger.info("\n[4/4] Single Patient Prediction Examples")
    logger.separator()
    
    logger.info("\nSample Predictions:")
    formatter = OutputFormatter()
    sample_size = min(DISPLAY_CONSTANTS['PREDICTION_SAMPLE_SIZE'], len(X))
    
    for i in range(sample_size):
        patient_data = X[i]
        actual_label = y[i]
        
        result = best_evaluator.predict_single(patient_data, return_proba=True)
        
        logger.info(
            formatter.format_prediction_result(
                i + 1,
                actual_label,
                result['prediction'],
                result['confidence']
            )
        )


def main() -> None:
    """Main function that orchestrates the training and evaluation pipeline."""
    logger = Logger()
    
    logger.separator()
    logger.info("Clinical Respiratory Infection Prediction System")
    logger.separator()
    
    try:
        loader, X, y = load_dataset(logger)
        lr_model, rf_model, lr_model_path, rf_model_path = train_models(X, y, logger)
        lr_metrics, rf_metrics, evaluator_lr, evaluator_rf = evaluate_models(
            lr_model, rf_model, X, y, logger
        )
        best_model_name = compare_models(lr_metrics, rf_metrics, logger)
        
        best_evaluator = (
            evaluator_lr
            if best_model_name == "Logistic Regression"
            else evaluator_rf
        )
        demonstrate_predictions(best_evaluator, X, y, logger)
        
        logger.info("")
        logger.separator()
        logger.info("Pipeline Complete!")
        logger.separator()
        logger.info("\nModels saved to:")
        logger.info(f"  - {lr_model_path}")
        logger.info(f"  - {rf_model_path}")
        logger.info("\nYou can load these models later using:")
        logger.info("  evaluator = ModelEvaluator()")
        logger.info("  evaluator.load(model_path='saved_models/...')")
        
    except Exception as e:
        logger.error(f"\nError occurred: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
