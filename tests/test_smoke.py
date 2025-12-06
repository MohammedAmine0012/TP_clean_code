import numpy as np
from sklearn.datasets import make_classification
from ml_models import LogisticRegressionClassifier, RandomForestClassifier
from workflows.model_trainer import ModelTrainer
from workflows.model_evaluator import ModelEvaluator


def test_train_and_evaluate_lr():
    X, y = make_classification(n_samples=200, n_features=10, n_informative=5,
                               n_redundant=0, n_classes=2, random_state=42)
    trainer = ModelTrainer()
    lr = LogisticRegressionClassifier()
    # Do not save to disk for the test
    trainer.train(lr, X, y, model_name="lr_test", save_model=False)

    evaluator = ModelEvaluator()
    evaluator.load(model=lr)
    metrics = evaluator.evaluate(X, y, verbose=False)

    assert set(["accuracy", "precision", "recall", "f1_score", "confusion_matrix"]).issubset(metrics.keys())


def test_train_and_evaluate_rf():
    X, y = make_classification(n_samples=200, n_features=10, n_informative=5,
                               n_redundant=0, n_classes=2, random_state=7)
    trainer = ModelTrainer()
    rf = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=7)
    trainer.train(rf, X, y, model_name="rf_test", save_model=False)

    evaluator = ModelEvaluator()
    evaluator.load(model=rf)
    metrics = evaluator.evaluate(X, y, verbose=False)

    assert set(["accuracy", "precision", "recall", "f1_score", "confusion_matrix"]).issubset(metrics.keys())
