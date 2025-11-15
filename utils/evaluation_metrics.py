"""
Metrics module for model evaluation.
Provides functions for calculating classification metrics.
"""

import numpy as np
from typing import Dict, Any, Union, List
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    confusion_matrix, 
    classification_report,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)


def calculate_accuracy(y_true: Union[np.ndarray, List], y_pred: Union[np.ndarray, List]) -> float:
    """
    Calculate accuracy score.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
    
    Returns:
        Accuracy score (0-1)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(accuracy_score(y_true, y_pred))


def calculate_precision(y_true: Union[np.ndarray, List], y_pred: Union[np.ndarray, List]) -> float:
    """
    Calculate precision score.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
    
    Returns:
        Precision score (0-1)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(precision_score(y_true, y_pred, zero_division=0))


def calculate_recall(y_true: Union[np.ndarray, List], y_pred: Union[np.ndarray, List]) -> float:
    """
    Calculate recall score.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
    
    Returns:
        Recall score (0-1)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(recall_score(y_true, y_pred, zero_division=0))


def calculate_f1_score(y_true: Union[np.ndarray, List], y_pred: Union[np.ndarray, List]) -> float:
    """
    Calculate F1 score.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
    
    Returns:
        F1 score (0-1)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(f1_score(y_true, y_pred, zero_division=0))


def calculate_confusion_matrix(y_true: Union[np.ndarray, List], 
                              y_pred: Union[np.ndarray, List]) -> np.ndarray:
    """
    Calculate confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
    
    Returns:
        Confusion matrix as numpy array
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return confusion_matrix(y_true, y_pred)


def calculate_roc_auc(y_true: Union[np.ndarray, List], 
                      y_proba: Union[np.ndarray, List]) -> float:
    """
    Calculate ROC AUC score.
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities for positive class (shape: n_samples or n_samples, 2)
    
    Returns:
        ROC AUC score (0-1)
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    
    if y_proba.ndim == 2 and y_proba.shape[1] == 2:
        y_proba = y_proba[:, 1]
    
    return float(roc_auc_score(y_true, y_proba))


def calculate_average_precision(y_true: Union[np.ndarray, List], 
                                y_proba: Union[np.ndarray, List]) -> float:
    """
    Calculate Average Precision (AP) score.
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities for positive class (shape: n_samples or n_samples, 2)
    
    Returns:
        Average Precision score (0-1)
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    
    if y_proba.ndim == 2 and y_proba.shape[1] == 2:
        y_proba = y_proba[:, 1]
    
    return float(average_precision_score(y_true, y_proba))


def calculate_all_metrics(y_true: Union[np.ndarray, List], 
                          y_pred: Union[np.ndarray, List],
                          y_proba: Union[np.ndarray, List] = None) -> Dict[str, Any]:
    """
    Calculate all classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Optional predicted probabilities for positive class
    
    Returns:
        Dictionary containing all metrics
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    metrics = {
        'accuracy': calculate_accuracy(y_true, y_pred),
        'precision': calculate_precision(y_true, y_pred),
        'recall': calculate_recall(y_true, y_pred),
        'f1_score': calculate_f1_score(y_true, y_pred),
        'confusion_matrix': calculate_confusion_matrix(y_true, y_pred).tolist(),
    }
    
    if y_proba is not None:
        try:
            metrics['roc_auc'] = calculate_roc_auc(y_true, y_proba)
            metrics['average_precision'] = calculate_average_precision(y_true, y_proba)
        except Exception as e:
            metrics['roc_auc'] = None
            metrics['average_precision'] = None
    
    return metrics


def print_metrics(y_true: Union[np.ndarray, List], 
                  y_pred: Union[np.ndarray, List],
                  target_names: List[str] = None):
    """
    Print detailed classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        target_names: Optional list of class names for report
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    metrics = calculate_all_metrics(y_true, y_pred)
    
    print(f"\n{'='*60}")
    print("Classification Metrics")
    print(f"{'='*60}")
    print(f"\nAccuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1_score']:.4f}")
    
    print(f"\nConfusion Matrix:")
    cm = np.array(metrics['confusion_matrix'])
    print(f"                 Predicted")
    if target_names and len(target_names) == 2:
        print(f"                 {target_names[0]:<10} {target_names[1]:<10}")
        print(f"Actual {target_names[0]:<10} {cm[0][0]:4d}       {cm[0][1]:4d}")
        print(f"       {target_names[1]:<10} {cm[1][0]:4d}       {cm[1][1]:4d}")
    else:
        print(f"                 No    Yes")
        print(f"Actual No    {cm[0][0]:4d}  {cm[0][1]:4d}")
        print(f"       Yes   {cm[1][0]:4d}  {cm[1][1]:4d}")
    
    print(f"\nClassification Report:")
    if target_names:
        print(classification_report(y_true, y_pred, target_names=target_names))
    else:
        print(classification_report(y_true, y_pred))
    print(f"{'='*60}")


def get_classification_report(y_true: Union[np.ndarray, List], 
                              y_pred: Union[np.ndarray, List],
                              target_names: List[str] = None) -> str:
    """
    Get classification report as a string.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        target_names: Optional list of class names
    
    Returns:
        Classification report as string
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    if target_names:
        return classification_report(y_true, y_pred, target_names=target_names)
    else:
        return classification_report(y_true, y_pred)


def compare_models(metrics_dict: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compare multiple models based on their metrics.
    
    Args:
        metrics_dict: Dictionary where keys are model names and values are metric dictionaries
                     Example: {'model1': {'accuracy': 0.95, ...}, 'model2': {...}}
    
    Returns:
        Dictionary with comparison results and best model for each metric
    """
    if not metrics_dict:
        raise ValueError("metrics_dict cannot be empty")
    
    comparison = {
        'models': list(metrics_dict.keys()),
        'best_by_metric': {}
    }
    
    metric_names = list(metrics_dict[list(metrics_dict.keys())[0]].keys())
    
    for metric_name in metric_names:
        if metric_name == 'confusion_matrix':
            continue
        
        best_value = None
        best_model = None
        
        for model_name, metrics in metrics_dict.items():
            value = metrics.get(metric_name)
            if value is not None:
                if best_value is None or value > best_value:
                    best_value = value
                    best_model = model_name
        
        if best_model:
            comparison['best_by_metric'][metric_name] = {
                'model': best_model,
                'value': best_value
            }
    
    return comparison


def print_model_comparison(metrics_dict: Dict[str, Dict[str, Any]]):
    """
    Print a formatted comparison table of multiple models.
    
    Args:
        metrics_dict: Dictionary where keys are model names and values are metric dictionaries
    """
    if not metrics_dict:
        print("No models to compare.")
        return
    
    metric_names = ['accuracy', 'precision', 'recall', 'f1_score']
    
    model_names = list(metrics_dict.keys())
    print(f"\n{'='*70}")
    print("Model Comparison Summary")
    print(f"{'='*70}")
    
    header = f"{'Metric':<15}"
    for model_name in model_names:
        header += f" {model_name:<25}"
    print(header)
    print("-" * 70)
    
    for metric_name in metric_names:
        row = f"{metric_name.capitalize():<15}"
        for model_name in model_names:
            value = metrics_dict[model_name].get(metric_name, None)
            if value is not None:
                row += f" {value:<25.4f}"
            else:
                row += f" {'N/A':<25}"
        print(row)
    
    comparison = compare_models(metrics_dict)
    print(f"\n{'='*70}")
    print("Best Models by Metric:")
    print("-" * 70)
    for metric_name, info in comparison['best_by_metric'].items():
        print(f"  {metric_name.capitalize()}: {info['model']} ({info['value']:.4f})")
    print(f"{'='*70}")


if __name__ == "__main__":
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    
    X, y = make_classification(n_samples=1000, n_features=20, n_classes=2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    lr = LogisticRegression(random_state=42)
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_proba = lr.predict_proba(X_test)
    
    rf = RandomForestClassifier(random_state=42)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_proba = rf.predict_proba(X_test)
    
    print("Logistic Regression Metrics:")
    print_metrics(y_test, lr_pred, target_names=['Class 0', 'Class 1'])
    
    print("\n\nRandom Forest Metrics:")
    print_metrics(y_test, rf_pred, target_names=['Class 0', 'Class 1'])
    
    metrics_dict = {
        'Logistic Regression': calculate_all_metrics(y_test, lr_pred, lr_proba),
        'Random Forest': calculate_all_metrics(y_test, rf_pred, rf_proba)
    }
    print_model_comparison(metrics_dict)

