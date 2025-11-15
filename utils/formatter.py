"""
Output formatting utilities.
"""

from typing import Dict, Any, List
import numpy as np
from config.constants import DISPLAY_CONSTANTS, CLASS_LABELS


class OutputFormatter:
    """Formatter for model evaluation outputs."""
    
    @staticmethod
    def format_metrics_table(metrics_dict: Dict[str, Dict[str, float]]) -> str:
        """Format metrics comparison table."""
        if not metrics_dict:
            return "No models to compare."
        
        model_names = list(metrics_dict.keys())
        metric_names = ['accuracy', 'precision', 'recall', 'f1_score']
        
        lines = []
        lines.append("Model Comparison Summary")
        lines.append("=" * DISPLAY_CONSTANTS['SEPARATOR_LENGTH'])
        lines.append("")
        
        header = f"{'Metric':<15}"
        for model_name in model_names:
            header += f" {model_name:<25}"
        lines.append(header)
        lines.append("-" * DISPLAY_CONSTANTS['SEPARATOR_LENGTH'])
        
        for metric_name in metric_names:
            row = f"{metric_name.capitalize():<15}"
            for model_name in model_names:
                value = metrics_dict[model_name].get(metric_name, None)
                if value is not None:
                    row += f" {value:<25.4f}"
                else:
                    row += f" {'N/A':<25}"
            lines.append(row)
        
        return "\n".join(lines)
    
    @staticmethod
    def format_confusion_matrix(cm: np.ndarray) -> str:
        """Format confusion matrix for display."""
        lines = []
        lines.append("Confusion Matrix:")
        lines.append("                 Predicted")
        lines.append("                 No    Yes")
        lines.append(f"Actual No    {cm[0][0]:4d}  {cm[0][1]:4d}")
        lines.append(f"       Yes   {cm[1][0]:4d}  {cm[1][1]:4d}")
        return "\n".join(lines)
    
    @staticmethod
    def format_prediction_result(
        patient_id: int,
        actual: int,
        predicted: int,
        confidence: float
    ) -> str:
        """Format single prediction result."""
        actual_label = CLASS_LABELS['NAMES'][actual]
        predicted_label = CLASS_LABELS['NAMES'][predicted]
        is_correct = "✓" if predicted == actual else "✗"
        
        return (
            f"\nPatient {patient_id}:\n"
            f"  Actual: {actual_label}\n"
            f"  Predicted: {predicted_label}\n"
            f"  Confidence: {confidence:.4f}\n"
            f"  Correct: {is_correct}"
        )

