"""
Detector module
"""
from .build_detector import (
    MLPDetector,
    LogisticRegressionDetector,
    MLPDetectorTrainer,
    evaluate_detector,
    print_evaluation_results
)

__all__ = [
    'MLPDetector',
    'LogisticRegressionDetector',
    'MLPDetectorTrainer',
    'evaluate_detector',
    'print_evaluation_results'
]




