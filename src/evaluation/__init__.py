"""
Evaluation module: LOSO evaluator and statistical tests.
"""

from src.evaluation.evaluator import LOSOEvaluator
from src.evaluation.statistical_tests import paired_ttest, wilcoxon_test, compare_methods

__all__ = [
    "LOSOEvaluator",
    "paired_ttest",
    "wilcoxon_test",
    "compare_methods",
]
