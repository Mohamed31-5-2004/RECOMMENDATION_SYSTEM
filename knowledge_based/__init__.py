"""
Knowledge-based recommendation module
"""

from .algorithms import (
    RuleBasedRecommender,
    ConstraintBasedRecommender,
    HybridConstraintRecommender,
    CritiquingRecommender,
)

__all__ = [
    'RuleBasedRecommender',
    'ConstraintBasedRecommender',
    'HybridConstraintRecommender',
    'CritiquingRecommender',
]
