"""
Recommendation System Package
Complete E-Commerce Recommendation System Implementation
"""

from utils.data_loader import DataLoader, DataPreprocessor
from utils.base_recommender import BaseRecommender, SimilarityMetrics, PredictionAggregator

from collaborative_filtering.cf_methods import (
    UserBasedKNN,
    ItemBasedKNN,
    MatrixFactorization,
    NeuralCollaborativeFiltering
)

from content_based.cb_methods import (
    TFIDFContentBased,
    EmbeddingBasedContentBased,
    ImageBasedCNN,
    HybridContentBased
)

from knowledge_based.kb_methods import (
    KnowledgeBasedRecommender,
    ConstraintSatisfactionRecommender,
    DemographicRecommender
)

from evaluation.metrics import (
    AccuracyMetrics,
    RankingMetrics,
    DiversityMetrics,
    UserSatisfactionMetrics,
    EvaluationRunner
)

__version__ = "1.0.0"
__all__ = [
    # Utilities
    'DataLoader',
    'DataPreprocessor',
    'BaseRecommender',
    'SimilarityMetrics',
    'PredictionAggregator',
    # Collaborative Filtering
    'UserBasedKNN',
    'ItemBasedKNN',
    'MatrixFactorization',
    'NeuralCollaborativeFiltering',
    # Content-Based
    'TFIDFContentBased',
    'EmbeddingBasedContentBased',
    'ImageBasedCNN',
    'HybridContentBased',
    # Knowledge-Based
    'KnowledgeBasedRecommender',
    'ConstraintSatisfactionRecommender',
    'DemographicRecommender',
    # Evaluation
    'AccuracyMetrics',
    'RankingMetrics',
    'DiversityMetrics',
    'UserSatisfactionMetrics',
    'EvaluationRunner'
]
