"""
Collaborative Filtering module
"""

from .algorithms import (
    UserKNNRecommender,
    CosineSimilarityRecommender,
    JaccardSimilarityRecommender,
    EuclideanDistanceRecommender,
    ManhattanDistanceRecommender,
    MatrixFactorizationRecommender,
)

from .advanced import (
    NeuralCollaborativeFiltering,
    TransformerCollaborativeFiltering,
    ProbabilisticRecommender,
    BinaryCosineSimilarityRecommender,
    MeanSquaredDifferenceRecommender,
    TanimotoSimilarityRecommender,
)

__all__ = [
    'UserKNNRecommender',
    'CosineSimilarityRecommender',
    'JaccardSimilarityRecommender',
    'EuclideanDistanceRecommender',
    'ManhattanDistanceRecommender',
    'MatrixFactorizationRecommender',
    'NeuralCollaborativeFiltering',
    'TransformerCollaborativeFiltering',
    'ProbabilisticRecommender',
    'BinaryCosineSimilarityRecommender',
    'MeanSquaredDifferenceRecommender',
    'TanimotoSimilarityRecommender',
]
