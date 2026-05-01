"""
Intelligent E-Commerce Recommendation System
Complete Implementation with All Methods from Lectures 2-9

This is a production-ready recommendation system combining:
- Collaborative Filtering (User-Based, Item-Based, Matrix Factorization, Neural CF)
- Content-Based Methods (TF-IDF, Embedding-Based, CNN-Based, Hybrid)
- Knowledge-Based Methods (Constraint-Based, CSP, Demographic)
- Comprehensive Evaluation Metrics (Lecture 5)
"""

# Import all components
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
__author__ = "E-Commerce AI System"
__description__ = "Complete recommendation system implementation from AIE425 lectures"


# Quick-start functions
def create_and_evaluate_system(ratings_df, product_content, n_users=100, n_items=50):
    """
    Quick function to create and evaluate all recommenders
    """
    loader = DataLoader()
    
    # Create matrix
    train_df, test_df = loader.split_train_test(ratings_df, test_size=0.2)
    train_matrix = loader.create_user_item_matrix(train_df)
    
    # Initialize recommenders
    recommenders = {
        'UserBasedKNN': UserBasedKNN(k=10),
        'ItemBasedKNN': ItemBasedKNN(k=10),
        'MatrixFactorization': MatrixFactorization(k=20, max_iterations=50),
        'NeuralCF': NeuralCollaborativeFiltering(embedding_dim=32, max_iterations=20),
        'TFIDFContentBased': TFIDFContentBased(),
        'KnowledgeBasedRecommender': KnowledgeBasedRecommender()
    }
    
    # Fit all
    recommenders['UserBasedKNN'].fit(train_matrix)
    recommenders['ItemBasedKNN'].fit(train_matrix)
    recommenders['MatrixFactorization'].fit(train_matrix)
    recommenders['NeuralCF'].fit(train_matrix)
    
    # Content-based need features
    text_features = ["Product description"] * n_items
    recommenders['TFIDFContentBased'].fit(text_features, train_matrix)
    
    # Knowledge-based
    recommenders['KnowledgeBasedRecommender'].fit(product_content)
    
    # Evaluate
    evaluator = EvaluationRunner()
    results = evaluator.compare_recommenders(recommenders, test_df)
    
    return recommenders, results
