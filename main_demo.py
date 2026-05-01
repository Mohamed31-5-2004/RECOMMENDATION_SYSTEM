# -*- coding: utf-8 -*-
"""
Complete Example and Main Demonstration
End-to-end recommendation system pipeline
"""

import sys
sys.path.insert(0, '/home/rt-detection/recommendation_system')

import numpy as np
import pandas as pd
from utils.data_loader import DataLoader, DataPreprocessor
from collaborative_filtering.cf_methods import (
    UserBasedKNN, ItemBasedKNN, MatrixFactorization, NeuralCollaborativeFiltering
)
from content_based.cb_methods import (
    TFIDFContentBased, EmbeddingBasedContentBased, ImageBasedCNN, HybridContentBased
)
from knowledge_based.kb_methods import KnowledgeBasedRecommender, ConstraintSatisfactionRecommender
from evaluation.metrics import AccuracyMetrics, RankingMetrics, EvaluationRunner


def main():
    """
    Complete demonstration of E-Commerce Recommendation System
    """
    
    print("=" * 80)
    print("INTELLIGENT E-COMMERCE RECOMMENDATION SYSTEM")
    print("Complete Implementation Demo")
    print("=" * 80)
    
    # ============================================================================
    # STEP 1: DATA PREPARATION
    # ============================================================================
    print("\n[STEP 1] DATA PREPARATION")
    print("-" * 80)
    
    data_loader = DataLoader('/home/rt-detection/recommendation_system/data')
    preprocessor = DataPreprocessor()
    
    # Create synthetic data for demonstration
    print("Creating synthetic e-commerce data...")
    n_users = 100
    n_items = 50
    n_ratings = 500
    
    # Ratings data
    ratings_df = data_loader.create_synthetic_ratings_data(
        n_users=n_users,
        n_items=n_items,
        n_ratings=n_ratings
    )
    print("[OK] Created {} ratings from {} users on {} items".format(len(ratings_df), n_users, n_items))
    
    # Product features (TF-IDF style)
    product_features = data_loader.create_synthetic_product_features(
        n_items=n_items,
        n_features=10
    )
    print("[OK] Created product features: {}".format(product_features.shape))
    
    # Product content (metadata)
    product_content = data_loader.create_synthetic_product_content(n_items=n_items)
    print("[OK] Created product metadata: {}".format(product_content.shape))
    
    # Create user-item matrix
    user_item_matrix = data_loader.create_user_item_matrix(ratings_df)
    print("[OK] User-item matrix: {}".format(user_item_matrix.shape))
    
    # Split train/test
    train_df, test_df = data_loader.split_train_test(ratings_df, test_size=0.2)
    train_matrix = data_loader.create_user_item_matrix(train_df)
    print("[OK] Split data: {} train, {} test".format(len(train_df), len(test_df)))
    
    # ============================================================================
    # STEP 2: COLLABORATIVE FILTERING METHODS
    # ============================================================================
    print("\n[STEP 2] COLLABORATIVE FILTERING METHODS")
    print("-" * 80)
    
    # User-Based KNN (Lecture 2)
    print("\n2.1 User-Based Nearest Neighbor (Lecture 2)")
    ub_knn = UserBasedKNN(k=10, similarity_metric='pearson')
    ub_knn.fit(train_matrix)
    user_recs = ub_knn.predict(user_id=0, n_recommendations=5)
    print("[OK] Fitted UserBasedKNN")
    print("    Top 5 recommendations for user 0: {}".format(user_recs))
    
    # Item-Based KNN (Lectures 3-4)
    print("\n2.2 Item-Based Nearest Neighbor (Lectures 3-4)")
    ib_knn = ItemBasedKNN(k=10, similarity_metric='cosine')
    ib_knn.fit(train_matrix)
    item_recs = ib_knn.predict(user_id=0, n_recommendations=5)
    print("[OK] Fitted ItemBasedKNN")
    print("    Top 5 recommendations for user 0: {}".format(item_recs))
    
    # Matrix Factorization (Lecture 6)
    print("\n2.3 Matrix Factorization with SGD (Lecture 6)")
    mf = MatrixFactorization(k=20, alpha=0.01, lambda_reg=0.1, max_iterations=50, verbose=False)
    mf.fit(train_matrix)
    mf_recs = mf.predict(user_id=0, n_recommendations=5)
    print("[OK] Fitted MatrixFactorization")
    print("    Top 5 recommendations for user 0: {}".format(mf_recs))
    
    # Neural Collaborative Filtering (Lecture 7)
    print("\n2.4 Neural Collaborative Filtering (Lecture 7)")
    ncf = NeuralCollaborativeFiltering(embedding_dim=32, max_iterations=20, verbose=False)
    ncf.fit(train_matrix)
    ncf_recs = ncf.predict(user_id=0, n_recommendations=5)
    print("[OK] Fitted NeuralCollaborativeFiltering")
    print("    Top 5 recommendations for user 0: {}".format(ncf_recs))
    
    # ============================================================================
    # STEP 3: CONTENT-BASED METHODS
    # ============================================================================
    print("\n[STEP 3] CONTENT-BASED METHODS")
    print("-" * 80)
    
    # Create text features for demo
    text_features = ["Product {}: electronics smartphone camera quality {}".format(i, i % 5) 
                    for i in range(n_items)]
    
    # TF-IDF Content-Based (Lecture 8)
    print("\n3.1 TF-IDF Vector Space Model (Lecture 8)")
    tfidf_cb = TFIDFContentBased()
    tfidf_cb.fit(text_features, train_matrix)
    tfidf_recs = tfidf_cb.predict(user_id=0, n_recommendations=5)
    print("[OK] Fitted TFIDFContentBased")
    print("    Top 5 recommendations for user 0: {}".format(tfidf_recs))
    
    # Embedding-Based Content (Lecture 8-9)
    print("\n3.2 Embedding-Based Neural Content Recommendation (Lecture 8-9)")
    emb_cb = EmbeddingBasedContentBased(embedding_dim=32, max_iterations=20)
    emb_cb.fit(product_features.iloc[:, 1:].values, train_matrix)
    emb_recs = emb_cb.predict(user_id=0, n_recommendations=5)
    print("[OK] Fitted EmbeddingBasedContentBased")
    print("    Top 5 recommendations for user 0: {}".format(emb_recs))
    
    # Image-Based CNN (Lecture 9)
    print("\n3.3 CNN-Based Visual Recommendation (Lecture 9)")
    visual_features = np.random.rand(n_items, 64)
    visual_features = visual_features / (np.linalg.norm(visual_features, axis=1, keepdims=True) + 1e-8)
    
    cnn_rec = ImageBasedCNN(visual_dim=64)
    cnn_rec.fit(train_matrix, visual_features)
    cnn_recs = cnn_rec.predict(user_id=0, n_recommendations=5)
    print("[OK] Fitted ImageBasedCNN")
    print("    Top 5 recommendations for user 0: {}".format(cnn_recs))
    
    # Hybrid Content-Based
    print("\n3.4 Hybrid Content-Based (Text + Visual)")
    hybrid_cb = HybridContentBased(text_weight=0.6, visual_weight=0.4)
    hybrid_cb.fit(text_features, train_matrix, visual_features)
    hybrid_recs = hybrid_cb.predict(user_id=0, n_recommendations=5)
    print("[OK] Fitted HybridContentBased")
    print("    Top 5 recommendations for user 0: {}".format(hybrid_recs))
    
    # ============================================================================
    # STEP 4: KNOWLEDGE-BASED METHODS
    # ============================================================================
    print("\n[STEP 4] KNOWLEDGE-BASED METHODS")
    print("-" * 80)
    
    # Knowledge-Based Recommender
    print("\n4.1 Constraint-Based Knowledge Recommender")
    kb_rec = KnowledgeBasedRecommender()
    kb_rec.fit(product_content)
    
    # Set user constraints
    kb_constraints = {
        'category': 'Electronics',
        'price': (100, 400),
        'rating_avg': 3.5
    }
    kb_rec.set_user_constraints(user_id=0, constraints=kb_constraints)
    kb_recs = kb_rec.predict(user_id=0, n_recommendations=5)
    print("[OK] Fitted KnowledgeBasedRecommender")
    print("    Constraints: {}".format(kb_constraints))
    print("    Top 5 recommendations for user 0: {}".format(kb_recs))
    
    # CSP-Based Recommender
    print("\n4.2 Constraint Satisfaction Problem Recommender")
    csp_rec = ConstraintSatisfactionRecommender()
    csp_rec.fit(product_content)
    
    # Add constraints
    csp_rec.add_must_have_constraint(user_id=0, attribute='category', value='Electronics')
    csp_rec.add_numeric_constraint(user_id=0, attribute='price', min_val=100, max_val=400)
    csp_rec.add_prefer_constraint(user_id=0, attribute='rating_avg', value=4.0, weight=1.0)
    
    csp_recs = csp_rec.predict(user_id=0, n_recommendations=5)
    print("[OK] Fitted ConstraintSatisfactionRecommender")
    print("    Top 5 recommendations for user 0: {}".format(csp_recs))
    
    # ============================================================================
    # STEP 5: EVALUATION
    # ============================================================================
    print("\n[STEP 5] EVALUATION METRICS (Lecture 5)")
    print("-" * 80)
    
    evaluator = EvaluationRunner()
    
    recommenders = {
        'UserBasedKNN': ub_knn,
        'ItemBasedKNN': ib_knn,
        'MatrixFactorization': mf,
        'NeuralCF': ncf,
        'TFIDFContentBased': tfidf_cb,
        'EmbeddingContentBased': emb_cb,
        'ImageBasedCNN': cnn_rec,
    }
    
    print("\nEvaluating recommenders on test set...")
    results = evaluator.compare_recommenders(recommenders, test_df, n_recommendations=10)
    
    print("\nEvaluation Results:")
    print(results.round(4))
    
    # ============================================================================
    # STEP 6: INDIVIDUAL METRICS DEMONSTRATION
    # ============================================================================
    print("\n[STEP 6] INDIVIDUAL METRIC EXAMPLES")
    print("-" * 80)
    
    # Example for a single user
    user_id = 0
    test_user = test_df[test_df['user_id'] == user_id]
    true_items = set(test_user['item_id'].values)
    
    recommendations = ub_knn.predict(user_id, n_recommendations=10)
    rec_items = [item_id for item_id, _ in recommendations]
    
    if len(true_items) > 0 and len(rec_items) > 0:
        print("\nUser {} Metrics:".format(user_id))
        print("  True items in test: {}".format(true_items))
        print("  Recommended items: {}".format(rec_items[:5]))
        
        p10 = RankingMetrics.precision_at_k(true_items, rec_items, 10)
        r10 = RankingMetrics.recall_at_k(true_items, rec_items, 10)
        ndcg10 = RankingMetrics.ndcg_at_k(true_items, rec_items, 10)
        
        print("  Precision@10: {:.4f}".format(p10))
        print("  Recall@10: {:.4f}".format(r10))
        print("  NDCG@10: {:.4f}".format(ndcg10))
    
    # ============================================================================
    # STEP 7: SYSTEM SUMMARY
    # ============================================================================
    print("\n" + "=" * 80)
    print("IMPLEMENTATION SUMMARY")
    print("=" * 80)
    
    summary = {
        'Collaborative Filtering Methods': [
            'User-Based KNN (Lecture 2)',
            'Item-Based KNN (Lectures 3-4)',
            'Matrix Factorization (Lecture 6)',
            'Neural Collaborative Filtering (Lecture 7)'
        ],
        'Content-Based Methods': [
            'TF-IDF Vector Space Model (Lecture 8)',
            'Embedding-Based Neural Network (Lecture 8-9)',
            'CNN-Based Visual Recommendation (Lecture 9)',
            'Hybrid Content-Based (Text + Visual)'
        ],
        'Knowledge-Based Methods': [
            'Constraint-Based Recommender',
            'Constraint Satisfaction Problem Solver',
            'Demographic-Based Recommender'
        ],
        'Evaluation Metrics (Lecture 5)': [
            'Accuracy: MAE, RMSE, MAPE',
            'Ranking: Precision@k, Recall@k, NDCG@k, MAP@k',
            'Diversity: Catalog Coverage, Novelty, Gini Index',
            'User Satisfaction: Hit Rate, Reciprocal Rank'
        ]
    }
    
    for category, methods in summary.items():
        print("\n{}:".format(category))
        for method in methods:
            print("  [+] {}".format(method))
    
    print("\n" + "=" * 80)
    print("Implementation complete! All systems operational.")
    print("=" * 80)
    
    return {
        'data': (ratings_df, train_df, test_df, train_matrix),
        'recommenders': recommenders,
        'results': results
    }


if __name__ == '__main__':
    system_data = main()
