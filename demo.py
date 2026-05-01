#!/usr/bin/env python3
"""
Demo script for the Recommendation System
Tests all algorithms and displays recommendations
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.data_loader import DataLoader
import pandas as pd
import numpy as np

# Import all recommendation algorithms
from collaborative import (
    UserKNNRecommender, CosineSimilarityRecommender, JaccardSimilarityRecommender,
    EuclideanDistanceRecommender, ManhattanDistanceRecommender,
    MatrixFactorizationRecommender, NeuralCollaborativeFiltering,
    TransformerCollaborativeFiltering, ProbabilisticRecommender,
    BinaryCosineSimilarityRecommender, MeanSquaredDifferenceRecommender,
    TanimotoSimilarityRecommender
)

from content_based import (
    TFIDFEmbeddingRecommender, EmbeddingDNNCNNRecommender,
    CategoryBasedRecommender, HybridContentRecommender
)

from knowledge_based import (
    RuleBasedRecommender, ConstraintBasedRecommender,
    HybridConstraintRecommender
)


class RecommendationDemo:
    """Demo class for testing recommendation systems"""
    
    def __init__(self):
        """Initialize demo."""
        print("Loading datasets...")
        self.loader = DataLoader(data_dir='datasets')
        self.products, self.users, self.ratings, self.prefs, self.reviews = \
            self.loader.load_all_datasets()
        
        self.user_item_matrix = self.loader.get_user_item_matrix().values
        self.product_features = self.loader.get_product_features()
        
        print(f"✓ Loaded {len(self.products)} products, {len(self.users)} users")
        print(f"✓ {len(self.ratings)} ratings available\n")
    
    def demo_dataset_stats(self):
        """Display dataset statistics."""
        print("=" * 60)
        print("DATASET STATISTICS")
        print("=" * 60)
        
        stats = self.loader.get_dataset_statistics()
        for key, value in stats.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")
        
        print("\n" + "=" * 60 + "\n")
    
    def demo_collaborative_filtering(self, user_id: int = 0, n_recs: int = 5):
        """Demo all collaborative filtering methods."""
        print("=" * 60)
        print("COLLABORATIVE FILTERING RECOMMENDATIONS")
        print("=" * 60)
        
        methods = {
            "User KNN": UserKNNRecommender(self.user_item_matrix, k=10),
            "Cosine Similarity": CosineSimilarityRecommender(self.user_item_matrix),
            "Jaccard Similarity": JaccardSimilarityRecommender(self.user_item_matrix),
            "Euclidean Distance": EuclideanDistanceRecommender(self.user_item_matrix),
            "Manhattan Distance": ManhattanDistanceRecommender(self.user_item_matrix),
            "Matrix Factorization": MatrixFactorizationRecommender(self.user_item_matrix, n_factors=20),
            "Neural CF": NeuralCollaborativeFiltering(self.user_item_matrix, embedding_dim=32),
            "Transformer CF": TransformerCollaborativeFiltering(self.user_item_matrix),
            "Probabilistic": ProbabilisticRecommender(self.user_item_matrix),
            "Binary Cosine": BinaryCosineSimilarityRecommender(self.user_item_matrix),
            "Mean Squared Diff": MeanSquaredDifferenceRecommender(self.user_item_matrix),
            "Tanimoto": TanimotoSimilarityRecommender(self.user_item_matrix),
        }
        
        for method_name, recommender in methods.items():
            try:
                print(f"\n📊 {method_name}")
                print("-" * 40)
                
                # Fit if needed
                if hasattr(recommender, 'fit'):
                    if method_name == "Neural CF":
                        recommender.fit(epochs=3)
                    else:
                        recommender.fit()
                
                # Get recommendations
                recs = recommender.predict(user_id, n_recommendations=n_recs)
                
                for idx, (product_id, score) in enumerate(recs, 1):
                    if product_id < len(self.products):
                        product = self.products.iloc[product_id]
                        print(f"  {idx}. {product['product_name'][:40]:40} | Score: {score:.3f}")
                
                print(f"✓ {method_name} completed")
            
            except Exception as e:
                print(f"✗ {method_name} failed: {str(e)[:50]}")
        
        print("\n" + "=" * 60 + "\n")
    
    def demo_content_based(self, n_recs: int = 5):
        """Demo content-based methods."""
        print("=" * 60)
        print("CONTENT-BASED RECOMMENDATIONS")
        print("=" * 60)
        
        descriptions = self.products['description'].tolist()
        
        methods = {
            "TF-IDF Embedding": TFIDFEmbeddingRecommender(self.product_features, descriptions),
            "CNN Embedding": EmbeddingDNNCNNRecommender(self.product_features),
            "Category-Based": CategoryBasedRecommender(
                pd.Categorical(self.products['category']).codes,
                self.products['price'].values,
                self.products['rating'].values
            ),
            "Hybrid Content": HybridContentRecommender(
                self.product_features,
                pd.Categorical(self.products['category']).codes,
                self.products['price'].values,
                self.products['rating'].values
            )
        }
        
        for method_name, recommender in methods.items():
            try:
                print(f"\n📋 {method_name}")
                print("-" * 40)
                
                # Get recommendations
                if method_name == "TF-IDF Embedding" or method_name == "CNN Embedding":
                    liked_items = [0, 5, 10]  # Sample liked items
                    recs = recommender.predict(user_id=0, liked_items=liked_items, 
                                             n_recommendations=n_recs)
                elif method_name == "Category-Based":
                    recs = recommender.predict(
                        user_category_preference=0,
                        user_price_range=(100, 1000),
                        n_recommendations=n_recs
                    )
                else:
                    prefs = {'preferred_category': 'Electronics', 'price_range': (100, 1000)}
                    recs = recommender.predict(preferences=prefs, n_recommendations=n_recs)
                
                for idx, (product_id, score) in enumerate(recs, 1):
                    if product_id < len(self.products):
                        product = self.products.iloc[product_id]
                        print(f"  {idx}. {product['product_name'][:40]:40} | Score: {score:.3f}")
                
                print(f"✓ {method_name} completed")
            
            except Exception as e:
                print(f"✗ {method_name} failed: {str(e)[:50]}")
        
        print("\n" + "=" * 60 + "\n")
    
    def demo_knowledge_based(self, n_recs: int = 5):
        """Demo knowledge-based methods."""
        print("=" * 60)
        print("KNOWLEDGE-BASED RECOMMENDATIONS")
        print("=" * 60)
        
        methods = {
            "Rule-Based": RuleBasedRecommender(self.products, self.users),
            "Constraint-Based": ConstraintBasedRecommender(self.products),
            "Hybrid Constraint": HybridConstraintRecommender(self.products, self.users),
        }
        
        for method_name, recommender in methods.items():
            try:
                print(f"\n🧠 {method_name}")
                print("-" * 40)
                
                if method_name == "Rule-Based":
                    recs = recommender.predict(n_recommendations=n_recs)
                elif method_name == "Constraint-Based":
                    constraints = {
                        'category': 'Electronics',
                        'price_max': 1000,
                        'rating_min': 3.5,
                        'in_stock': True
                    }
                    recs = recommender.predict(constraints=constraints, 
                                            n_recommendations=n_recs)
                else:
                    constraints = {'category': 'Electronics', 'price_max': 1000}
                    recs = recommender.predict(constraints=constraints, 
                                            n_recommendations=n_recs)
                
                for idx, (product_id, score) in enumerate(recs, 1):
                    if product_id < len(self.products):
                        product = self.products.iloc[product_id]
                        print(f"  {idx}. {product['product_name'][:40]:40} | Score: {score:.3f}")
                
                print(f"✓ {method_name} completed")
            
            except Exception as e:
                print(f"✗ {method_name} failed: {str(e)[:50]}")
        
        print("\n" + "=" * 60 + "\n")
    
    def demo_user_profile(self, user_id: int = 0):
        """Display user profile."""
        print("=" * 60)
        print("USER PROFILE")
        print("=" * 60)
        
        user = self.loader.get_user_profile(f"USER_{user_id:04d}")
        
        if user:
            for key, value in user.items():
                if isinstance(value, (int, float)):
                    print(f"  {key}: {value}")
                else:
                    print(f"  {key}: {value}")
        
        print("\n" + "=" * 60 + "\n")
    
    def demo_product_catalog(self, n_products: int = 10):
        """Display product catalog sample."""
        print("=" * 60)
        print("PRODUCT CATALOG SAMPLE")
        print("=" * 60)
        
        sample = self.products.head(n_products)
        
        for idx, (_, product) in enumerate(sample.iterrows(), 1):
            print(f"\n{idx}. {product['product_name']}")
            print(f"   Category: {product['category']}")
            print(f"   Brand: {product['brand']}")
            print(f"   Price: ${product['price']:.2f}")
            print(f"   Rating: {product['rating']:.1f}/5")
            print(f"   Stock: {product['stock_quantity']}")
        
        print("\n" + "=" * 60 + "\n")
    
    def run_full_demo(self):
        """Run all demos."""
        print("\n")
        print("🎯 " * 20)
        print("E-COMMERCE RECOMMENDATION SYSTEM - FULL DEMO")
        print("🎯 " * 20)
        print("\n")
        
        # Show dataset info
        self.demo_dataset_stats()
        
        # Show product catalog
        self.demo_product_catalog(n_products=5)
        
        # Show user profile
        self.demo_user_profile(user_id=0)
        
        # Run all recommendation methods
        self.demo_collaborative_filtering(user_id=0, n_recs=3)
        self.demo_content_based(n_recs=3)
        self.demo_knowledge_based(n_recs=3)
        
        print("\n")
        print("✅ " * 20)
        print("DEMO COMPLETED SUCCESSFULLY!")
        print("✅ " * 20)
        print("\n🚀 To start the Streamlit app, run:")
        print("   python3 -m streamlit run app.py\n")


def main():
    """Main entry point."""
    try:
        demo = RecommendationDemo()
        demo.run_full_demo()
    
    except KeyboardInterrupt:
        print("\n\n⛔ Demo interrupted by user")
    
    except Exception as e:
        print(f"\n❌ Error during demo: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
