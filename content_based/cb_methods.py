"""
Content-Based Recommendation Methods
From Lectures 8, 9
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from utils.base_recommender import BaseRecommender, SimilarityMetrics


class TFIDFContentBased(BaseRecommender):
    """
    Content-Based Recommendation using TF-IDF Vector Space Model
    From Lecture 8
    
    Algorithm:
    1. Represent items as TF-IDF vectors from text features (description, category, etc.)
    2. Build user profile as weighted average of rated items
    3. Score unrated items based on similarity to user profile
    
    Formula:
    - TF-IDF(t,d) = TF(t,d) * log(N/DF(t))
    - User_Profile_u = Σ(rating_ui * item_profile_i) / Σ(rating_ui)
    - Score(u,i) = cosine_similarity(user_profile_u, item_profile_i)
    """
    
    def __init__(self, min_df: int = 1, max_df: float = 0.95):
        super().__init__("TFIDFContentBased")
        self.min_df = min_df
        self.max_df = max_df
        
        self.vectorizer = None
        self.item_profiles = None  # TF-IDF vectors for items
        self.user_item_matrix = None
        self.n_users = 0
        self.n_items = 0
    
    def fit(self, item_features: List[str], user_item_matrix: np.ndarray):
        """
        Train content-based recommender
        
        Args:
            item_features: List of text descriptions for each item
            user_item_matrix: User-item rating matrix
        """
        self.user_item_matrix = user_item_matrix.copy()
        self.n_users, self.n_items = user_item_matrix.shape
        
        # Create TF-IDF vectors from item features
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            min_df=self.min_df,
            max_df=self.max_df,
            ngram_range=(1, 2)
        )
        
        # Fit on item features
        self.item_profiles = self.vectorizer.fit_transform(item_features).toarray()
        
        self.is_fitted = True
    
    def _get_user_profile(self, user_id: int) -> np.ndarray:
        """
        Build user profile as weighted average of rated items
        Formula: user_profile_u = Σ(rating_ui * item_profile_i) / Σ(rating_ui)
        """
        user_ratings = self.user_item_matrix[user_id]
        
        # Get indices of rated items
        rated_items = np.where(user_ratings > 0)[0]
        
        if len(rated_items) == 0:
            # Return zero profile if user has no ratings
            return np.zeros(self.item_profiles.shape[1])
        
        # Weighted average profile
        user_profile = np.zeros(self.item_profiles.shape[1])
        rating_sum = 0
        
        for item_id in rated_items:
            rating = user_ratings[item_id]
            user_profile += rating * self.item_profiles[item_id]
            rating_sum += rating
        
        if rating_sum > 0:
            user_profile /= rating_sum
        
        return user_profile
    
    def predict(self, user_id: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """
        Recommend items based on content similarity to user profile
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")
        
        # Get user profile
        user_profile = self._get_user_profile(user_id)
        
        if np.allclose(user_profile, 0):
            # Cold start: return random items
            scores = np.random.rand(self.n_items)
        else:
            # Score all items based on similarity to user profile
            scores = np.array([
                SimilarityMetrics.cosine_similarity(user_profile, self.item_profiles[i])
                for i in range(self.n_items)
            ])
        
        # Get unrated items
        user_ratings = self.user_item_matrix[user_id]
        unrated_mask = user_ratings == 0
        
        # Create recommendation list
        predictions = [(i, scores[i]) for i in range(self.n_items) if unrated_mask[i]]
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        return predictions[:n_recommendations]


class EmbeddingBasedContentBased(BaseRecommender):
    """
    Embedding-Based Content Recommendation using Neural Networks
    From Lecture 8-9
    
    Algorithm:
    1. Learn item embeddings from features
    2. Learn user embeddings from their rated items
    3. Score items based on embedding similarity
    """
    
    def __init__(self, embedding_dim: int = 32, alpha: float = 0.01, 
                 max_iterations: int = 50):
        super().__init__(f"EmbeddingContentBased(dim={embedding_dim})")
        
        self.embedding_dim = embedding_dim
        self.alpha = alpha
        self.max_iterations = max_iterations
        
        self.item_embeddings = None
        self.feature_weights = None
        self.user_item_matrix = None
        self.item_features = None
        self.n_users = 0
        self.n_items = 0
        self.n_features = 0
    
    def fit(self, item_features: np.ndarray, user_item_matrix: np.ndarray):
        """
        Train embedding-based recommender
        
        Args:
            item_features: (n_items, n_features) feature matrix
            user_item_matrix: (n_users, n_items) rating matrix
        """
        self.n_items, self.n_features = item_features.shape
        self.n_users = user_item_matrix.shape[0]
        self.item_features = item_features.copy()
        self.user_item_matrix = user_item_matrix.copy()
        
        # Initialize item embeddings and feature weights
        np.random.seed(42)
        self.item_embeddings = np.random.normal(0, 0.01, (self.n_items, self.embedding_dim))
        self.feature_weights = np.random.normal(0, 0.01, (self.n_features, self.embedding_dim))
        
        # Training: learn to predict ratings
        rated_pairs = []
        for u in range(self.n_users):
            for i in range(self.n_items):
                if user_item_matrix[u, i] > 0:
                    rated_pairs.append((u, i, user_item_matrix[u, i]))
        
        # SGD iterations
        for iteration in range(self.max_iterations):
            np.random.shuffle(rated_pairs)
            
            for u, i, rating in rated_pairs:
                # Get user profile as average of rated item embeddings
                user_rated_items = np.where(user_item_matrix[u] > 0)[0]
                if len(user_rated_items) > 0:
                    user_profile = np.mean(self.item_embeddings[user_rated_items], axis=0)
                else:
                    user_profile = np.zeros(self.embedding_dim)
                
                # Prediction: similarity between user profile and item embedding
                pred = np.dot(user_profile, self.item_embeddings[i])
                pred = np.clip(pred, 1, 5)
                
                # Update embeddings
                error = rating - pred
                self.item_embeddings[i] += self.alpha * error * user_profile
        
        self.is_fitted = True
    
    def predict(self, user_id: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """Generate recommendations based on embeddings"""
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")
        
        # Get user profile
        user_rated_items = np.where(self.user_item_matrix[user_id] > 0)[0]
        if len(user_rated_items) > 0:
            user_profile = np.mean(self.item_embeddings[user_rated_items], axis=0)
        else:
            user_profile = np.zeros(self.embedding_dim)
        
        # Score all items
        predictions = {}
        for item_id in range(self.n_items):
            similarity = np.dot(user_profile, self.item_embeddings[item_id])
            predictions[item_id] = np.clip(similarity, 1, 5)
        
        # Sort and return unrated items
        user_ratings = self.user_item_matrix[user_id]
        unrated = [(i, score) for i, score in predictions.items() if user_ratings[i] == 0]
        unrated.sort(key=lambda x: x[1], reverse=True)
        
        return unrated[:n_recommendations]


class ImageBasedCNN(BaseRecommender):
    """
    CNN-Based Visual Recommendation for E-Commerce
    From Lecture 9
    
    Uses image features to recommend visually similar products
    Simulates CNN feature extraction with learned visual representations
    """
    
    def __init__(self, visual_dim: int = 64, alpha: float = 0.01):
        super().__init__(f"ImageBasedCNN(dim={visual_dim})")
        
        self.visual_dim = visual_dim
        self.alpha = alpha
        
        self.visual_features = None
        self.user_item_matrix = None
        self.n_users = 0
        self.n_items = 0
    
    def fit(self, user_item_matrix: np.ndarray, visual_image_features: Optional[np.ndarray] = None):
        """
        Train visual recommendation system
        
        Args:
            user_item_matrix: User-item rating matrix
            visual_image_features: Optional pre-extracted CNN features (n_items, feature_dim)
        """
        self.n_users, self.n_items = user_item_matrix.shape
        self.user_item_matrix = user_item_matrix.copy()
        
        # Initialize or use provided visual features
        if visual_image_features is None:
            np.random.seed(42)
            self.visual_features = np.random.normal(0, 0.1, (self.n_items, self.visual_dim))
            # Normalize features
            self.visual_features = self.visual_features / (
                np.linalg.norm(self.visual_features, axis=1, keepdims=True) + 1e-8
            )
        else:
            self.visual_features = visual_image_features.copy()
        
        self.is_fitted = True
    
    def _get_visual_user_preference(self, user_id: int) -> np.ndarray:
        """
        Derive user's visual preference from rated items
        Formula: user_visual_preference = avg(visual_features of rated items)
        """
        user_ratings = self.user_item_matrix[user_id]
        rated_items = np.where(user_ratings > 0)[0]
        
        if len(rated_items) == 0:
            return np.zeros(self.visual_dim)
        
        # Weight by rating (higher rated = more preference)
        preferences = []
        weights = []
        
        for item_id in rated_items:
            rating = user_ratings[item_id]
            preferences.append(self.visual_features[item_id])
            weights.append(rating)
        
        preferences = np.array(preferences)
        weights = np.array(weights) / np.sum(weights)
        
        user_preference = np.average(preferences, axis=0, weights=weights)
        
        # Normalize
        user_preference = user_preference / (np.linalg.norm(user_preference) + 1e-8)
        
        return user_preference
    
    def predict(self, user_id: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """
        Recommend items based on visual similarity
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")
        
        # Get user's visual preference
        user_visual_pref = self._get_visual_user_preference(user_id)
        
        if np.allclose(user_visual_pref, 0):
            # No visual preference, return popular items
            return self._get_popular_items(n_recommendations)
        
        # Score all items based on visual similarity
        predictions = {}
        for item_id in range(self.n_items):
            # Cosine similarity in visual space
            similarity = np.dot(user_visual_pref, self.visual_features[item_id])
            predictions[item_id] = (similarity + 1) / 2 * 4 + 1  # Scale to [1, 5]
        
        # Get unrated items
        user_ratings = self.user_item_matrix[user_id]
        unrated = [(i, score) for i, score in predictions.items() if user_ratings[i] == 0]
        unrated.sort(key=lambda x: x[1], reverse=True)
        
        return unrated[:n_recommendations]
    
    def _get_popular_items(self, n: int) -> List[Tuple[int, float]]:
        """Return popular items as fallback"""
        item_scores = []
        for item_id in range(self.n_items):
            ratings = self.user_item_matrix[:, item_id]
            if np.sum(ratings > 0) > 0:
                avg_rating = np.mean(ratings[ratings > 0])
                item_scores.append((item_id, avg_rating))
        
        item_scores.sort(key=lambda x: x[1], reverse=True)
        return item_scores[:n]


class HybridContentBased(BaseRecommender):
    """
    Hybrid Content-Based Recommender combining multiple content sources
    Combines TF-IDF text + visual features
    """
    
    def __init__(self, text_weight: float = 0.5, visual_weight: float = 0.5):
        super().__init__("HybridContentBased")
        
        self.text_weight = text_weight
        self.visual_weight = visual_weight
        
        self.tfidf_recommender = None
        self.visual_recommender = None
    
    def fit(self, item_features: List[str], user_item_matrix: np.ndarray,
            visual_features: Optional[np.ndarray] = None):
        """
        Train hybrid recommender with text and visual features
        """
        # Train text-based recommender
        self.tfidf_recommender = TFIDFContentBased()
        self.tfidf_recommender.fit(item_features, user_item_matrix)
        
        # Train visual recommender
        self.visual_recommender = ImageBasedCNN()
        self.visual_recommender.fit(user_item_matrix, visual_features)
        
        self.is_fitted = True
    
    def predict(self, user_id: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """
        Combine text and visual recommendations
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")
        
        # Get recommendations from both approaches
        text_recs = self.tfidf_recommender.predict(user_id, n_recommendations * 2)
        visual_recs = self.visual_recommender.predict(user_id, n_recommendations * 2)
        
        # Convert to score dicts
        text_scores = {item_id: score for item_id, score in text_recs}
        visual_scores = {item_id: score for item_id, score in visual_recs}
        
        # Combine scores
        all_items = set(text_scores.keys()) | set(visual_scores.keys())
        combined_scores = {}
        
        for item_id in all_items:
            text_score = text_scores.get(item_id, 0)
            visual_score = visual_scores.get(item_id, 0)
            
            # Weighted combination
            combined_scores[item_id] = (
                self.text_weight * text_score + self.visual_weight * visual_score
            )
        
        # Sort and return
        sorted_recs = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_recs[:n_recommendations]
