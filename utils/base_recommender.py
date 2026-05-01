"""
Base Classes and Common Utilities for Recommendation Systems
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Optional
import numpy as np
from scipy.spatial.distance import cosine, euclidean
from scipy.sparse import csr_matrix


class BaseRecommender(ABC):
    """Abstract base class for all recommenders"""
    
    def __init__(self, name: str):
        self.name = name
        self.is_fitted = False
    
    @abstractmethod
    def fit(self, data):
        """Train the recommender on data"""
        pass
    
    @abstractmethod
    def predict(self, user_id: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """
        Generate recommendations for a user
        
        Returns:
            List of (item_id, score) tuples
        """
        pass
    
    def recommend(self, user_id: int, n_recommendations: int = 10) -> List[int]:
        """Get top N item IDs recommended for user"""
        recommendations = self.predict(user_id, n_recommendations)
        return [item_id for item_id, _ in recommendations]
    
    def get_scores(self, user_id: int, n_recommendations: int = 10) -> Dict[int, float]:
        """Get recommendation scores for items"""
        recommendations = self.predict(user_id, n_recommendations)
        return {item_id: score for item_id, score in recommendations}


class SimilarityMetrics:
    """Collection of similarity/distance metrics"""
    
    @staticmethod
    def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Cosine similarity between two vectors
        
        Formula: cos(θ) = (A·B) / (||A|| ||B||)
        Range: [-1, 1], higher = more similar
        """
        # Handle zero vectors
        if np.allclose(vec1, 0) or np.allclose(vec2, 0):
            return 0.0
        
        return 1 - cosine(vec1, vec2)
    
    @staticmethod
    def pearson_correlation(ratings1: np.ndarray, ratings2: np.ndarray) -> float:
        """
        Pearson correlation coefficient (adjusted for missing values)
        
        Formula: r = Σ((x - x̄)(y - ȳ)) / √(Σ(x - x̄)² * Σ(y - ȳ)²)
        Range: [-1, 1], higher = more similar
        """
        # Remove zeros (unrated items)
        mask1 = ratings1 > 0
        mask2 = ratings2 > 0
        common_mask = mask1 & mask2
        
        if np.sum(common_mask) < 2:
            return 0.0
        
        r1 = ratings1[common_mask]
        r2 = ratings2[common_mask]
        
        # Center the vectors
        r1_centered = r1 - np.mean(r1)
        r2_centered = r2 - np.mean(r2)
        
        # Calculate correlation
        numerator = np.sum(r1_centered * r2_centered)
        denominator = np.sqrt(np.sum(r1_centered**2) * np.sum(r2_centered**2))
        
        if denominator == 0:
            return 0.0
        
        return numerator / denominator
    
    @staticmethod
    def euclidean_distance(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Euclidean distance between vectors
        
        Formula: d = √(Σ(x_i - y_i)²)
        Lower values indicate more similarity
        """
        return euclidean(vec1, vec2)
    
    @staticmethod
    def jaccard_similarity(set1: set, set2: set) -> float:
        """
        Jaccard similarity for sets
        
        Formula: J = |A ∩ B| / |A ∪ B|
        Range: [0, 1], higher = more similar
        """
        if len(set1) == 0 and len(set2) == 0:
            return 1.0
        
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        
        return intersection / union if union > 0 else 0.0
    
    @staticmethod
    def manhattan_distance(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Manhattan (L1) distance
        
        Formula: d = Σ|x_i - y_i|
        """
        return np.sum(np.abs(vec1 - vec2))


class PredictionAggregator:
    """Methods to aggregate predictions from multiple recommenders"""
    
    @staticmethod
    def weighted_average(scores_list: List[Dict[int, float]], 
                        weights: Optional[List[float]] = None) -> Dict[int, float]:
        """
        Weighted average of predictions from multiple recommenders
        
        Args:
            scores_list: List of dicts mapping item_id -> score from each recommender
            weights: Weights for each recommender (default: equal weights)
        
        Returns:
            Aggregated scores dict
        """
        if weights is None:
            weights = [1.0] * len(scores_list)
        
        weights = np.array(weights) / np.sum(weights)  # Normalize
        
        all_items = set()
        for scores in scores_list:
            all_items.update(scores.keys())
        
        aggregated = {}
        for item_id in all_items:
            weighted_score = 0.0
            for scores, weight in zip(scores_list, weights):
                weighted_score += scores.get(item_id, 0.0) * weight
            aggregated[item_id] = weighted_score
        
        return aggregated
    
    @staticmethod
    def rank_fusion(recommendations_list: List[List[Tuple[int, float]]],
                   method: str = 'borda') -> List[Tuple[int, float]]:
        """
        Combine rankings from multiple recommenders
        
        Args:
            recommendations_list: List of [(item_id, score), ...] from each recommender
            method: 'borda' (Borda count), 'reciprocal_rank', 'linear'
        """
        item_scores = {}
        
        for recommendations in recommendations_list:
            for rank, (item_id, score) in enumerate(recommendations):
                if item_id not in item_scores:
                    item_scores[item_id] = 0.0
                
                if method == 'borda':
                    # Higher rank gets more points (inverse of rank)
                    item_scores[item_id] += len(recommendations) - rank
                elif method == 'reciprocal_rank':
                    # 1/(rank+1)
                    item_scores[item_id] += 1.0 / (rank + 1)
                elif method == 'linear':
                    # Normalized score
                    item_scores[item_id] += score
        
        # Sort by aggregated score
        sorted_items = sorted(item_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_items


class ColdStartHandler:
    """Handle cold start problem for new users/items"""
    
    @staticmethod
    def get_popular_items(ratings_df, n_items: int = 10) -> List[int]:
        """
        Get most popular items (by average rating or count)
        Good for new users
        """
        item_stats = ratings_df.groupby('item_id').agg({
            'rating': ['mean', 'count']
        }).reset_index()
        
        item_stats.columns = ['item_id', 'avg_rating', 'num_ratings']
        
        # Score by both rating and popularity
        item_stats['popularity_score'] = (
            item_stats['avg_rating'] * np.log1p(item_stats['num_ratings'])
        )
        
        return item_stats.nlargest(n_items, 'popularity_score')['item_id'].tolist()
    
    @staticmethod
    def get_similar_user_recommendations(user_profile: Dict,
                                        user_profiles: Dict,
                                        n_similar: int = 5) -> List[Tuple[int, float]]:
        """
        Find similar users and get their recommendations
        Good for new users with some ratings
        """
        # Compare user profiles to find similar users
        similarities = {}
        for other_user_id, other_profile in user_profiles.items():
            # Simple jaccard on rated items
            sim = len(set(user_profile.keys()) & set(other_profile.keys())) / \
                  len(set(user_profile.keys()) | set(other_profile.keys()))
            similarities[other_user_id] = sim
        
        # Get top similar users
        similar_users = sorted(similarities.items(), key=lambda x: x[1], reverse=True)[:n_similar]
        
        return similar_users
