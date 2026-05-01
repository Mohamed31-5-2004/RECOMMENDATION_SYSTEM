"""
Collaborative Filtering Methods
Implements multiple distance and similarity metrics for user-based CF
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.decomposition import TruncatedSVD
from typing import List, Tuple, Dict
from scipy.spatial.distance import jaccard, cityblock, hamming
import warnings
warnings.filterwarnings('ignore')


class UserKNNRecommender:
    """User-based K-Nearest Neighbors Collaborative Filtering"""
    
    def __init__(self, user_item_matrix: np.ndarray, k: int = 10):
        """
        Initialize User KNN recommender.
        
        Args:
            user_item_matrix: User-item interaction matrix
            k: Number of nearest neighbors
        """
        self.user_item_matrix = user_item_matrix
        self.k = k
        self.user_similarity = None
        
    def fit(self):
        """Compute user-user similarity using cosine similarity."""
        self.user_similarity = cosine_similarity(self.user_item_matrix)
        # Set diagonal to 0 (don't consider similarity with self)
        np.fill_diagonal(self.user_similarity, 0)
        
    def predict(self, user_id: int, n_recommendations: int = 5) -> List[Tuple[int, float]]:
        """
        Generate recommendations using KNN.
        
        Args:
            user_id: Target user ID
            n_recommendations: Number of items to recommend
            
        Returns:
            List of (item_id, score) tuples
        """
        if self.user_similarity is None:
            self.fit()
        
        # Get k nearest neighbors
        nearest_neighbors = np.argsort(self.user_similarity[user_id])[-self.k:][::-1]
        
        # Get items that user has not rated
        user_rated = np.where(self.user_item_matrix[user_id] > 0)[0]
        
        # Compute scores for unrated items
        scores = {}
        for item_id in range(self.user_item_matrix.shape[1]):
            if item_id not in user_rated:
                # Weight ratings from neighbors by their similarity
                weighted_sum = 0
                similarity_sum = 0
                
                for neighbor_id in nearest_neighbors:
                    if self.user_item_matrix[neighbor_id, item_id] > 0:
                        weighted_sum += self.user_similarity[user_id, neighbor_id] * \
                                       self.user_item_matrix[neighbor_id, item_id]
                        similarity_sum += self.user_similarity[user_id, neighbor_id]
                
                if similarity_sum > 0:
                    scores[item_id] = weighted_sum / similarity_sum
        
        # Sort and return top recommendations
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:n_recommendations]


class CosineSimilarityRecommender:
    """Cosine Similarity-based Collaborative Filtering"""
    
    def __init__(self, user_item_matrix: np.ndarray, threshold: float = 0.0):
        """
        Initialize Cosine Similarity recommender.
        
        Args:
            user_item_matrix: User-item interaction matrix
            threshold: Similarity threshold for considering neighbors
        """
        self.user_item_matrix = user_item_matrix
        self.threshold = threshold
        self.user_similarity = None
        
    def fit(self):
        """Compute cosine similarity between all users."""
        self.user_similarity = cosine_similarity(self.user_item_matrix)
        np.fill_diagonal(self.user_similarity, 0)
        
    def predict(self, user_id: int, n_recommendations: int = 5) -> List[Tuple[int, float]]:
        """Generate recommendations based on cosine similarity."""
        if self.user_similarity is None:
            self.fit()
        
        # Get similar users (above threshold)
        similar_users = np.where(self.user_similarity[user_id] > self.threshold)[0]
        
        if len(similar_users) == 0:
            similar_users = np.argsort(self.user_similarity[user_id])[-10:][::-1]
        
        user_rated = np.where(self.user_item_matrix[user_id] > 0)[0]
        scores = {}
        
        for item_id in range(self.user_item_matrix.shape[1]):
            if item_id not in user_rated:
                weighted_sum = 0
                similarity_sum = 0
                
                for sim_user in similar_users:
                    if self.user_item_matrix[sim_user, item_id] > 0:
                        weighted_sum += self.user_similarity[user_id, sim_user] * \
                                       self.user_item_matrix[sim_user, item_id]
                        similarity_sum += abs(self.user_similarity[user_id, sim_user])
                
                if similarity_sum > 0:
                    scores[item_id] = weighted_sum / similarity_sum
        
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:n_recommendations]


class JaccardSimilarityRecommender:
    """Jaccard Similarity-based Collaborative Filtering"""
    
    def __init__(self, user_item_matrix: np.ndarray):
        """Initialize Jaccard Similarity recommender."""
        # Convert to binary (rated vs not rated)
        self.user_item_matrix = (user_item_matrix > 0).astype(float)
        
    def compute_jaccard_similarity(self, u1_ratings: np.ndarray, u2_ratings: np.ndarray) -> float:
        """Compute Jaccard similarity between two users."""
        intersection = np.sum(u1_ratings * u2_ratings)
        union = np.sum((u1_ratings + u2_ratings) > 0)
        
        if union == 0:
            return 0.0
        return intersection / union
    
    def predict(self, user_id: int, n_recommendations: int = 5) -> List[Tuple[int, float]]:
        """Generate recommendations using Jaccard similarity."""
        user_ratings = self.user_item_matrix[user_id]
        
        # Compute Jaccard similarity with all users
        similarities = []
        for other_user in range(len(self.user_item_matrix)):
            if other_user != user_id:
                sim = self.compute_jaccard_similarity(user_ratings, 
                                                     self.user_item_matrix[other_user])
                similarities.append((other_user, sim))
        
        # Sort by similarity and get top similar users
        similarities.sort(key=lambda x: x[1], reverse=True)
        top_similar_users = [u for u, _ in similarities[:10]]
        
        user_rated = np.where(user_ratings > 0)[0]
        scores = {}
        
        for item_id in range(len(user_ratings)):
            if item_id not in user_rated:
                item_count = 0
                item_sum = 0
                
                for sim_user in top_similar_users:
                    if self.user_item_matrix[sim_user, item_id] > 0:
                        sim_value = next((s for u, s in similarities if u == sim_user), 0)
                        item_sum += sim_value
                        item_count += 1
                
                if item_count > 0:
                    scores[item_id] = item_sum / item_count
        
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:n_recommendations]


class EuclideanDistanceRecommender:
    """Euclidean Distance-based Collaborative Filtering"""
    
    def __init__(self, user_item_matrix: np.ndarray, k: int = 10):
        """Initialize Euclidean Distance recommender."""
        self.user_item_matrix = user_item_matrix
        self.k = k
        self.distances = None
        
    def fit(self):
        """Compute Euclidean distances between users."""
        self.distances = euclidean_distances(self.user_item_matrix)
        # Convert distances to similarities (inverse relationship)
        # Avoid division by zero
        self.similarities = 1.0 / (1.0 + self.distances)
        np.fill_diagonal(self.similarities, 0)
        
    def predict(self, user_id: int, n_recommendations: int = 5) -> List[Tuple[int, float]]:
        """Generate recommendations using Euclidean distance."""
        if self.similarities is None:
            self.fit()
        
        # Get k nearest neighbors
        nearest_neighbors = np.argsort(self.similarities[user_id])[-self.k:][::-1]
        
        user_rated = np.where(self.user_item_matrix[user_id] > 0)[0]
        scores = {}
        
        for item_id in range(self.user_item_matrix.shape[1]):
            if item_id not in user_rated:
                weighted_sum = 0
                weight_sum = 0
                
                for neighbor_id in nearest_neighbors:
                    if self.user_item_matrix[neighbor_id, item_id] > 0:
                        weighted_sum += self.similarities[user_id, neighbor_id] * \
                                       self.user_item_matrix[neighbor_id, item_id]
                        weight_sum += self.similarities[user_id, neighbor_id]
                
                if weight_sum > 0:
                    scores[item_id] = weighted_sum / weight_sum
        
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:n_recommendations]


class ManhattanDistanceRecommender:
    """Manhattan Distance-based Collaborative Filtering"""
    
    def __init__(self, user_item_matrix: np.ndarray, k: int = 10):
        """Initialize Manhattan Distance recommender."""
        self.user_item_matrix = user_item_matrix
        self.k = k
        self.similarities = None
        
    def compute_manhattan_distance(self, user1: np.ndarray, user2: np.ndarray) -> float:
        """Compute Manhattan distance between two users."""
        return np.sum(np.abs(user1 - user2))
    
    def fit(self):
        """Compute Manhattan distances between all users."""
        n_users = len(self.user_item_matrix)
        distances = np.zeros((n_users, n_users))
        
        for i in range(n_users):
            for j in range(i + 1, n_users):
                d = self.compute_manhattan_distance(self.user_item_matrix[i], 
                                                    self.user_item_matrix[j])
                distances[i, j] = d
                distances[j, i] = d
        
        # Convert to similarities
        self.similarities = 1.0 / (1.0 + distances)
        np.fill_diagonal(self.similarities, 0)
        
    def predict(self, user_id: int, n_recommendations: int = 5) -> List[Tuple[int, float]]:
        """Generate recommendations using Manhattan distance."""
        if self.similarities is None:
            self.fit()
        
        nearest_neighbors = np.argsort(self.similarities[user_id])[-self.k:][::-1]
        
        user_rated = np.where(self.user_item_matrix[user_id] > 0)[0]
        scores = {}
        
        for item_id in range(self.user_item_matrix.shape[1]):
            if item_id not in user_rated:
                weighted_sum = 0
                weight_sum = 0
                
                for neighbor_id in nearest_neighbors:
                    if self.user_item_matrix[neighbor_id, item_id] > 0:
                        weighted_sum += self.similarities[user_id, neighbor_id] * \
                                       self.user_item_matrix[neighbor_id, item_id]
                        weight_sum += self.similarities[user_id, neighbor_id]
                
                if weight_sum > 0:
                    scores[item_id] = weighted_sum / weight_sum
        
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:n_recommendations]


class MatrixFactorizationRecommender:
    """Matrix Factorization using Truncated SVD"""
    
    def __init__(self, user_item_matrix: np.ndarray, n_factors: int = 20):
        """
        Initialize Matrix Factorization recommender.
        
        Args:
            user_item_matrix: User-item interaction matrix
            n_factors: Number of latent factors
        """
        self.user_item_matrix = user_item_matrix
        self.n_factors = n_factors
        self.svd = None
        self.user_factors = None
        self.item_factors = None
        
    def fit(self):
        """Fit SVD to decompose the matrix."""
        # Handle sparse matrix with zeros
        self.svd = TruncatedSVD(n_components=self.n_factors, random_state=42)
        self.user_factors = self.svd.fit_transform(self.user_item_matrix)
        self.item_factors = self.svd.components_.T
        
    def predict(self, user_id: int, n_recommendations: int = 5) -> List[Tuple[int, float]]:
        """Generate recommendations using matrix factorization."""
        if self.user_factors is None:
            self.fit()
        
        # Reconstruct ratings
        reconstructed = np.dot(self.user_factors, self.item_factors.T)
        user_scores = reconstructed[user_id]
        
        # Exclude already rated items
        user_rated = np.where(self.user_item_matrix[user_id] > 0)[0]
        user_scores[user_rated] = -np.inf
        
        # Get top recommendations
        top_items = np.argsort(user_scores)[-n_recommendations:][::-1]
        scores = [(item_id, user_scores[item_id]) for item_id in top_items]
        
        return [(item, max(0, score)) for item, score in scores]
