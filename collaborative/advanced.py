"""
Advanced Collaborative Filtering Methods
Neural Collaborative Filtering and Transformer-based methods
"""

import numpy as np
from typing import List, Tuple
import warnings
warnings.filterwarnings('ignore')


class NeuralCollaborativeFiltering:
    """Neural Collaborative Filtering using simple neural networks"""
    
    def __init__(self, user_item_matrix: np.ndarray, embedding_dim: int = 32):
        """
        Initialize Neural CF.
        
        Args:
            user_item_matrix: User-item interaction matrix
            embedding_dim: Dimensionality of embeddings
        """
        self.user_item_matrix = user_item_matrix
        self.n_users, self.n_items = user_item_matrix.shape
        self.embedding_dim = embedding_dim
        
        # Initialize random embeddings
        np.random.seed(42)
        self.user_embeddings = np.random.randn(self.n_users, embedding_dim) * 0.01
        self.item_embeddings = np.random.randn(self.n_items, embedding_dim) * 0.01
        
    def fit(self, epochs: int = 10, learning_rate: float = 0.01):
        """
        Train the neural collaborative filtering model.
        
        Args:
            epochs: Number of training epochs
            learning_rate: Learning rate for updates
        """
        for epoch in range(epochs):
            # Simple gradient descent on reconstruction error
            for user_id in range(self.n_users):
                for item_id in range(self.n_items):
                    if self.user_item_matrix[user_id, item_id] > 0:
                        # Compute prediction
                        pred = np.dot(self.user_embeddings[user_id], 
                                     self.item_embeddings[item_id])
                        
                        # Compute error
                        actual = self.user_item_matrix[user_id, item_id]
                        error = actual - pred
                        
                        # Update embeddings
                        self.user_embeddings[user_id] += learning_rate * error * \
                                                       self.item_embeddings[item_id]
                        self.item_embeddings[item_id] += learning_rate * error * \
                                                       self.user_embeddings[user_id]
    
    def predict(self, user_id: int, n_recommendations: int = 5) -> List[Tuple[int, float]]:
        """Generate recommendations using neural collaborative filtering."""
        # Compute scores for all items
        scores = {}
        user_rated = np.where(self.user_item_matrix[user_id] > 0)[0]
        
        for item_id in range(self.n_items):
            if item_id not in user_rated:
                # Dot product of embeddings
                score = np.dot(self.user_embeddings[user_id], 
                             self.item_embeddings[item_id])
                scores[item_id] = max(0, score)  # ReLU activation
        
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:n_recommendations]


class TransformerCollaborativeFiltering:
    """Lightweight Transformer-based Collaborative Filtering using attention"""
    
    def __init__(self, user_item_matrix: np.ndarray, n_heads: int = 4, 
                 embedding_dim: int = 32):
        """
        Initialize Transformer CF.
        
        Args:
            user_item_matrix: User-item interaction matrix
            n_heads: Number of attention heads
            embedding_dim: Embedding dimension
        """
        self.user_item_matrix = user_item_matrix
        self.n_users, self.n_items = user_item_matrix.shape
        self.n_heads = n_heads
        self.embedding_dim = embedding_dim
        
        # Initialize embeddings
        np.random.seed(42)
        self.user_embeddings = np.random.randn(self.n_users, embedding_dim) * 0.01
        self.item_embeddings = np.random.randn(self.n_items, embedding_dim) * 0.01
        
        # Attention weights for each head
        self.attention_weights = np.random.randn(n_heads, embedding_dim, 
                                                 embedding_dim) * 0.01
    
    def compute_attention(self, query: np.ndarray, key: np.ndarray,
                         value: np.ndarray) -> np.ndarray:
        """Compute scaled dot-product attention."""
        scores = np.dot(query, key.T) / np.sqrt(self.embedding_dim)
        weights = self._softmax(scores)
        return np.dot(weights, value)
    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Compute softmax."""
        e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e_x / e_x.sum(axis=-1, keepdims=True)
    
    def predict(self, user_id: int, n_recommendations: int = 5) -> List[Tuple[int, float]]:
        """Generate recommendations using transformer attention."""
        user_rated = np.where(self.user_item_matrix[user_id] > 0)[0]
        scores = {}
        
        for item_id in range(self.n_items):
            if item_id not in user_rated:
                # Multi-head attention computation
                user_emb = self.user_embeddings[user_id]
                item_emb = self.item_embeddings[item_id]
                
                # Simple attention mechanism
                attention_score = np.dot(user_emb, item_emb) / \
                                 np.sqrt(self.embedding_dim)
                
                # Apply sigmoid-like activation
                score = 1.0 / (1.0 + np.exp(-attention_score))
                scores[item_id] = score * 5  # Scale to rating range
        
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:n_recommendations]


class ProbabilisticRecommender:
    """Probabilistic Similarity-based Collaborative Filtering"""
    
    def __init__(self, user_item_matrix: np.ndarray, k: int = 10):
        """Initialize Probabilistic recommender."""
        self.user_item_matrix = user_item_matrix
        self.k = k
        
    def compute_probabilistic_similarity(self, user1: np.ndarray, 
                                        user2: np.ndarray) -> float:
        """Compute probabilistic similarity between users."""
        # Treat ratings as probabilities (normalized)
        p1 = user1 / (np.sum(user1) + 1e-10)
        p2 = user2 / (np.sum(user2) + 1e-10)
        
        # Jensen-Shannon divergence (symmetric KL-divergence)
        m = 0.5 * (p1 + p2)
        kl_div_1 = np.sum(p1 * (np.log(p1 + 1e-10) - np.log(m + 1e-10)))
        kl_div_2 = np.sum(p2 * (np.log(p2 + 1e-10) - np.log(m + 1e-10)))
        js_div = 0.5 * (kl_div_1 + kl_div_2)
        
        # Convert divergence to similarity
        return 1.0 / (1.0 + js_div)
    
    def predict(self, user_id: int, n_recommendations: int = 5) -> List[Tuple[int, float]]:
        """Generate recommendations using probabilistic similarity."""
        user_vector = self.user_item_matrix[user_id]
        
        # Find k similar users
        similarities = []
        for other_user in range(len(self.user_item_matrix)):
            if other_user != user_id:
                sim = self.compute_probabilistic_similarity(user_vector, 
                                                           self.user_item_matrix[other_user])
                similarities.append((other_user, sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        similar_users = [u for u, _ in similarities[:self.k]]
        
        user_rated = np.where(user_vector > 0)[0]
        scores = {}
        
        for item_id in range(len(user_vector)):
            if item_id not in user_rated:
                item_scores = []
                item_sims = []
                
                for sim_user in similar_users:
                    if self.user_item_matrix[sim_user, item_id] > 0:
                        sim_val = next((s for u, s in similarities if u == sim_user), 0)
                        item_scores.append(self.user_item_matrix[sim_user, item_id])
                        item_sims.append(sim_val)
                
                if item_scores:
                    # Weighted average
                    scores[item_id] = np.average(item_scores, weights=item_sims)
        
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:n_recommendations]


class BinaryCosineSimilarityRecommender:
    """Binary Cosine Similarity-based Collaborative Filtering"""
    
    def __init__(self, user_item_matrix: np.ndarray, k: int = 10):
        """Initialize Binary Cosine recommender."""
        # Convert to binary (has rated or not)
        self.user_item_matrix = (user_item_matrix > 0).astype(float)
        self.k = k
        
    def compute_binary_cosine(self, user1: np.ndarray, user2: np.ndarray) -> float:
        """Compute cosine similarity on binary vectors."""
        dot_product = np.dot(user1, user2)
        norm_user1 = np.linalg.norm(user1)
        norm_user2 = np.linalg.norm(user2)
        
        if norm_user1 == 0 or norm_user2 == 0:
            return 0.0
        
        return dot_product / (norm_user1 * norm_user2)
    
    def predict(self, user_id: int, n_recommendations: int = 5) -> List[Tuple[int, float]]:
        """Generate recommendations using binary cosine similarity."""
        user_vector = self.user_item_matrix[user_id]
        
        # Find k similar users
        similarities = []
        for other_user in range(len(self.user_item_matrix)):
            if other_user != user_id:
                sim = self.compute_binary_cosine(user_vector, 
                                                self.user_item_matrix[other_user])
                similarities.append((other_user, sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        similar_users = [u for u, _ in similarities[:self.k]]
        
        # Get items not yet rated by user
        user_rated = np.where(user_vector > 0)[0]
        scores = {}
        
        for item_id in range(len(user_vector)):
            if item_id not in user_rated:
                # Count how many similar users rated this item
                count = sum(1 for u in similar_users if self.user_item_matrix[u, item_id] > 0)
                if count > 0:
                    scores[item_id] = count / len(similar_users)
        
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:n_recommendations]


class MeanSquaredDifferenceRecommender:
    """Mean Squared Difference-based Collaborative Filtering"""
    
    def __init__(self, user_item_matrix: np.ndarray, k: int = 10):
        """Initialize Mean Squared Difference recommender."""
        self.user_item_matrix = user_item_matrix
        self.k = k
        
    def compute_msd_similarity(self, user1: np.ndarray, user2: np.ndarray) -> float:
        """Compute similarity based on mean squared difference."""
        # Find common rated items
        mask = (user1 > 0) & (user2 > 0)
        
        if not np.any(mask):
            return 0.0
        
        # Compute mean squared difference
        msd = np.mean((user1[mask] - user2[mask]) ** 2)
        
        # Convert to similarity (inverse)
        return 1.0 / (1.0 + msd)
    
    def predict(self, user_id: int, n_recommendations: int = 5) -> List[Tuple[int, float]]:
        """Generate recommendations using MSD similarity."""
        user_vector = self.user_item_matrix[user_id]
        
        # Find k similar users
        similarities = []
        for other_user in range(len(self.user_item_matrix)):
            if other_user != user_id:
                sim = self.compute_msd_similarity(user_vector, 
                                                 self.user_item_matrix[other_user])
                similarities.append((other_user, sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        similar_users = [u for u, _ in similarities[:self.k]]
        
        user_rated = np.where(user_vector > 0)[0]
        scores = {}
        
        for item_id in range(len(user_vector)):
            if item_id not in user_rated:
                weighted_sum = 0
                weight_sum = 0
                
                for sim_user in similar_users:
                    if self.user_item_matrix[sim_user, item_id] > 0:
                        sim_val = next((s for u, s in similarities if u == sim_user), 0)
                        weighted_sum += sim_val * self.user_item_matrix[sim_user, item_id]
                        weight_sum += sim_val
                
                if weight_sum > 0:
                    scores[item_id] = weighted_sum / weight_sum
        
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:n_recommendations]


class TanimotoSimilarityRecommender:
    """Tanimoto Coefficient-based Collaborative Filtering"""
    
    def __init__(self, user_item_matrix: np.ndarray, k: int = 10):
        """Initialize Tanimoto Similarity recommender."""
        self.user_item_matrix = user_item_matrix
        self.k = k
        
    def compute_tanimoto_similarity(self, user1: np.ndarray, user2: np.ndarray) -> float:
        """Compute Tanimoto similarity (Jaccard for continuous values)."""
        # Compute dot product and norms
        dot_product = np.sum(user1 * user2)
        norm_sq_1 = np.sum(user1 * user1)
        norm_sq_2 = np.sum(user2 * user2)
        
        denominator = norm_sq_1 + norm_sq_2 - dot_product
        
        if denominator == 0:
            return 0.0
        
        return dot_product / denominator
    
    def predict(self, user_id: int, n_recommendations: int = 5) -> List[Tuple[int, float]]:
        """Generate recommendations using Tanimoto similarity."""
        user_vector = self.user_item_matrix[user_id]
        
        # Find k similar users
        similarities = []
        for other_user in range(len(self.user_item_matrix)):
            if other_user != user_id:
                sim = self.compute_tanimoto_similarity(user_vector, 
                                                      self.user_item_matrix[other_user])
                similarities.append((other_user, sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        similar_users = [u for u, _ in similarities[:self.k]]
        
        user_rated = np.where(user_vector > 0)[0]
        scores = {}
        
        for item_id in range(len(user_vector)):
            if item_id not in user_rated:
                weighted_sum = 0
                weight_sum = 0
                
                for sim_user in similar_users:
                    if self.user_item_matrix[sim_user, item_id] > 0:
                        sim_val = next((s for u, s in similarities if u == sim_user), 0)
                        weighted_sum += sim_val * self.user_item_matrix[sim_user, item_id]
                        weight_sum += sim_val
                
                if weight_sum > 0:
                    scores[item_id] = weighted_sum / weight_sum
        
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:n_recommendations]
