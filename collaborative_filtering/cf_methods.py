"""
Collaborative Filtering Methods
Lectures 2, 3, 4, 6, 7
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from utils.base_recommender import BaseRecommender, SimilarityMetrics


class UserBasedKNN(BaseRecommender):
    """
    User-Based Nearest Neighbor Collaborative Filtering
    From Lecture 2
    
    Algorithm:
    1. Find k nearest users similar to target user
    2. Weight their ratings by similarity
    3. Predict missing ratings using weighted average
    
    Formula: r̂_ui = r̄_u + Σ(sim(u,v) * (r_vi - r̄_v)) / Σ|sim(u,v)|
    """
    
    def __init__(self, k: int = 10, similarity_metric: str = 'pearson'):
        """
        Args:
            k: Number of nearest neighbors
            similarity_metric: 'pearson', 'cosine', or 'euclidean'
        """
        super().__init__(f"UserBasedKNN(k={k})")
        self.k = k
        self.similarity_metric = similarity_metric
        self.user_item_matrix = None
        self.user_mean_ratings = None
        self.n_users = 0
        self.n_items = 0
    
    def fit(self, user_item_matrix: np.ndarray):
        """
        Train on user-item matrix
        
        Args:
            user_item_matrix: Matrix of shape (n_users, n_items)
        """
        self.user_item_matrix = user_item_matrix.copy()
        self.n_users, self.n_items = user_item_matrix.shape
        
        # Precompute user mean ratings
        self.user_mean_ratings = np.array([
            np.mean(user_item_matrix[i, user_item_matrix[i] > 0])
            if np.sum(user_item_matrix[i] > 0) > 0 else 0
            for i in range(self.n_users)
        ])
        
        self.is_fitted = True
    
    def _compute_user_similarity(self, user1_id: int, user2_id: int) -> float:
        """Compute similarity between two users"""
        ratings1 = self.user_item_matrix[user1_id]
        ratings2 = self.user_item_matrix[user2_id]
        
        if self.similarity_metric == 'pearson':
            return SimilarityMetrics.pearson_correlation(ratings1, ratings2)
        elif self.similarity_metric == 'cosine':
            return SimilarityMetrics.cosine_similarity(ratings1, ratings2)
        elif self.similarity_metric == 'euclidean':
            dist = SimilarityMetrics.euclidean_distance(ratings1, ratings2)
            return 1.0 / (1.0 + dist)  # Convert distance to similarity
        else:
            return 0.0
    
    def _find_nearest_neighbors(self, user_id: int) -> List[Tuple[int, float]]:
        """Find k most similar users"""
        similarities = []
        
        for other_user_id in range(self.n_users):
            if other_user_id == user_id:
                continue
            
            sim = self._compute_user_similarity(user_id, other_user_id)
            similarities.append((other_user_id, sim))
        
        # Sort by similarity and take top k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:self.k]
    
    def predict(self, user_id: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """
        Predict ratings for a user and return top N recommendations
        
        Returns:
            List of (item_id, predicted_rating) tuples
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")
        
        # Get nearest neighbors
        neighbors = self._find_nearest_neighbors(user_id)
        
        if not neighbors:
            # If no neighbors found, return popular items
            return self._get_fallback_recommendations(user_id, n_recommendations)
        
        # Predict ratings for all unrated items
        user_ratings = self.user_item_matrix[user_id]
        predictions = {}
        
        for item_id in range(self.n_items):
            # Skip already rated items
            if user_ratings[item_id] > 0:
                continue
            
            # Get neighbor ratings for this item
            neighbor_ratings = []
            neighbor_similarities = []
            
            for neighbor_id, similarity in neighbors:
                neighbor_rating = self.user_item_matrix[neighbor_id, item_id]
                if neighbor_rating > 0:  # Only use rated items
                    neighbor_ratings.append(neighbor_rating)
                    neighbor_similarities.append(abs(similarity))
            
            if neighbor_ratings:
                # Calculate weighted average (formula from Lecture 2)
                neighbor_ratings = np.array(neighbor_ratings)
                neighbor_similarities = np.array(neighbor_similarities)
                neighbor_means = np.array([
                    self.user_mean_ratings[neighbor_id]
                    for neighbor_id, _ in neighbors
                    if self.user_item_matrix[neighbor_id, item_id] > 0
                ])
                
                # Prediction with mean centering
                weighted_sum = np.sum(
                    neighbor_similarities * (neighbor_ratings - neighbor_means)
                )
                weight_sum = np.sum(neighbor_similarities)
                
                if weight_sum > 0:
                    prediction = self.user_mean_ratings[user_id] + weighted_sum / weight_sum
                    predictions[item_id] = np.clip(prediction, 1, 5)  # Clip to valid range
        
        # Sort by predicted rating and return top N
        sorted_predictions = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
        return sorted_predictions[:n_recommendations]
    
    def _get_fallback_recommendations(self, user_id: int, n: int) -> List[Tuple[int, float]]:
        """Fallback: recommend popular items"""
        items_ratings = []
        for item_id in range(self.n_items):
            ratings = self.user_item_matrix[:, item_id]
            if np.sum(ratings > 0) > 0:
                avg_rating = np.mean(ratings[ratings > 0])
                items_ratings.append((item_id, avg_rating))
        
        items_ratings.sort(key=lambda x: x[1], reverse=True)
        return items_ratings[:n]


class ItemBasedKNN(BaseRecommender):
    """
    Item-Based Nearest Neighbor Collaborative Filtering
    From Lectures 3-4
    
    Algorithm:
    1. Compute similarity between all item pairs
    2. For each item, find k most similar items
    3. Use user's rated items to predict rating for unrated items
    
    Formula: r̂_ui = Σ(sim(i,j) * r_uj) / Σ|sim(i,j)|
    """
    
    def __init__(self, k: int = 10, similarity_metric: str = 'cosine'):
        super().__init__(f"ItemBasedKNN(k={k})")
        self.k = k
        self.similarity_metric = similarity_metric
        self.user_item_matrix = None
        self.item_similarity_matrix = None
        self.n_users = 0
        self.n_items = 0
    
    def fit(self, user_item_matrix: np.ndarray):
        """
        Train and precompute item similarity matrix
        """
        self.user_item_matrix = user_item_matrix.copy()
        self.n_users, self.n_items = user_item_matrix.shape
        
        # Precompute item similarity matrix
        print(f"Computing item similarity matrix ({self.n_items} items)...")
        self.item_similarity_matrix = np.zeros((self.n_items, self.n_items))
        
        for i in range(self.n_items):
            for j in range(i, self.n_items):
                # Similarity between item columns
                item_i = user_item_matrix[:, i]
                item_j = user_item_matrix[:, j]
                
                if self.similarity_metric == 'cosine':
                    sim = SimilarityMetrics.cosine_similarity(item_i, item_j)
                elif self.similarity_metric == 'pearson':
                    sim = SimilarityMetrics.pearson_correlation(item_i, item_j)
                else:
                    sim = 0.0
                
                self.item_similarity_matrix[i, j] = sim
                self.item_similarity_matrix[j, i] = sim
        
        self.is_fitted = True
    
    def predict(self, user_id: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """
        Predict ratings using item-based collaborative filtering
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")
        
        user_ratings = self.user_item_matrix[user_id]
        predictions = {}
        
        for item_id in range(self.n_items):
            # Skip already rated items
            if user_ratings[item_id] > 0:
                continue
            
            # Find similar items that user has rated
            similarities = self.item_similarity_matrix[item_id]
            similar_items = []
            
            for other_item_id in range(self.n_items):
                if other_item_id == item_id or user_ratings[other_item_id] == 0:
                    continue
                
                similarity = similarities[other_item_id]
                similar_items.append((other_item_id, similarity))
            
            # Take top k
            similar_items.sort(key=lambda x: x[1], reverse=True)
            similar_items = similar_items[:self.k]
            
            if similar_items:
                # Weighted average of rated similar items
                similarities = np.array([sim for _, sim in similar_items])
                ratings = np.array([user_ratings[item_id] for item_id, _ in similar_items])
                
                weighted_avg = np.sum(similarities * ratings) / np.sum(similarities)
                predictions[item_id] = np.clip(weighted_avg, 1, 5)
        
        # Sort and return top N
        sorted_predictions = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
        return sorted_predictions[:n_recommendations]


class MatrixFactorization(BaseRecommender):
    """
    Matrix Factorization using Stochastic Gradient Descent
    From Lecture 6
    
    Decomposes user-item matrix R into U * V^T where:
    - U: (n_users × k) user latent factor matrix
    - V: (n_items × k) item latent factor matrix
    - k: number of latent factors
    
    Optimization: Minimize L = Σ(r_ui - u_u · v_i)² + λ(||U||² + ||V||²)
    """
    
    def __init__(self, k: int = 20, alpha: float = 0.01, lambda_reg: float = 0.1, 
                 max_iterations: int = 100, verbose: bool = False):
        """
        Args:
            k: Dimensionality of latent factors
            alpha: Learning rate
            lambda_reg: Regularization parameter
            max_iterations: Number of SGD iterations
            verbose: Print progress
        """
        super().__init__(f"MatrixFactorization(k={k})")
        self.k = k
        self.alpha = alpha
        self.lambda_reg = lambda_reg
        self.max_iterations = max_iterations
        self.verbose = verbose
        
        self.U = None  # User factors
        self.V = None  # Item factors
        self.n_users = 0
        self.n_items = 0
    
    def fit(self, user_item_matrix: np.ndarray):
        """
        Train matrix factorization using SGD
        """
        self.n_users, self.n_items = user_item_matrix.shape
        
        # Initialize factors randomly
        np.random.seed(42)
        self.U = np.random.normal(0, 0.01, (self.n_users, self.k))
        self.V = np.random.normal(0, 0.01, (self.n_items, self.k))
        
        # Get all rated items as (user, item, rating) tuples
        rated_pairs = []
        for u in range(self.n_users):
            for i in range(self.n_items):
                if user_item_matrix[u, i] > 0:
                    rated_pairs.append((u, i, user_item_matrix[u, i]))
        
        # SGD iterations
        for iteration in range(self.max_iterations):
            # Shuffle rated pairs
            np.random.shuffle(rated_pairs)
            
            total_loss = 0
            for u, i, r_ui in rated_pairs:
                # Prediction
                pred = np.dot(self.U[u], self.V[i])
                error = r_ui - pred
                
                # Update factors (SGD with L2 regularization)
                self.U[u] += self.alpha * (error * self.V[i] - self.lambda_reg * self.U[u])
                self.V[i] += self.alpha * (error * self.U[u] - self.lambda_reg * self.V[i])
                
                total_loss += error**2
            
            if self.verbose and (iteration + 1) % 10 == 0:
                print(f"Iteration {iteration + 1}/{self.max_iterations}, Loss: {total_loss:.4f}")
        
        self.is_fitted = True
    
    def predict(self, user_id: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """
        Predict ratings for unrated items
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")
        
        # Get user latent factors
        user_factors = self.U[user_id]
        
        predictions = {}
        for item_id in range(self.n_items):
            # Predict rating: u_u · v_i
            pred_rating = np.dot(user_factors, self.V[item_id])
            predictions[item_id] = np.clip(pred_rating, 1, 5)
        
        # Sort and return top N unrated items
        sorted_predictions = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
        
        # Filter out already seen items (optional, depends on use case)
        return sorted_predictions[:n_recommendations]
    
    def get_latent_factors_user(self, user_id: int) -> np.ndarray:
        """Get user latent factor vector"""
        return self.U[user_id]
    
    def get_latent_factors_item(self, item_id: int) -> np.ndarray:
        """Get item latent factor vector"""
        return self.V[item_id]


class NeuralCollaborativeFiltering(BaseRecommender):
    """
    Neural Collaborative Filtering
    From Lecture 7
    
    Uses neural networks to learn user-item interactions:
    - Embedding layers for users and items
    - MLP layers to capture non-linear interactions
    - Output: predicted rating
    """
    
    def __init__(self, embedding_dim: int = 32, hidden_dims: List[int] = None,
                 alpha: float = 0.001, max_iterations: int = 50, batch_size: int = 32,
                 verbose: bool = False):
        """
        Args:
            embedding_dim: Dimension of user/item embeddings
            hidden_dims: Dimensions of hidden layers in MLP
            alpha: Learning rate
            max_iterations: Number of epochs
            batch_size: Batch size for training
            verbose: Print progress
        """
        super().__init__(f"NeuralCF(emb_dim={embedding_dim})")
        
        self.embedding_dim = embedding_dim
        self.hidden_dims = hidden_dims if hidden_dims else [128, 64, 32]
        self.alpha = alpha
        self.max_iterations = max_iterations
        self.batch_size = batch_size
        self.verbose = verbose
        
        # Network parameters
        self.user_embeddings = None
        self.item_embeddings = None
        self.weights = []
        self.biases = []
        self.n_users = 0
        self.n_items = 0
    
    def fit(self, user_item_matrix: np.ndarray):
        """
        Train neural collaborative filtering model
        Simplified implementation using learned embeddings
        """
        self.n_users, self.n_items = user_item_matrix.shape
        
        # Initialize embeddings
        np.random.seed(42)
        self.user_embeddings = np.random.normal(0, 0.01, (self.n_users, self.embedding_dim))
        self.item_embeddings = np.random.normal(0, 0.01, (self.n_items, self.embedding_dim))
        
        # Initialize hidden layer weights
        prev_dim = self.embedding_dim * 2
        for hidden_dim in self.hidden_dims:
            w = np.random.normal(0, 0.01, (prev_dim, hidden_dim))
            b = np.zeros(hidden_dim)
            self.weights.append(w)
            self.biases.append(b)
            prev_dim = hidden_dim
        
        # Output layer
        self.weights.append(np.random.normal(0, 0.01, (prev_dim, 1)))
        self.biases.append(np.zeros(1))
        
        # Get training data
        rated_pairs = []
        for u in range(self.n_users):
            for i in range(self.n_items):
                if user_item_matrix[u, i] > 0:
                    rated_pairs.append((u, i, user_item_matrix[u, i]))
        
        rated_pairs = np.array(rated_pairs)
        
        # Training loop
        for epoch in range(self.max_iterations):
            np.random.shuffle(rated_pairs)
            
            total_loss = 0
            for batch_idx in range(0, len(rated_pairs), self.batch_size):
                batch = rated_pairs[batch_idx:batch_idx + self.batch_size]
                
                for u, i, rating in batch:
                    # Forward pass
                    u = int(u)
                    i = int(i)
                    user_emb = self.user_embeddings[u]
                    item_emb = self.item_embeddings[i]
                    
                    # Concatenate embeddings
                    x = np.concatenate([user_emb, item_emb])
                    
                    # Forward through MLP (simplified backprop)
                    for w, b in zip(self.weights[:-1], self.biases[:-1]):
                        x = np.maximum(0, np.dot(x, w) + b)  # ReLU
                    
                    # Output layer
                    pred = np.dot(x, self.weights[-1]) + self.biases[-1]
                    pred = np.clip(pred[0], 1, 5)
                    
                    # Simple gradient update (simplified)
                    error = rating - pred
                    total_loss += error**2
                    
                    # Update embeddings
                    self.user_embeddings[u] += self.alpha * error * item_emb
                    self.item_embeddings[i] += self.alpha * error * user_emb
            
            if self.verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{self.max_iterations}, Loss: {total_loss:.4f}")
        
        self.is_fitted = True
    
    def predict(self, user_id: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """Generate recommendations"""
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")
        
        user_emb = self.user_embeddings[user_id]
        predictions = {}
        
        for item_id in range(self.n_items):
            item_emb = self.item_embeddings[item_id]
            
            # Concatenate embeddings
            x = np.concatenate([user_emb, item_emb])
            
            # Forward through MLP
            for w, b in zip(self.weights[:-1], self.biases[:-1]):
                x = np.maximum(0, np.dot(x, w) + b)
            
            # Output
            pred = np.dot(x, self.weights[-1]) + self.biases[-1]
            predictions[item_id] = np.clip(pred[0], 1, 5)
        
        sorted_predictions = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
        return sorted_predictions[:n_recommendations]
