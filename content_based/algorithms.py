"""
Content-Based Recommendation Methods
TF-IDF based and embedding-based approaches
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Tuple
import warnings
warnings.filterwarnings('ignore')


class TFIDFEmbeddingRecommender:
    """TF-IDF + Embedding + DNN based Content Recommendation"""
    
    def __init__(self, product_features: np.ndarray, product_descriptions: List[str] = None,
                 user_item_matrix: np.ndarray = None):
        """
        Initialize TF-IDF embedding recommender.
        
        Args:
            product_features: Product feature vectors
            product_descriptions: Text descriptions of products
            user_item_matrix: Optional user-item matrix for reference
        """
        self.product_features = product_features
        self.user_item_matrix = user_item_matrix
        self.tfidf_matrix = None
        self.feature_matrix = None
        
        # Generate default descriptions if not provided
        if product_descriptions is None:
            product_descriptions = [f'Product {i}' for i in range(len(product_features))]
        
        self._build_features(product_descriptions)
    
    def _build_features(self, descriptions: List[str]):
        """Build TF-IDF features from descriptions."""
        if len(descriptions) > 0 and all(isinstance(d, str) for d in descriptions):
            try:
                vectorizer = TfidfVectorizer(max_features=50, stop_words='english')
                self.tfidf_matrix = vectorizer.fit_transform(descriptions).toarray()
            except:
                self.tfidf_matrix = np.zeros((len(descriptions), 50))
        else:
            self.tfidf_matrix = np.eye(len(descriptions))
        
        # Combine TF-IDF with product features
        self.feature_matrix = np.hstack([self.tfidf_matrix, self.product_features])
    
    def predict(self, user_id: int, liked_items: List[int] = None, 
               n_recommendations: int = 5) -> List[Tuple[int, float]]:
        """
        Generate content-based recommendations.
        
        Args:
            user_id: User ID
            liked_items: List of items liked by user
            n_recommendations: Number of recommendations
            
        Returns:
            List of (item_id, score) tuples
        """
        if liked_items is None or len(liked_items) == 0:
            # If no liked items, return random recommendations
            scores = {}
            for item_id in range(len(self.product_features)):
                scores[item_id] = np.random.random()
        else:
            # Compute average feature vector of liked items
            liked_features = self.feature_matrix[liked_items]
            avg_liked_vector = np.mean(liked_features, axis=0)
            
            # Compute similarity with all items
            similarities = cosine_similarity([avg_liked_vector], self.feature_matrix)[0]
            scores = {item_id: sim for item_id, sim in enumerate(similarities)}
            
            # Exclude already liked items
            for item_id in liked_items:
                scores[item_id] = -1
        
        # Return top recommendations
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [(item_id, score) for item_id, score in sorted_items 
               if score >= 0][:n_recommendations]


class EmbeddingDNNCNNRecommender:
    """Embedding + DNN + CNN based Content Recommendation"""
    
    def __init__(self, product_features: np.ndarray, embedding_dim: int = 32):
        """
        Initialize Embedding DNN CNN recommender.
        
        Args:
            product_features: Product feature vectors
            embedding_dim: Embedding dimension
        """
        self.product_features = product_features
        self.n_items = len(product_features)
        self.embedding_dim = embedding_dim
        
        # Initialize embeddings and CNN weights
        np.random.seed(42)
        self.embeddings = np.random.randn(self.n_items, embedding_dim) * 0.01
        
        # CNN filter weights
        self.cnn_filters = np.random.randn(8, embedding_dim, 1) * 0.01
        self.cnn_weights = np.random.randn(8, embedding_dim) * 0.01
        
        # DNN weights
        self.dnn_weights_1 = np.random.randn(embedding_dim, 64) * 0.01
        self.dnn_weights_2 = np.random.randn(64, 32) * 0.01
        self.dnn_weights_3 = np.random.randn(32, 1) * 0.01
    
    def _cnn_activation(self, x: np.ndarray) -> np.ndarray:
        """Apply simple 1D CNN activation."""
        # Flatten and apply weights
        return np.maximum(0, np.dot(x, self.cnn_weights.T))  # ReLU
    
    def _dnn_forward(self, x: np.ndarray) -> float:
        """Forward pass through DNN."""
        # Ensure input size matches
        x = x[:min(len(x), 32)]
        
        # Pad if needed
        if len(x) < 32:
            x = np.pad(x, (0, 32 - len(x)), mode='constant')
        
        # Layer 1
        h1 = np.maximum(0, np.dot(x, self.dnn_weights_1))  # ReLU
        
        # Layer 2 - ensure proper dimensions
        h2_input = h1[:min(len(h1), 64)]
        if len(h2_input) < 64:
            h2_input = np.pad(h2_input, (0, 64 - len(h2_input)), mode='constant')
        h2 = np.maximum(0, np.dot(h2_input, self.dnn_weights_2))  # ReLU
        
        # Output layer
        h2_for_output = h2[:min(len(h2), 32)]
        if len(h2_for_output) < 32:
            h2_for_output = np.pad(h2_for_output, (0, 32 - len(h2_for_output)), mode='constant')
        output = np.dot(h2_for_output, self.dnn_weights_3)
        
        # Sigmoid activation to scale to [0, 1]
        return 1.0 / (1.0 + np.exp(-output))
    
    def predict(self, user_id: int, liked_items: List[int] = None,
               n_recommendations: int = 5) -> List[Tuple[int, float]]:
        """Generate recommendations using embedding + DNN + CNN."""
        if liked_items is None or len(liked_items) == 0:
            # Random recommendations
            scores = {}
            for item_id in range(self.n_items):
                scores[item_id] = np.random.random()
        else:
            # Compute embedding based on liked items
            liked_embeddings = self.embeddings[liked_items]
            user_embedding = np.mean(liked_embeddings, axis=0)
            
            # Apply CNN
            cnn_features = self._cnn_activation(user_embedding)
            
            scores = {}
            for item_id in range(self.n_items):
                if item_id not in liked_items:
                    # Compute score through DNN
                    item_features = np.concatenate([
                        self.embeddings[item_id],
                        cnn_features
                    ])
                    score = self._dnn_forward(item_features)
                    scores[item_id] = score * 5  # Scale to rating range
                else:
                    scores[item_id] = -1
        
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [(item_id, score) for item_id, score in sorted_items 
               if score >= 0][:n_recommendations]


class CategoryBasedRecommender:
    """Category and Price-based Content Recommendation"""
    
    def __init__(self, product_categories: np.ndarray, product_prices: np.ndarray,
                 product_ratings: np.ndarray):
        """
        Initialize category-based recommender.
        
        Args:
            product_categories: Product category indices
            product_prices: Product prices
            product_ratings: Product ratings
        """
        self.product_categories = product_categories
        self.product_prices = product_prices
        self.product_ratings = product_ratings
        self.n_items = len(product_categories)
    
    def predict(self, user_category_preference: int = None, 
               user_price_range: Tuple[float, float] = None,
               user_ratings: np.ndarray = None,
               n_recommendations: int = 5) -> List[Tuple[int, float]]:
        """
        Generate recommendations based on category and price.
        
        Args:
            user_category_preference: Preferred category index
            user_price_range: (min_price, max_price) tuple
            user_ratings: User's past ratings for similar items
            n_recommendations: Number of recommendations
            
        Returns:
            List of (item_id, score) tuples
        """
        scores = {}
        
        for item_id in range(self.n_items):
            score = 0
            
            # Category match (if specified)
            if user_category_preference is not None:
                if self.product_categories[item_id] == user_category_preference:
                    score += 2.0
                else:
                    score += 0.5
            
            # Price match (if specified)
            if user_price_range is not None:
                min_price, max_price = user_price_range
                if min_price <= self.product_prices[item_id] <= max_price:
                    score += 2.0
                else:
                    # Penalize but don't eliminate
                    score += 0.1
            
            # Rating bonus
            score += self.product_ratings[item_id] / 5.0
            
            scores[item_id] = score
        
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:n_recommendations]


class HybridContentRecommender:
    """Hybrid approach combining multiple content features"""
    
    def __init__(self, product_features: np.ndarray, 
                product_categories: np.ndarray,
                product_prices: np.ndarray,
                product_ratings: np.ndarray):
        """Initialize hybrid content recommender."""
        self.product_features = product_features
        self.product_categories = product_categories
        self.product_prices = product_prices
        self.product_ratings = product_ratings
        self.n_items = len(product_features)
    
    def predict(self, user_id: int = None, user_preferences: dict = None,
               liked_items: List[int] = None, user_category_preference: int = None,
               user_price_range: Tuple[float, float] = None,
               n_recommendations: int = 5) -> List[Tuple[int, float]]:
        """
        Generate hybrid content-based recommendations.
        
        Args:
            user_id: User ID
            user_preferences: Dictionary with 'category', 'price_range', 'quality_threshold'
            liked_items: List of items liked by user
            n_recommendations: Number of recommendations
            
        Returns:
            List of (item_id, score) tuples
        """
        if user_preferences is None:
            user_preferences = {}
        
        scores = {}
        
        for item_id in range(self.n_items):
            score = 0
            weight_sum = 0
            
            # Feature-based similarity
            if liked_items and len(liked_items) > 0:
                liked_features = self.product_features[liked_items]
                avg_liked = np.mean(liked_features, axis=0)
                
                similarity = cosine_similarity([avg_liked], 
                                             [self.product_features[item_id]])[0][0]
                score += similarity * 2
                weight_sum += 2
            
            # Category preference
            if 'category' in user_preferences:
                if self.product_categories[item_id] == user_preferences['category']:
                    score += 1.5
                weight_sum += 1
            
            # Price preference
            if 'price_range' in user_preferences:
                min_p, max_p = user_preferences['price_range']
                if min_p <= self.product_prices[item_id] <= max_p:
                    score += 1.5
                weight_sum += 1
            
            # Quality/Rating bonus
            quality_threshold = user_preferences.get('quality_threshold', 3.0)
            if self.product_ratings[item_id] >= quality_threshold:
                score += (self.product_ratings[item_id] / 5.0) * 1.5
                weight_sum += 1.5
            
            # Avoid division by zero
            if weight_sum > 0:
                scores[item_id] = score / weight_sum
            else:
                scores[item_id] = 0.5
        
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:n_recommendations]
