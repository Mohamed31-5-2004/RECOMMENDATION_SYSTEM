"""
Data loading utilities for the recommendation system.
Handles loading and preprocessing of datasets.
"""

import pandas as pd
import numpy as np
import os
from typing import Tuple, Dict, Optional
from utils.data_generator import DatasetGenerator


class DataLoader:
    """Load and preprocess e-commerce datasets."""
    
    def __init__(self, data_dir: str = 'datasets'):
        """Initialize the data loader."""
        self.data_dir = data_dir
        self.products = None
        self.users = None
        self.ratings = None
        self.user_preferences = None
        self.reviews = None
        
    def ensure_datasets_exist(self) -> None:
        """Generate datasets if they don't exist."""
        required_files = [
            'products.csv', 'users.csv', 'ratings.csv',
            'user_preferences.csv', 'reviews.csv'
        ]
        
        os.makedirs(self.data_dir, exist_ok=True)
        
        # Check if all files exist
        missing_files = [f for f in required_files if not os.path.exists(
            os.path.join(self.data_dir, f)
        )]
        
        if missing_files:
            print(f"Missing datasets detected. Generating {len(missing_files)} file(s)...")
            generator = DatasetGenerator(seed=42)
            generator.generate_all_datasets(self.data_dir)
    
    def load_all_datasets(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, 
                                        pd.DataFrame, pd.DataFrame]:
        """Load all datasets from CSV files."""
        self.ensure_datasets_exist()
        
        self.products = pd.read_csv(os.path.join(self.data_dir, 'products.csv'))
        self.users = pd.read_csv(os.path.join(self.data_dir, 'users.csv'))
        self.ratings = pd.read_csv(os.path.join(self.data_dir, 'ratings.csv'))
        self.user_preferences = pd.read_csv(os.path.join(
            self.data_dir, 'user_preferences.csv'))
        self.reviews = pd.read_csv(os.path.join(self.data_dir, 'reviews.csv'))
        
        return self.products, self.users, self.ratings, self.user_preferences, self.reviews
    
    def get_user_item_matrix(self, metric: str = 'rating') -> pd.DataFrame:
        """
        Create user-item interaction matrix.
        
        Args:
            metric: 'rating' for ratings matrix or 'count' for interaction count
        
        Returns:
            User-item matrix (rows: users, columns: products)
        """
        if self.ratings is None:
            self.load_all_datasets()
        
        if metric == 'rating':
            matrix = self.ratings.pivot_table(
                index='user_id',
                columns='product_id',
                values='rating',
                fill_value=0
            )
        else:
            matrix = self.ratings.pivot_table(
                index='user_id',
                columns='product_id',
                values='rating',
                aggfunc='count',
                fill_value=0
            )
        
        return matrix
    
    def get_product_features(self) -> np.ndarray:
        """
        Get product features for content-based methods.
        
        Returns:
            Feature matrix (products x features)
        """
        if self.products is None:
            self.load_all_datasets()
        
        # Create simple numerical features from categorical data
        products_copy = self.products.copy()
        
        # Encode categorical features
        category_dummies = pd.get_dummies(products_copy['category'], prefix='cat')
        brand_dummies = pd.get_dummies(products_copy['brand'], prefix='brand')
        
        # Normalize numerical features
        price_norm = (products_copy['price'] - products_copy['price'].min()) / \
                     (products_copy['price'].max() - products_copy['price'].min())
        rating_norm = products_copy['rating'] / 5.0
        
        # Combine features
        features = pd.concat([
            pd.DataFrame({'price': price_norm, 'rating': rating_norm}),
            category_dummies,
            brand_dummies
        ], axis=1)
        
        return features.values
    
    def get_dataset_statistics(self) -> Dict:
        """Get statistics about the datasets."""
        if self.products is None:
            self.load_all_datasets()
        
        n_ratings_per_user = self.ratings.groupby('user_id').size()
        n_ratings_per_product = self.ratings.groupby('product_id').size()
        
        stats = {
            'n_products': len(self.products),
            'n_users': len(self.users),
            'n_ratings': len(self.ratings),
            'n_reviews': len(self.reviews),
            'avg_rating': self.ratings['rating'].mean(),
            'sparsity': 1 - (len(self.ratings) / (len(self.users) * len(self.products))),
            'avg_ratings_per_user': n_ratings_per_user.mean(),
            'avg_ratings_per_product': n_ratings_per_product.mean(),
            'categories': self.products['category'].nunique(),
            'brands': self.products['brand'].nunique(),
        }
        
        return stats
    
    def get_user_profile(self, user_id: str) -> Dict:
        """Get user profile information."""
        if self.users is None:
            self.load_all_datasets()
        
        user = self.users[self.users['user_id'] == user_id]
        if user.empty:
            return None
        
        user_data = user.iloc[0].to_dict()
        
        # Add user's ratings
        user_ratings = self.ratings[self.ratings['user_id'] == user_id]
        user_data['n_ratings'] = len(user_ratings)
        user_data['avg_rating_given'] = user_ratings['rating'].mean()
        
        return user_data
    
    def get_product_info(self, product_id: str) -> Dict:
        """Get product information."""
        if self.products is None:
            self.load_all_datasets()
        
        product = self.products[self.products['product_id'] == product_id]
        if product.empty:
            return None
        
        return product.iloc[0].to_dict()
    
    def sample_user_preferences(self, n_users: int = 5) -> Dict[str, list]:
        """Sample user preferences for demonstration."""
        if self.user_preferences is None:
            self.load_all_datasets()
        
        samples = self.user_preferences.sample(min(n_users, len(self.user_preferences)))
        
        return {
            'user_ids': samples['user_id'].tolist(),
            'categories': samples['preferred_category'].tolist(),
            'brands': samples['favorite_brand'].tolist(),
            'budgets': samples['max_budget'].tolist()
        }
