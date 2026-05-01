"""
Synthetic Dataset Generator for E-commerce Recommendation System
Generates realistic e-commerce datasets for development and testing.
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import random
from typing import Tuple

class DatasetGenerator:
    """Generate synthetic e-commerce datasets."""
    
    CATEGORIES = [
        'Electronics', 'Phones', 'Laptops', 'Gaming', 'Fashion',
        'Shoes', 'Watches', 'Home Appliances', 'Books', 'Beauty'
    ]
    
    BRANDS = [
        'Apple', 'Samsung', 'Sony', 'Dell', 'HP', 'Nike', 'Adidas',
        'Gucci', 'Louis Vuitton', 'Amazon', 'Google', 'Intel', 'NVIDIA',
        'LG', 'Asus', 'MSI', 'Canon', 'Nikon', 'DJI', 'GoPro'
    ]
    
    COUNTRIES = [
        'USA', 'UK', 'Canada', 'Germany', 'France', 'Japan', 'Australia',
        'India', 'Brazil', 'Mexico', 'Spain', 'Italy', 'Netherlands'
    ]
    
    def __init__(self, seed: int = 42):
        """Initialize the dataset generator."""
        np.random.seed(seed)
        random.seed(seed)
        
    def generate_products(self, n_products: int = 1000) -> pd.DataFrame:
        """Generate products dataset."""
        products = []
        
        descriptions = {
            'Electronics': [
                'High-performance electronic device',
                'Latest technology innovation',
                'Advanced digital equipment'
            ],
            'Phones': [
                'Smartphone with advanced camera system',
                'Latest flagship mobile phone',
                'Premium mobile device with fast processor'
            ],
            'Laptops': [
                'High-performance laptop for professionals',
                'Gaming laptop with RTX graphics',
                'Lightweight ultrabook for productivity'
            ],
            'Gaming': [
                'Gaming console with latest graphics',
                'Professional gaming keyboard',
                'Gaming headset with surround sound'
            ],
            'Fashion': [
                'Premium fashion clothing item',
                'Trendy apparel for everyday wear',
                'Designer fashion piece'
            ],
            'Shoes': [
                'Comfortable athletic shoes',
                'Formal dress shoes',
                'Casual sneakers for everyday'
            ],
            'Watches': [
                'Luxury smartwatch with health tracking',
                'Analog watch with premium design',
                'Sports watch with water resistance'
            ],
            'Home Appliances': [
                'Smart home appliance',
                'Energy-efficient kitchen device',
                'Modern home automation equipment'
            ],
            'Books': [
                'Best-selling novel',
                'Technical programming book',
                'Self-help motivational book'
            ],
            'Beauty': [
                'Premium skincare product',
                'Cosmetics with natural ingredients',
                'Hair care treatment product'
            ]
        }
        
        for i in range(n_products):
            category = np.random.choice(self.CATEGORIES)
            product_id = f'PROD_{i+1:05d}'
            brand = np.random.choice(self.BRANDS)
            
            base_price = np.random.exponential(scale=300) + 10
            price = round(base_price, 2)
            
            products.append({
                'product_id': product_id,
                'product_name': f'{brand} {category} Product {i+1}',
                'category': category,
                'subcategory': category,
                'brand': brand,
                'price': price,
                'rating': round(np.random.beta(8, 2) * 5, 1),
                'stock_quantity': np.random.randint(0, 500),
                'description': np.random.choice(descriptions[category]),
                'features': f'Feature A, Feature B, Feature C',
                'tags': f'{category.lower()}, {brand.lower()}, premium'
            })
        
        return pd.DataFrame(products)
    
    def generate_users(self, n_users: int = 500) -> pd.DataFrame:
        """Generate users dataset."""
        users = []
        
        for i in range(n_users):
            user_id = f'USER_{i+1:04d}'
            users.append({
                'user_id': user_id,
                'age': np.random.randint(18, 75),
                'gender': np.random.choice(['M', 'F', 'Other']),
                'country': np.random.choice(self.COUNTRIES),
                'favorite_category': np.random.choice(self.CATEGORIES),
                'preferred_brand': np.random.choice(self.BRANDS),
                'budget': np.random.randint(50, 5000)
            })
        
        return pd.DataFrame(users)
    
    def generate_ratings(self, products_df: pd.DataFrame, users_df: pd.DataFrame,
                        n_ratings: int = 20000) -> pd.DataFrame:
        """Generate ratings dataset."""
        ratings = []
        
        start_date = datetime.now() - timedelta(days=365)
        
        user_ids = users_df['user_id'].values
        product_ids = products_df['product_id'].values
        
        for _ in range(n_ratings):
            user_id = np.random.choice(user_ids)
            product_id = np.random.choice(product_ids)
            rating = np.random.randint(1, 6)
            timestamp = start_date + timedelta(days=np.random.randint(0, 365))
            
            ratings.append({
                'user_id': user_id,
                'product_id': product_id,
                'rating': rating,
                'timestamp': timestamp
            })
        
        # Remove duplicates, keeping the most recent
        ratings_df = pd.DataFrame(ratings)
        ratings_df = ratings_df.sort_values('timestamp').drop_duplicates(
            subset=['user_id', 'product_id'], keep='last'
        ).reset_index(drop=True)
        
        return ratings_df
    
    def generate_user_preferences(self, users_df: pd.DataFrame) -> pd.DataFrame:
        """Generate user preferences dataset."""
        preferences = []
        
        for _, user in users_df.iterrows():
            preferences.append({
                'user_id': user['user_id'],
                'preferred_category': user['favorite_category'],
                'max_budget': user['budget'],
                'favorite_brand': user['preferred_brand'],
                'preferred_price_range': f'${np.random.randint(10, user["budget"])}-${user["budget"]}'
            })
        
        return pd.DataFrame(preferences)
    
    def generate_reviews(self, ratings_df: pd.DataFrame) -> pd.DataFrame:
        """Generate reviews dataset."""
        review_texts = [
            'Great product, highly satisfied!',
            'Good quality but expensive',
            'Excellent value for money',
            'Not as expected, poor quality',
            'Amazing! Exceeded expectations',
            'Decent product, worth trying',
            'Could be better, average',
            'Fantastic, would buy again',
            'Disappointed with this purchase',
            'Perfect for my needs!',
            'Reasonable price and quality',
            'Best purchase ever made',
            'Not recommended, poor experience',
            'Exceptional customer service',
            'Good product, fast delivery'
        ]
        
        sentiments = ['Positive', 'Positive', 'Positive', 'Negative', 'Positive',
                     'Positive', 'Neutral', 'Positive', 'Negative', 'Positive',
                     'Positive', 'Positive', 'Negative', 'Positive', 'Positive']
        
        reviews = []
        for idx, (_, rating) in enumerate(ratings_df.iterrows()):
            reviews.append({
                'review_id': f'REV_{idx+1:06d}',
                'user_id': rating['user_id'],
                'product_id': rating['product_id'],
                'review_text': np.random.choice(review_texts),
                'sentiment': sentiments[np.random.randint(0, len(sentiments))]
            })
        
        return pd.DataFrame(reviews)
    
    def generate_all_datasets(self, output_dir: str = 'datasets',
                             n_products: int = 1000,
                             n_users: int = 500,
                             n_ratings: int = 20000) -> None:
        """Generate all datasets and save to CSV files."""
        os.makedirs(output_dir, exist_ok=True)
        
        print("Generating products...")
        products_df = self.generate_products(n_products)
        products_df.to_csv(f'{output_dir}/products.csv', index=False)
        print(f"✓ Generated {len(products_df)} products")
        
        print("Generating users...")
        users_df = self.generate_users(n_users)
        users_df.to_csv(f'{output_dir}/users.csv', index=False)
        print(f"✓ Generated {len(users_df)} users")
        
        print("Generating ratings...")
        ratings_df = self.generate_ratings(products_df, users_df, n_ratings)
        ratings_df.to_csv(f'{output_dir}/ratings.csv', index=False)
        print(f"✓ Generated {len(ratings_df)} ratings")
        
        print("Generating user preferences...")
        prefs_df = self.generate_user_preferences(users_df)
        prefs_df.to_csv(f'{output_dir}/user_preferences.csv', index=False)
        print(f"✓ Generated user preferences")
        
        print("Generating reviews...")
        reviews_df = self.generate_reviews(ratings_df)
        reviews_df.to_csv(f'{output_dir}/reviews.csv', index=False)
        print(f"✓ Generated {len(reviews_df)} reviews")
        
        print(f"\n✓ All datasets generated successfully in '{output_dir}' directory!")
        return products_df, users_df, ratings_df, prefs_df, reviews_df


def main():
    """Generate all datasets."""
    generator = DatasetGenerator(seed=42)
    generator.generate_all_datasets(
        output_dir='datasets',
        n_products=1000,
        n_users=500,
        n_ratings=20000
    )


if __name__ == '__main__':
    main()
