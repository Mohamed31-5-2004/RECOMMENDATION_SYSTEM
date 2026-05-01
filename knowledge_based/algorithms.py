"""
Knowledge-Based Recommendation Methods
Rule-based and constraint-based approaches
"""

import numpy as np
from typing import List, Tuple, Dict
import warnings
warnings.filterwarnings('ignore')


class RuleBasedRecommender:
    """Rule-based Recommendation System"""
    
    def __init__(self, products_df, users_df):
        """
        Initialize rule-based recommender.
        
        Args:
            products_df: Products DataFrame with category, price, rating, brand
            users_df: Users DataFrame with preferences
        """
        self.products_df = products_df
        self.users_df = users_df
        self.rules = []
        self._build_rules()
    
    def _build_rules(self):
        """Build recommendation rules from data."""
        self.rules = [
            {
                'name': 'High-rated electronics rule',
                'conditions': lambda p: p['category'] == 'Electronics' and p['rating'] >= 4.0,
                'priority': 3
            },
            {
                'name': 'Budget phone rule',
                'conditions': lambda p: p['category'] == 'Phones' and p['price'] < 500,
                'priority': 2
            },
            {
                'name': 'Premium fashion rule',
                'conditions': lambda p: p['category'] == 'Fashion' and p['rating'] >= 4.5,
                'priority': 3
            },
            {
                'name': 'Value gaming rule',
                'conditions': lambda p: p['category'] == 'Gaming' and p['price'] < 300,
                'priority': 2
            },
            {
                'name': 'Popular books rule',
                'conditions': lambda p: p['category'] == 'Books' and p['rating'] >= 3.5,
                'priority': 1
            },
            {
                'name': 'High-stock products rule',
                'conditions': lambda p: p['stock_quantity'] > 100,
                'priority': 1
            },
            {
                'name': 'Luxury items rule',
                'conditions': lambda p: p['brand'] in ['Gucci', 'Louis Vuitton', 'Apple'] 
                                       and p['rating'] >= 4.0,
                'priority': 2
            }
        ]
    
    def predict(self, user_id: int = None, user_category: str = None,
               user_budget: float = None, n_recommendations: int = 5) -> List[Tuple[int, float]]:
        """
        Generate recommendations using rules.
        
        Args:
            user_id: User ID
            user_category: Preferred category
            user_budget: Budget constraint
            n_recommendations: Number of recommendations
            
        Returns:
            List of (product_idx, score) tuples
        """
        if user_id is not None and user_id < len(self.users_df):
            user = self.users_df.iloc[user_id]
            user_category = user.get('favorite_category', user_category)
            user_budget = user.get('budget', user_budget)
        
        scores = {}
        
        for product_idx, (_, product) in enumerate(self.products_df.iterrows()):
            product_dict = product.to_dict()
            score = 0
            
            # Apply category preference if specified
            if user_category and product_dict['category'] == user_category:
                score += 1.0
            
            # Apply budget constraint if specified
            if user_budget and product_dict['price'] > user_budget:
                # Skip products exceeding budget or give lower score
                score -= 2.0
            
            # Apply rules
            for rule in self.rules:
                try:
                    if rule['conditions'](product_dict):
                        score += rule['priority'] * 0.5
                except:
                    pass
            
            if score > -1:  # Don't completely exclude, but penalize over-budget
                scores[product_idx] = score
        
        # Sort by score
        sorted_products = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_products[:n_recommendations]


class ConstraintBasedRecommender:
    """Constraint-based Recommendation System"""
    
    def __init__(self, products_df):
        """
        Initialize constraint-based recommender.
        
        Args:
            products_df: Products DataFrame
        """
        self.products_df = products_df
    
    def _apply_constraints(self, constraints: Dict) -> np.ndarray:
        """
        Apply constraints to filter products.
        
        Constraint types:
        - 'category': str or list - product category
        - 'price_min': float - minimum price
        - 'price_max': float - maximum price
        - 'rating_min': float - minimum rating
        - 'brands': list - allowed brands
        - 'in_stock': bool - must have inventory
        
        Returns:
            Boolean mask of products satisfying constraints
        """
        mask = np.ones(len(self.products_df), dtype=bool)
        
        # Category constraint
        if 'category' in constraints:
            categories = constraints['category']
            if isinstance(categories, str):
                categories = [categories]
            mask &= self.products_df['category'].isin(categories).values
        
        # Price constraints
        if 'price_min' in constraints:
            mask &= (self.products_df['price'] >= constraints['price_min']).values
        
        if 'price_max' in constraints:
            mask &= (self.products_df['price'] <= constraints['price_max']).values
        
        # Rating constraint
        if 'rating_min' in constraints:
            mask &= (self.products_df['rating'] >= constraints['rating_min']).values
        
        # Brand constraint
        if 'brands' in constraints:
            brands = constraints['brands']
            if isinstance(brands, str):
                brands = [brands]
            mask &= self.products_df['brand'].isin(brands).values
        
        # Stock constraint
        if constraints.get('in_stock', False):
            mask &= (self.products_df['stock_quantity'] > 0).values
        
        return mask
    
    def predict(self, constraints: Dict = None, n_recommendations: int = 5) -> List[Tuple[int, float]]:
        """
        Generate recommendations satisfying constraints.
        
        Args:
            constraints: Dictionary of constraints to apply
            n_recommendations: Number of recommendations
            
        Returns:
            List of (product_idx, score) tuples
        """
        if constraints is None:
            constraints = {}
        
        # Apply constraints
        valid_mask = self._apply_constraints(constraints)
        valid_indices = np.where(valid_mask)[0]
        
        if len(valid_indices) == 0:
            # No products satisfy constraints, relax them slightly
            relaxed_constraints = constraints.copy()
            
            # Try removing rating constraint first
            if 'rating_min' in relaxed_constraints:
                del relaxed_constraints['rating_min']
                valid_mask = self._apply_constraints(relaxed_constraints)
                valid_indices = np.where(valid_mask)[0]
            
            # Try relaxing price constraints
            if len(valid_indices) == 0 and 'price_max' in relaxed_constraints:
                relaxed_constraints['price_max'] *= 1.2
                valid_mask = self._apply_constraints(relaxed_constraints)
                valid_indices = np.where(valid_mask)[0]
        
        # Score valid products by rating and price
        scores = {}
        for product_idx in valid_indices:
            product = self.products_df.iloc[product_idx]
            
            # Combine rating and price factors
            score = product['rating'] / 5.0 * 3  # Rating weight
            
            # Price factor (prefer lower price if budget allows)
            if 'price_max' in constraints:
                price_score = 1 - (product['price'] / constraints['price_max'])
                score += max(0, price_score)
            
            scores[product_idx] = score
        
        # Sort by score
        sorted_products = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_products[:n_recommendations]


class HybridConstraintRecommender:
    """Hybrid Constraint + Rule-Based Recommendation"""
    
    def __init__(self, products_df, users_df):
        """Initialize hybrid recommender."""
        self.rule_recommender = RuleBasedRecommender(products_df, users_df)
        self.constraint_recommender = ConstraintBasedRecommender(products_df)
        self.products_df = products_df
        self.users_df = users_df
    
    def predict(self, user_id: int = None, constraints: Dict = None,
               preferences: Dict = None, n_recommendations: int = 5) -> List[Tuple[int, float]]:
        """
        Generate hybrid recommendations.
        
        Args:
            user_id: User ID to personalize
            constraints: Hard constraints to satisfy
            preferences: Soft preferences (may be relaxed)
            n_recommendations: Number of recommendations
            
        Returns:
            List of (product_idx, score) tuples
        """
        # Get recommendations from both approaches
        rule_recs = self.rule_recommender.predict(
            user_id=user_id,
            n_recommendations=n_recommendations * 2
        )
        
        constraint_recs = self.constraint_recommender.predict(
            constraints=constraints or {},
            n_recommendations=n_recommendations * 2
        )
        
        # Merge and weight recommendations
        combined_scores = {}
        
        for product_idx, score in rule_recs:
            combined_scores[product_idx] = combined_scores.get(product_idx, 0) + score * 0.6
        
        for product_idx, score in constraint_recs:
            combined_scores[product_idx] = combined_scores.get(product_idx, 0) + score * 0.4
        
        # Apply soft preferences if any
        if preferences:
            for product_idx in combined_scores:
                product = self.products_df.iloc[product_idx]
                
                # Category preference bonus
                if 'preferred_category' in preferences:
                    if product['category'] == preferences['preferred_category']:
                        combined_scores[product_idx] *= 1.2
                
                # Brand preference bonus
                if 'preferred_brand' in preferences:
                    if product['brand'] == preferences['preferred_brand']:
                        combined_scores[product_idx] *= 1.15
        
        # Sort and return
        sorted_products = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_products[:n_recommendations]


class CritiquingRecommender:
    """Interactive Critiquing-based Recommendation"""
    
    def __init__(self, products_df):
        """Initialize critiquing recommender."""
        self.products_df = products_df
    
    def get_similar_products(self, product_idx: int, n_recommendations: int = 5) -> List[Tuple[int, float]]:
        """Get similar products for refinement."""
        product = self.products_df.iloc[product_idx]
        
        scores = {}
        for idx, (_, other_product) in enumerate(self.products_df.iterrows()):
            if idx != product_idx:
                score = 0
                
                # Same category bonus
                if product['category'] == other_product['category']:
                    score += 2.0
                
                # Similar price
                price_diff = abs(product['price'] - other_product['price'])
                max_price = self.products_df['price'].max()
                score += (1 - price_diff / max_price)
                
                # Similar or better rating
                if other_product['rating'] >= product['rating']:
                    score += 1.0
                
                scores[idx] = score
        
        sorted_products = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_products[:n_recommendations]
    
    def refine_based_critique(self, product_idx: int, critique: Dict) -> List[Tuple[int, float]]:
        """
        Refine recommendations based on user critique.
        
        Critique types:
        - 'too_expensive': Reduce price preference
        - 'not_expensive_enough': Increase price
        - 'wrong_category': Change category
        - 'not_popular_enough': Increase rating requirement
        - 'better_brand': Prefer specific brand
        
        Returns:
            Refined recommendations
        """
        product = self.products_df.iloc[product_idx]
        constraints = {}
        preferences = {}
        
        # Build constraints and preferences based on critique
        if 'too_expensive' in critique:
            price_reduction = critique.get('too_expensive', 0.8)
            constraints['price_max'] = product['price'] * price_reduction
        
        if 'not_expensive_enough' in critique:
            price_increase = critique.get('not_expensive_enough', 1.2)
            constraints['price_min'] = product['price'] * price_increase
        
        if 'wrong_category' in critique:
            preferred_category = critique['wrong_category']
            constraints['category'] = preferred_category
        
        if 'not_popular_enough' in critique:
            constraints['rating_min'] = critique.get('rating_threshold', 4.0)
        
        if 'better_brand' in critique:
            preferences['preferred_brand'] = critique['better_brand']
        
        # Use constraint-based recommender with updated constraints
        recommender = ConstraintBasedRecommender(self.products_df)
        recommendations = recommender.predict(constraints=constraints, n_recommendations=10)
        
        # Apply brand preferences
        if 'preferred_brand' in preferences:
            for idx, (product_idx, score) in enumerate(recommendations):
                if self.products_df.iloc[product_idx]['brand'] == preferences['preferred_brand']:
                    recommendations[idx] = (product_idx, score * 1.3)
        
        return sorted(recommendations, key=lambda x: x[1], reverse=True)[:5]
