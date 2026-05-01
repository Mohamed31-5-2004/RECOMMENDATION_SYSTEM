"""
Knowledge-Based Recommendation System
Constraint-based approach for product configuration and recommendation
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from utils.base_recommender import BaseRecommender


class KnowledgeBasedRecommender(BaseRecommender):
    """
    Knowledge-Based Recommender using Constraint Satisfaction
    
    Used when collaborative and content-based approaches have limitations:
    - New users/items (cold start)
    - Complex product requirements
    - Complex user needs
    
    Approach:
    1. Capture item attributes as constraints
    2. Allow users to specify requirements/preferences
    3. Match items against user constraints
    4. Rank by similarity to requirements
    """
    
    def __init__(self):
        super().__init__("KnowledgeBasedRecommender")
        
        self.product_catalog = None
        self.attributes = None
        self.attribute_ranges = {}
        self.user_constraints = {}
    
    def fit(self, product_catalog: pd.DataFrame):
        """
        Initialize knowledge base with product catalog
        
        Args:
            product_catalog: DataFrame with columns for each product attribute
                            Expected columns: item_id, price, category, brand, etc.
        """
        self.product_catalog = product_catalog.copy()
        self.attributes = [col for col in product_catalog.columns if col != 'item_id']
        
        # Extract attribute ranges
        for attr in self.attributes:
            if product_catalog[attr].dtype in [np.float64, np.int64]:
                # Numeric attribute
                self.attribute_ranges[attr] = {
                    'type': 'numeric',
                    'min': product_catalog[attr].min(),
                    'max': product_catalog[attr].max()
                }
            else:
                # Categorical attribute
                unique_vals = product_catalog[attr].unique().tolist()
                self.attribute_ranges[attr] = {
                    'type': 'categorical',
                    'values': unique_vals
                }
        
        self.is_fitted = True
    
    def set_user_constraints(self, user_id: int, constraints: Dict[str, Any]):
        """
        Set user preferences/constraints
        
        Args:
            user_id: User identifier
            constraints: Dict mapping attribute -> constraint value or range
                        Examples:
                        - {'price': (100, 500), 'category': 'Electronics'}
                        - {'rating': 4.0, 'brand': ['Brand_A', 'Brand_B']}
        """
        self.user_constraints[user_id] = constraints
    
    def _matches_constraints(self, item: pd.Series, constraints: Dict) -> Tuple[bool, float]:
        """
        Check if item matches user constraints
        
        Returns:
            (is_match: bool, match_score: float)
        """
        match_score = 0
        total_constraints = 0
        
        for attr, constraint_val in constraints.items():
            if attr not in item.index:
                continue
            
            total_constraints += 1
            item_val = item[attr]
            
            if isinstance(constraint_val, (list, tuple)):
                if len(constraint_val) == 2 and isinstance(constraint_val[0], (int, float)):
                    # Range constraint [min, max]
                    min_val, max_val = constraint_val
                    if min_val <= item_val <= max_val:
                        # Calculate how close to ideal
                        mid = (min_val + max_val) / 2
                        distance = abs(item_val - mid) / max(abs(min_val), abs(max_val))
                        match_score += max(0, 1 - distance)
                    else:
                        return False, 0  # Hard constraint violated
                else:
                    # List of acceptable values
                    if item_val in constraint_val:
                        match_score += 1
                    else:
                        return False, 0  # Hard constraint violated
            
            elif isinstance(constraint_val, (int, float)):
                # Exact numeric constraint or threshold
                if item_val >= constraint_val:
                    match_score += 1
                else:
                    return False, 0
            
            else:
                # Categorical constraint
                if item_val == constraint_val:
                    match_score += 1
                else:
                    return False, 0
        
        match_score = match_score / total_constraints if total_constraints > 0 else 0
        
        return True, match_score
    
    def predict(self, user_id: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """
        Generate recommendations based on user constraints
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")
        
        if user_id not in self.user_constraints:
            # No constraints set, return popular items
            return self._get_popular_items(n_recommendations)
        
        constraints = self.user_constraints[user_id]
        
        # Find matching items and score them
        matches = []
        for idx, item in self.product_catalog.iterrows():
            is_match, score = self._matches_constraints(item, constraints)
            
            if is_match:
                item_id = int(item['item_id'])
                matches.append((item_id, score))
        
        # Sort by score
        matches.sort(key=lambda x: x[1], reverse=True)
        
        return matches[:n_recommendations]
    
    def _get_popular_items(self, n: int) -> List[Tuple[int, float]]:
        """Return top-rated items as fallback"""
        if 'rating_avg' in self.product_catalog.columns:
            popular = self.product_catalog.nlargest(n, 'rating_avg')[['item_id', 'rating_avg']]
            return [(int(row['item_id']), row['rating_avg']) 
                   for _, row in popular.iterrows()]
        else:
            # Random recommendation
            items = self.product_catalog['item_id'].tolist()
            scores = np.random.rand(len(items))
            return list(zip(items, scores))[:n]
    
    def get_attribute_info(self, attribute: str) -> Dict:
        """Get information about an attribute"""
        if attribute not in self.attribute_ranges:
            return None
        return self.attribute_ranges[attribute]
    
    def explain_recommendation(self, item_id: int, constraints: Dict[str, Any]) -> str:
        """
        Provide explanation for why item was recommended
        
        Returns:
            Explanation string
        """
        if self.product_catalog is None:
            return "Knowledge base not initialized"
        
        item = self.product_catalog[self.product_catalog['item_id'] == item_id]
        if item.empty:
            return f"Item {item_id} not found"
        
        item = item.iloc[0]
        explanation = f"Product {item_id} recommended because:\n"
        
        for attr, constraint_val in constraints.items():
            if attr not in item.index:
                continue
            
            item_val = item[attr]
            
            if isinstance(constraint_val, (list, tuple)):
                if len(constraint_val) == 2:
                    min_val, max_val = constraint_val
                    if min_val <= item_val <= max_val:
                        explanation += f"  - {attr}: {item_val} is within your range ({min_val}-{max_val})\n"
                else:
                    if item_val in constraint_val:
                        explanation += f"  - {attr}: {item_val} matches your preferences\n"
            else:
                if item_val == constraint_val or item_val >= constraint_val:
                    explanation += f"  - {attr}: {item_val} meets your requirement\n"
        
        return explanation


class ConstraintSatisfactionRecommender(BaseRecommender):
    """
    Advanced Constraint Satisfaction Problem (CSP) based recommender
    
    Uses constraint propagation for more intelligent filtering
    """
    
    def __init__(self):
        super().__init__("CSPRecommender")
        self.product_catalog = None
        self.constraints = {}
        self.preferences = {}
    
    def fit(self, product_catalog: pd.DataFrame):
        """Initialize with product catalog"""
        self.product_catalog = product_catalog.copy()
        self.is_fitted = True
    
    def add_must_have_constraint(self, user_id: int, attribute: str, value: Any):
        """
        Add hard constraint (must satisfy)
        """
        if user_id not in self.constraints:
            self.constraints[user_id] = []
        
        self.constraints[user_id].append({
            'type': 'must_have',
            'attribute': attribute,
            'value': value
        })
    
    def add_prefer_constraint(self, user_id: int, attribute: str, value: Any, weight: float = 1.0):
        """
        Add soft constraint (preference)
        """
        if user_id not in self.preferences:
            self.preferences[user_id] = []
        
        self.preferences[user_id].append({
            'attribute': attribute,
            'value': value,
            'weight': weight
        })
    
    def add_numeric_constraint(self, user_id: int, attribute: str, 
                             min_val: Optional[float] = None, 
                             max_val: Optional[float] = None):
        """
        Add numeric range constraint
        """
        if user_id not in self.constraints:
            self.constraints[user_id] = []
        
        self.constraints[user_id].append({
            'type': 'numeric_range',
            'attribute': attribute,
            'min': min_val,
            'max': max_val
        })
    
    def _filter_by_hard_constraints(self, user_id: int) -> pd.DataFrame:
        """Filter products using hard constraints"""
        if user_id not in self.constraints:
            return self.product_catalog.copy()
        
        filtered = self.product_catalog.copy()
        
        for constraint in self.constraints[user_id]:
            if constraint['type'] == 'must_have':
                attr = constraint['attribute']
                val = constraint['value']
                filtered = filtered[filtered[attr] == val]
            
            elif constraint['type'] == 'numeric_range':
                attr = constraint['attribute']
                if constraint['min'] is not None:
                    filtered = filtered[filtered[attr] >= constraint['min']]
                if constraint['max'] is not None:
                    filtered = filtered[filtered[attr] <= constraint['max']]
        
        return filtered
    
    def _score_by_preferences(self, products: pd.DataFrame, user_id: int) -> np.ndarray:
        """Score products using soft constraints"""
        scores = np.ones(len(products))
        
        if user_id not in self.preferences:
            return scores
        
        total_weight = sum(p['weight'] for p in self.preferences[user_id])
        
        for pref in self.preferences[user_id]:
            attr = pref['attribute']
            val = pref['value']
            weight = pref['weight']
            
            if attr in products.columns:
                matches = products[attr] == val
                scores[matches] += weight / total_weight if total_weight > 0 else 1.0
        
        return scores
    
    def predict(self, user_id: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """
        Generate recommendations using constraint satisfaction
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")
        
        # Filter by hard constraints
        candidates = self._filter_by_hard_constraints(user_id)
        
        if candidates.empty:
            # No items satisfy hard constraints
            return []
        
        # Score by preferences
        scores = self._score_by_preferences(candidates, user_id)
        
        # Create recommendation list
        recommendations = list(zip(
            candidates['item_id'].astype(int),
            scores
        ))
        
        recommendations.sort(key=lambda x: x[1], reverse=True)
        return recommendations[:n_recommendations]


class DemographicRecommender(BaseRecommender):
    """
    Demographic-based recommender for cold start
    Recommends items popular among similar demographic groups
    """
    
    def __init__(self):
        super().__init__("DemographicRecommender")
        self.demographic_profiles = {}
        self.demographic_scores = {}
    
    def fit(self, user_demographics: pd.DataFrame, ratings_df: pd.DataFrame):
        """
        Build demographic profiles
        
        Args:
            user_demographics: DataFrame with user_id and demographic attributes
            ratings_df: DataFrame with user_id, item_id, rating
        """
        self.user_demographics = user_demographics.copy()
        
        # Build demographic scores
        demographics = [col for col in user_demographics.columns if col != 'user_id']
        
        for _, user in user_demographics.iterrows():
            user_id = int(user['user_id'])
            demo_profile = tuple(user[attr] for attr in demographics)
            
            if demo_profile not in self.demographic_scores:
                self.demographic_scores[demo_profile] = {}
            
            # Find similar demographic users and their ratings
            similar_users = user_demographics[
                (user_demographics[demographics[0]] == user[demographics[0]])
            ]['user_id'].tolist()
            
            # Calculate item scores for this demographic
            for similar_user_id in similar_users:
                user_ratings = ratings_df[ratings_df['user_id'] == similar_user_id]
                
                for _, row in user_ratings.iterrows():
                    item_id = int(row['item_id'])
                    rating = row['rating']
                    
                    if item_id not in self.demographic_scores[demo_profile]:
                        self.demographic_scores[demo_profile][item_id] = []
                    
                    self.demographic_scores[demo_profile][item_id].append(rating)
        
        # Average scores
        for demo, items in self.demographic_scores.items():
            for item_id, ratings in items.items():
                self.demographic_scores[demo][item_id] = np.mean(ratings)
        
        self.is_fitted = True
    
    def predict(self, user_id: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """Generate recommendations based on demographic"""
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")
        
        # Find user demographic
        user_demo = self.user_demographics[self.user_demographics['user_id'] == user_id]
        
        if user_demo.empty:
            return []
        
        demographics = [col for col in self.user_demographics.columns if col != 'user_id']
        demo_profile = tuple(user_demo.iloc[0][attr] for attr in demographics)
        
        if demo_profile not in self.demographic_scores:
            return []
        
        # Get scores for this demographic
        scores = self.demographic_scores[demo_profile]
        
        # Return top items
        recommendations = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return recommendations[:n_recommendations]
