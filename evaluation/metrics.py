"""
Evaluation Metrics and Methods for Recommendation Systems
From Lecture 5
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Set
from sklearn.metrics import ndcg_score
import warnings


class AccuracyMetrics:
    """
    Accuracy metrics for rating prediction
    Lecture 5 - Accuracy evaluation
    """
    
    @staticmethod
    def mae(true_ratings: np.ndarray, predicted_ratings: np.ndarray) -> float:
        """
        Mean Absolute Error
        
        Formula: MAE = (1/n) * Σ|y_i - ŷ_i|
        
        Range: [0, ∞), lower is better
        Interpretation: Average magnitude of errors
        """
        if len(true_ratings) == 0:
            return 0.0
        
        return np.mean(np.abs(true_ratings - predicted_ratings))
    
    @staticmethod
    def rmse(true_ratings: np.ndarray, predicted_ratings: np.ndarray) -> float:
        """
        Root Mean Squared Error
        
        Formula: RMSE = √((1/n) * Σ(y_i - ŷ_i)²)
        
        Range: [0, ∞), lower is better
        Interpretation: Penalizes large errors more than MAE
        """
        if len(true_ratings) == 0:
            return 0.0
        
        return np.sqrt(np.mean((true_ratings - predicted_ratings)**2))
    
    @staticmethod
    def mape(true_ratings: np.ndarray, predicted_ratings: np.ndarray) -> float:
        """
        Mean Absolute Percentage Error
        
        Formula: MAPE = (1/n) * Σ|((y_i - ŷ_i) / y_i)|
        
        Range: [0, ∞), lower is better
        Interpretation: Percentage error, useful for scale-independent comparison
        """
        if len(true_ratings) == 0:
            return 0.0
        
        mask = true_ratings != 0
        return np.mean(np.abs((true_ratings[mask] - predicted_ratings[mask]) / true_ratings[mask])) * 100


class RankingMetrics:
    """
    Ranking and recommendation quality metrics
    Lecture 5 - Ranking evaluation
    """
    
    @staticmethod
    def precision_at_k(true_items: Set[int], recommended_items: List[int], k: int) -> float:
        """
        Precision@k: How many of top-k recommendations are relevant
        
        Formula: P@k = |relevant ∩ top-k| / k
        
        Range: [0, 1], higher is better
        Interpretation: Precision of top-k recommendations
        
        Args:
            true_items: Set of relevant/ground truth items for user
            recommended_items: List of recommended item IDs (in order of score)
            k: Cutoff for top-k
        """
        top_k = set(recommended_items[:k])
        
        if len(top_k) == 0:
            return 0.0
        
        hits = len(top_k & true_items)
        return hits / k
    
    @staticmethod
    def recall_at_k(true_items: Set[int], recommended_items: List[int], k: int) -> float:
        """
        Recall@k: What fraction of relevant items are in top-k
        
        Formula: R@k = |relevant ∩ top-k| / |relevant|
        
        Range: [0, 1], higher is better
        Interpretation: Fraction of relevant items found in top-k
        
        Args:
            true_items: Set of relevant items
            recommended_items: Ordered list of recommendations
            k: Cutoff
        """
        if len(true_items) == 0:
            return 1.0
        
        top_k = set(recommended_items[:k])
        hits = len(top_k & true_items)
        
        return hits / len(true_items)
    
    @staticmethod
    def f1_at_k(true_items: Set[int], recommended_items: List[int], k: int) -> float:
        """
        F1 Score@k: Harmonic mean of Precision and Recall
        
        Formula: F1@k = 2 * (P@k * R@k) / (P@k + R@k)
        
        Range: [0, 1], higher is better
        Interpretation: Balanced measure of precision and recall
        """
        p = RankingMetrics.precision_at_k(true_items, recommended_items, k)
        r = RankingMetrics.recall_at_k(true_items, recommended_items, k)
        
        if p + r == 0:
            return 0.0
        
        return 2 * (p * r) / (p + r)
    
    @staticmethod
    def ndcg_at_k(true_items: Set[int], recommended_items: List[int], k: int) -> float:
        """
        Normalized Discounted Cumulative Gain@k
        
        Formula: 
        - DCG@k = Σ(i=1 to k) rel_i / log2(i+1)
        - NDCG@k = DCG@k / IDCG@k
        
        Range: [0, 1], higher is better
        Interpretation: Accounts for ranking position (higher positions valued more)
        
        Args:
            true_items: Set of relevant items
            recommended_items: Ordered list of recommendations (best first)
            k: Cutoff
        """
        top_k = recommended_items[:k]
        
        # Create binary relevance array
        relevances = np.array([1.0 if item in true_items else 0.0 for item in top_k])
        
        if len(relevances) == 0 or np.sum(relevances) == 0:
            return 0.0
        
        # Calculate DCG
        dcg = 0.0
        for i, rel in enumerate(relevances):
            dcg += rel / np.log2(i + 2)  # i+2 because log2(1)=0
        
        # Calculate IDCG (ideal DCG with perfect ranking)
        ideal_relevances = np.ones(min(len(true_items), k))
        idcg = 0.0
        for i, rel in enumerate(ideal_relevances):
            idcg += rel / np.log2(i + 2)
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    @staticmethod
    def map_at_k(true_items: Set[int], recommended_items: List[int], k: int) -> float:
        """
        Mean Average Precision@k
        
        Formula: AP@k = (1/min(m,k)) * Σ(i=1 to k) P(i) * rel(i)
        where m = |relevant items|, rel(i) = relevance at position i
        
        Range: [0, 1], higher is better
        Interpretation: Emphasizes finding relevant items early
        """
        top_k = recommended_items[:k]
        
        if len(true_items) == 0:
            return 0.0
        
        score = 0.0
        hits = 0
        
        for i, item in enumerate(top_k):
            if item in true_items:
                hits += 1
                score += hits / (i + 1)
        
        return score / min(len(true_items), k)


class DiversityMetrics:
    """
    Diversity and coverage metrics
    Lecture 5 - Beyond accuracy evaluation
    """
    
    @staticmethod
    def diversity(recommended_items: List[Tuple[int, np.ndarray]], k: int) -> float:
        """
        Diversity: Average dissimilarity between recommended items
        
        Formula: D = (2 / (k*(k-1))) * Σ(i<j) (1 - sim(i,j))
        
        Range: [0, 1], higher is better
        Interpretation: Variety in recommendations
        
        Args:
            recommended_items: List of (item_id, feature_vector) tuples
            k: Number of top items to consider
        """
        if k < 2:
            return 0.0
        
        top_k = recommended_items[:k]
        
        if len(top_k) < 2:
            return 0.0
        
        diversity_sum = 0.0
        count = 0
        
        for i in range(len(top_k)):
            for j in range(i + 1, len(top_k)):
                item_i_features = top_k[i][1]
                item_j_features = top_k[j][1]
                
                # Cosine similarity
                sim = np.dot(item_i_features, item_j_features) / (
                    np.linalg.norm(item_i_features) * np.linalg.norm(item_j_features) + 1e-8
                )
                
                diversity_sum += (1 - sim)
                count += 1
        
        return diversity_sum / count if count > 0 else 0.0
    
    @staticmethod
    def catalog_coverage(recommended_items: List[int], total_items: int) -> float:
        """
        Catalog Coverage: What percentage of items have been recommended
        
        Formula: Coverage = |recommended items| / |total items|
        
        Range: [0, 1], higher is better
        Interpretation: System's ability to recommend diverse items from catalog
        """
        unique_items = len(set(recommended_items))
        return unique_items / total_items if total_items > 0 else 0.0
    
    @staticmethod
    def gini_diversity(item_recommendations: Dict[int, int], total_items: int) -> float:
        """
        Gini Diversity Index: Concentration of recommendations
        
        Formula: Gini = 1 - (2/n) * Σ(i=1 to n) rank(i) / (n+1)
        where rank is sorted popularity of items
        
        Range: [0, 1], higher = more diversity, 0 = all users get same item
        """
        if total_items == 0:
            return 0.0
        
        # Count how many times each item is recommended
        item_counts = {}
        total_recs = 0
        
        for user_recs in item_recommendations.values():
            for item_id in user_recs:
                item_counts[item_id] = item_counts.get(item_id, 0) + 1
                total_recs += 1
        
        if total_recs == 0:
            return 0.0
        
        # Sort by count (descending)
        sorted_counts = sorted(item_counts.values(), reverse=True)
        
        # Pad with zeros for items never recommended
        sorted_counts.extend([0] * (total_items - len(sorted_counts)))
        
        # Calculate Gini
        sorted_counts = np.array(sorted_counts)
        n = len(sorted_counts)
        
        gini = 1 - (2 / n) * np.sum(np.arange(1, n + 1) * sorted_counts) / (n * np.sum(sorted_counts) + 1e-8)
        
        return max(0, gini)  # Ensure non-negative
    
    @staticmethod
    def novelty(recommended_items: List[int], user_profile: Set[int], 
                item_popularity: Dict[int, float]) -> float:
        """
        Novelty: Degree to which recommendations are novel/unexpected
        
        Novel items are those:
        1. Not seen by user before
        2. Not popular (less obvious recommendations)
        
        Formula: N = (1/k) * Σ(1 - popularity(i))
        
        Range: [0, 1], higher is better
        Interpretation: Average unexpectedness of recommendations
        """
        if len(recommended_items) == 0:
            return 0.0
        
        novelty_sum = 0.0
        count = 0
        
        for item in recommended_items:
            if item not in user_profile:  # Unseen by user
                # Less popular = more novel
                popularity = item_popularity.get(item, 0.5)  # Default 0.5 if unknown
                novelty_sum += (1 - popularity)
                count += 1
        
        return novelty_sum / count if count > 0 else 0.0


class UserSatisfactionMetrics:
    """
    User-level satisfaction metrics
    Lecture 5 - User perspective evaluation
    """
    
    @staticmethod
    def hit_rate(test_ratings: pd.DataFrame, recommendations: Dict[int, List[int]]) -> float:
        """
        Hit Rate: Fraction of test ratings that appear in recommendations
        
        Formula: HR = |hits| / |test ratings|
        
        Range: [0, 1], higher is better
        Interpretation: Probability of recommending something user rated highly
        """
        hits = 0
        total = 0
        
        for user_id, items in recommendations.items():
            user_test = test_ratings[test_ratings['user_id'] == user_id]
            
            for _, row in user_test.iterrows():
                item_id = row['item_id']
                total += 1
                
                if item_id in items:
                    hits += 1
        
        return hits / total if total > 0 else 0.0
    
    @staticmethod
    def rr_at_k(true_items: Set[int], recommended_items: List[int], k: int) -> float:
        """
        Reciprocal Rank@k: Position of first relevant recommendation
        
        Formula: RR = 1 / (rank of first relevant item)
        
        Range: [0, 1], higher is better
        Interpretation: How soon a relevant item appears
        """
        top_k = recommended_items[:k]
        
        for rank, item in enumerate(top_k):
            if item in true_items:
                return 1.0 / (rank + 1)
        
        return 0.0  # No relevant item found
    
    @staticmethod
    def ideal_metric(true_items: Set[int], k: int) -> float:
        """
        Ideal value for metrics (for normalization)
        Used to compute normalized versions of metrics
        """
        return 1.0 if len(true_items) > 0 else 0.0


class EvaluationRunner:
    """
    Comprehensive evaluation framework
    Runs all metrics and provides comparison
    """
    
    def __init__(self):
        self.results = {}
    
    def evaluate_recommender(self, recommender, test_df: pd.DataFrame,
                           n_recommendations: int = 10) -> Dict[str, float]:
        """
        Comprehensive evaluation of a recommender
        
        Args:
            recommender: Fitted recommender instance
            test_df: Test data with columns [user_id, item_id, rating]
            n_recommendations: Top-k for evaluation
        
        Returns:
            Dict of metric names to values
        """
        metrics = {
            'precision@10': 0,
            'recall@10': 0,
            'ndcg@10': 0,
            'map@10': 0,
            'mae': 0,
            'rmse': 0,
        }
        
        user_ids = test_df['user_id'].unique()
        user_count = 0
        
        all_predictions = []
        all_true = []
        
        for user_id in user_ids:
            user_id = int(user_id)
            # Skip users not in training set
            if user_id >= self.n_users if hasattr(self, 'n_users') else True:
                continue
            # Get ground truth items
            try:
                user_test = test_df[test_df['user_id'] == user_id]
                true_items = set(user_test['item_id'].values)
                
                if len(true_items) == 0:
                    continue
                
                user_count += 1
                
                # Get recommendations
                recommendations = recommender.predict(user_id, n_recommendations)
                
                if not recommendations:
                    continue
                
                rec_items = [item_id for item_id, _ in recommendations]
                rec_scores = [score for _, score in recommendations]
                
                # Evaluate this user
                metrics['precision@10'] += RankingMetrics.precision_at_k(true_items, rec_items, 10)
                metrics['recall@10'] += RankingMetrics.recall_at_k(true_items, rec_items, 10)
                metrics['ndcg@10'] += RankingMetrics.ndcg_at_k(true_items, rec_items, 10)
                metrics['map@10'] += RankingMetrics.map_at_k(true_items, rec_items, 10)
                
                # For accuracy metrics
                all_predictions.extend(rec_scores)
                all_true.extend([user_test[user_test['item_id'] == item_id]['rating'].values[0]
                               if item_id in user_test['item_id'].values else 3
                               for item_id in rec_items])
            except:
                # Skip users that cause errors
                continue
        
        # Average metrics
        if user_count > 0:
            for key in ['precision@10', 'recall@10', 'ndcg@10', 'map@10']:
                metrics[key] /= user_count
        
        # Accuracy metrics
        if all_predictions:
            metrics['mae'] = AccuracyMetrics.mae(np.array(all_true), np.array(all_predictions))
            metrics['rmse'] = AccuracyMetrics.rmse(np.array(all_true), np.array(all_predictions))
        
        return metrics
    
    def compare_recommenders(self, recommenders: Dict[str, object], 
                            test_df: pd.DataFrame,
                            n_recommendations: int = 10) -> pd.DataFrame:
        """
        Compare multiple recommenders
        
        Args:
            recommenders: Dict mapping recommender name -> recommender instance
            test_df: Test data
            n_recommendations: Top-k
        
        Returns:
            DataFrame with metrics for each recommender
        """
        results = []
        
        for name, recommender in recommenders.items():
            print(f"Evaluating {name}...")
            metrics = self.evaluate_recommender(recommender, test_df, n_recommendations)
            metrics['recommender'] = name
            results.append(metrics)
        
        df_results = pd.DataFrame(results)
        return df_results.set_index('recommender')
