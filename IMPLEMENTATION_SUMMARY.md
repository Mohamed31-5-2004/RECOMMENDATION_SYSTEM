# Intelligent E-Commerce Recommendation System

Complete implementation of a production-ready recommendation system for e-commerce platforms, covering all methods from lectures 2-9 of the AIE425 course.

## Project Structure

```
recommendation_system/
├── collaborative_filtering/
│   ├── __init__.py
│   └── cf_methods.py          # User-Based KNN, Item-Based KNN, Matrix Factorization, Neural CF
├── content_based/
│   ├── __init__.py
│   └── cb_methods.py          # TF-IDF, Embedding-Based, CNN-Based, Hybrid
├── knowledge_based/
│   ├── __init__.py
│   └── kb_methods.py          # Constraint-Based, CSP, Demographic
├── evaluation/
│   ├── __init__.py
│   └── metrics.py             # All evaluation metrics from Lecture 5
├── utils/
│   ├── __init__.py
│   ├── data_loader.py         # Data loading and preprocessing
│   └── base_recommender.py    # Base classes and common utilities
├── data/                       # Sample data storage
├── main_demo.py               # Complete end-to-end demonstration
└── README.md                  # This file
```

## Features Implemented

### 1. Collaborative Filtering Methods (Lectures 2, 3, 4, 6, 7)

#### User-Based Nearest Neighbor (Lecture 2)
- **Algorithm**: Find k most similar users, weight their ratings
- **Formula**: r̂_ui = r̄_u + Σ(sim(u,v) * (r_vi - r̄_v)) / Σ|sim(u,v)|
- **Similarity Metrics**: Pearson Correlation, Cosine Similarity, Euclidean Distance
- **Use Case**: Personalized recommendations based on similar users
- **Time Complexity**: O(mn + k·m) where m=users, n=items

```python
from collaborative_filtering.cf_methods import UserBasedKNN

ub_knn = UserBasedKNN(k=10, similarity_metric='pearson')
ub_knn.fit(user_item_matrix)
recommendations = ub_knn.predict(user_id=0, n_recommendations=10)
```

#### Item-Based Nearest Neighbor (Lectures 3-4)
- **Algorithm**: Find similar items rated by user, predict from similarities
- **Formula**: r̂_ui = Σ(sim(i,j) * r_uj) / Σ|sim(i,j)|
- **Advantage**: More stable than user-based, good for new users
- **Time Complexity**: O(n² + m·k) with precomputed similarities

```python
from collaborative_filtering.cf_methods import ItemBasedKNN

ib_knn = ItemBasedKNN(k=10, similarity_metric='cosine')
ib_knn.fit(user_item_matrix)
recommendations = ib_knn.predict(user_id=0, n_recommendations=10)
```

#### Matrix Factorization with SGD (Lecture 6)
- **Algorithm**: Decompose R ≈ U·V^T using stochastic gradient descent
- **Loss Function**: L = Σ(r_ui - u_u·v_i)² + λ(||U||² + ||V||²)
- **Parameters**: k (latent factors), α (learning rate), λ (regularization)
- **Advantages**: Scalable, handles sparse data well
- **Complexity**: O(k·|ratings|·iterations)

```python
from collaborative_filtering.cf_methods import MatrixFactorization

mf = MatrixFactorization(k=20, alpha=0.01, lambda_reg=0.1, max_iterations=100)
mf.fit(user_item_matrix)
recommendations = mf.predict(user_id=0, n_recommendations=10)

# Get latent factors
user_factors = mf.get_latent_factors_user(user_id=0)
item_factors = mf.get_latent_factors_item(item_id=5)
```

#### Neural Collaborative Filtering (Lecture 7)
- **Architecture**: User/Item embeddings + MLP layers
- **Activation**: ReLU for hidden layers
- **Output**: Rating prediction via fully connected layer
- **Advantages**: Captures non-linear interactions
- **Hyperparameters**: embedding_dim, hidden_dims, learning_rate

```python
from collaborative_filtering.cf_methods import NeuralCollaborativeFiltering

ncf = NeuralCollaborativeFiltering(
    embedding_dim=32, 
    hidden_dims=[128, 64, 32],
    alpha=0.001,
    max_iterations=50
)
ncf.fit(user_item_matrix)
recommendations = ncf.predict(user_id=0, n_recommendations=10)
```

### 2. Content-Based Methods (Lectures 8, 9)

#### TF-IDF Vector Space Model (Lecture 8)
- **Algorithm**: Represent items as TF-IDF vectors, build user profiles, compute similarity
- **Formula**:
  - TF-IDF(t,d) = TF(t,d) * log(N/DF(t))
  - User_Profile = Σ(rating_ui * item_vector_i) / Σ(rating_ui)
  - Score = cosine_similarity(user_profile, item_vector)
- **Advantages**: Transparent, handles text features well
- **Use Case**: Product descriptions, reviews, metadata

```python
from content_based.cb_methods import TFIDFContentBased

tfidf_cb = TFIDFContentBased(min_df=1, max_df=0.95)
text_features = ["Product description 1", "Product description 2", ...]
tfidf_cb.fit(text_features, user_item_matrix)
recommendations = tfidf_cb.predict(user_id=0, n_recommendations=10)
```

#### Embedding-Based Neural Content (Lecture 8-9)
- **Algorithm**: Learn item embeddings from features, predict via similarity
- **Architecture**: Dense embedding layers + learning via SGD
- **Advantages**: Learns complex feature representations
- **Parameters**: embedding_dim, learning_rate

```python
from content_based.cb_methods import EmbeddingBasedContentBased

emb_cb = EmbeddingBasedContentBased(embedding_dim=32, alpha=0.01, max_iterations=50)
emb_cb.fit(product_features, user_item_matrix)
recommendations = emb_cb.predict(user_id=0, n_recommendations=10)
```

#### CNN-Based Visual Recommendation (Lecture 9)
- **Algorithm**: Extract visual features via CNN, recommend visually similar products
- **Feature Space**: Learned visual representations
- **Similarity**: Cosine similarity in visual embedding space
- **Applications**: Fashion, electronics, visual products
- **User Profile**: Weighted average of visual features from rated items

```python
from content_based.cb_methods import ImageBasedCNN

visual_cnn = ImageBasedCNN(visual_dim=64)
visual_cnn.fit(user_item_matrix, visual_features)
recommendations = visual_cnn.predict(user_id=0, n_recommendations=10)
```

#### Hybrid Content-Based
- **Approach**: Combines TF-IDF (text) + Visual (images) with weighted averaging
- **Formula**: Score = α·TF-IDF_Score + (1-α)·Visual_Score
- **Advantages**: Leverages multiple content modalities
- **Parameters**: text_weight, visual_weight

```python
from content_based.cb_methods import HybridContentBased

hybrid = HybridContentBased(text_weight=0.6, visual_weight=0.4)
hybrid.fit(text_features, user_item_matrix, visual_features)
recommendations = hybrid.predict(user_id=0, n_recommendations=10)
```

### 3. Knowledge-Based Methods

Knowledge-based recommenders handle cold-start problems and complex user requirements.

#### Constraint-Based Knowledge Recommender
- **Approach**: Match products against user-specified constraints
- **Constraints**: Hard constraints (must satisfy) + soft constraints (prefer)
- **Use Cases**: Product configuration, complex filtering

```python
from knowledge_based.kb_methods import KnowledgeBasedRecommender

kb = KnowledgeBasedRecommender()
kb.fit(product_catalog_df)

# Set constraints
constraints = {
    'category': 'Electronics',
    'price': (100, 500),        # Range constraint
    'rating_avg': 4.0           # Threshold constraint
}
kb.set_user_constraints(user_id=0, constraints=constraints)
recommendations = kb.predict(user_id=0, n_recommendations=10)

# Get explanation
explanation = kb.explain_recommendation(item_id=5, constraints=constraints)
```

#### Constraint Satisfaction Problem Solver
- **Approach**: Advanced constraint propagation
- **Hard Constraints**: Must satisfy (filter phase)
- **Soft Constraints**: Preferences (scoring phase)
- **Use Case**: Complex multi-attribute selection

```python
from knowledge_based.kb_methods import ConstraintSatisfactionRecommender

csp = ConstraintSatisfactionRecommender()
csp.fit(product_catalog_df)

# Add hard constraints
csp.add_must_have_constraint(user_id=0, attribute='category', value='Electronics')
csp.add_numeric_constraint(user_id=0, attribute='price', min_val=100, max_val=500)

# Add soft constraints (preferences)
csp.add_prefer_constraint(user_id=0, attribute='rating_avg', value=4.0, weight=1.0)

recommendations = csp.predict(user_id=0, n_recommendations=10)
```

#### Demographic-Based Recommender
- **Approach**: Recommend items popular among similar demographic groups
- **Use Case**: New users with demographic info, cold start
- **Profile**: Age, location, profession, etc.

```python
from knowledge_based.kb_methods import DemographicRecommender

demo = DemographicRecommender()
demo.fit(user_demographics_df, ratings_df)
recommendations = demo.predict(user_id=0, n_recommendations=10)
```

### 4. Evaluation Metrics (Lecture 5)

Comprehensive evaluation framework with multiple metric categories.

#### Accuracy Metrics
- **MAE** (Mean Absolute Error): Average magnitude of prediction errors
- **RMSE** (Root Mean Squared Error): Penalizes large errors more
- **MAPE** (Mean Absolute Percentage Error): Scale-independent error

```python
from evaluation.metrics import AccuracyMetrics

mae = AccuracyMetrics.mae(true_ratings, predicted_ratings)
rmse = AccuracyMetrics.rmse(true_ratings, predicted_ratings)
mape = AccuracyMetrics.mape(true_ratings, predicted_ratings)
```

#### Ranking Metrics
- **Precision@k**: Fraction of top-k recommendations that are relevant
- **Recall@k**: Fraction of relevant items that appear in top-k
- **NDCG@k**: Discounted cumulative gain accounting for position
- **MAP@k**: Mean average precision

```python
from evaluation.metrics import RankingMetrics

true_items = {1, 3, 5}           # Relevant items
recommended = [1, 2, 3, 4, 5]    # Recommended items

precision = RankingMetrics.precision_at_k(true_items, recommended, k=5)
recall = RankingMetrics.recall_at_k(true_items, recommended, k=5)
ndcg = RankingMetrics.ndcg_at_k(true_items, recommended, k=5)
map_score = RankingMetrics.map_at_k(true_items, recommended, k=5)
```

#### Diversity Metrics
- **Diversity**: Average dissimilarity between recommendations
- **Catalog Coverage**: Percentage of catalog recommended
- **Novelty**: Degree of recommendation unexpectedness
- **Gini Index**: Concentration of recommendations

```python
from evaluation.metrics import DiversityMetrics

diversity = DiversityMetrics.diversity(recommended_items_with_features, k=10)
coverage = DiversityMetrics.catalog_coverage(recommended_items, total_items=1000)
novelty = DiversityMetrics.novelty(recommended_items, user_profile, item_popularity)
gini = DiversityMetrics.gini_diversity(all_recommendations, total_items=1000)
```

#### Comprehensive Evaluation
```python
from evaluation.metrics import EvaluationRunner

evaluator = EvaluationRunner()
recommenders = {
    'UserBasedKNN': ub_knn,
    'ItemBasedKNN': ib_knn,
    'MatrixFactorization': mf,
    'TFIDFContentBased': tfidf_cb,
}

results = evaluator.compare_recommenders(recommenders, test_df, n_recommendations=10)
print(results)
```

## Quick Start

### Installation
```bash
cd recommendation_system
python3 -m pip install numpy pandas scikit-learn scipy
```

### Run Demo
```bash
python3 main_demo.py
```

### Basic Usage Example
```python
import sys
sys.path.insert(0, '/path/to/recommendation_system')

from utils.data_loader import DataLoader
from collaborative_filtering.cf_methods import UserBasedKNN, MatrixFactorization
from content_based.cb_methods import TFIDFContentBased
from evaluation.metrics import EvaluationRunner

# Load data
loader = DataLoader()
ratings_df = loader.create_synthetic_ratings_data(n_users=100, n_items=50)
train_df, test_df = loader.split_train_test(ratings_df)
train_matrix = loader.create_user_item_matrix(train_df)

# Create recommenders
ub_knn = UserBasedKNN(k=10)
ub_knn.fit(train_matrix)

# Get recommendations
recommendations = ub_knn.predict(user_id=0, n_recommendations=10)
print(f"Top 10 items for user 0: {recommendations}")

# Evaluate
evaluator = EvaluationRunner()
metrics = evaluator.evaluate_recommender(ub_knn, test_df)
print(f"Metrics: {metrics}")
```

## Data Format

### Ratings DataFrame
```
user_id  item_id  rating  timestamp
   0        1       5        0
   0        5       4        1
   1        2       3        2
   ...
```

### User-Item Matrix
- Shape: (n_users, n_items)
- Values: Rating scores (or 0 for unrated)
- Type: numpy.ndarray

### Product Features
- Text Features: List of product descriptions/tags
- Numerical Features: numpy array (n_items, n_features)
- Visual Features: numpy array (n_items, visual_dim) from CNN

### Product Catalog (for Knowledge-Based)
- pandas.DataFrame with columns: item_id, category, price, brand, rating_avg, etc.

## Key Parameters

### Collaborative Filtering
- **k**: Number of neighbors (5-50, default=10)
- **alpha**: Learning rate for gradient descent (0.001-0.1, default=0.01)
- **lambda**: Regularization parameter (0.01-1.0, default=0.1)
- **embedding_dim**: Latent factor/embedding dimension (16-128, default=32)
- **max_iterations**: Training iterations (10-500, default=50)

### Content-Based
- **embedding_dim**: Feature representation dimension (16-128, default=32)
- **ngram_range**: N-gram range for TF-IDF (1,2) or (1,3)
- **text_weight/visual_weight**: Hybrid combination weights

### Evaluation
- **k**: Cutoff for top-k metrics (5-50, default=10)
- **n_recommendations**: Number of items to recommend

## Performance Considerations

### Time Complexity
| Method | Training | Prediction |
|--------|----------|-----------|
| User-Based KNN | O(m²·n) | O(k·m + n) |
| Item-Based KNN | O(n²·m) | O(m·k) |
| Matrix Factorization | O(|R|·k·iterations) | O(k) |
| Neural CF | O(|R|·k·iterations) | O(k·layers) |
| TF-IDF | O(\|corpus\|) | O(features) |

### Space Complexity
- User-Based KNN: O(m·n)
- Item-Based KNN: O(n²)
- Matrix Factorization: O((m+n)·k)
- Neural CF: O(weights_count)

## Best Practices

1. **Data Preprocessing**
   - Handle missing values appropriately
   - Normalize/scale features for embedding-based methods
   - Remove outliers from ratings

2. **Model Selection**
   - Cold Start: Use Knowledge-Based or Content-Based
   - Sparse Data: Matrix Factorization or Neural CF
   - Interpretability: User-Based KNN or Knowledge-Based
   - Performance: Matrix Factorization or Neural CF

3. **Hyperparameter Tuning**
   - Cross-validation on held-out data
   - Grid search for parameter ranges
   - Monitor metrics on validation set

4. **Ensemble Methods**
   - Combine multiple recommenders using weighted averaging
   - Use rank fusion for ranking-based combination
   - Weighted voting for diverse recommendations

## References

Lectures Implemented:
- **Lecture 2**: User-Based Collaborative Filtering
- **Lecture 3-4**: Item-Based Collaborative Filtering
- **Lecture 5**: Evaluation Metrics and Methods
- **Lecture 6**: Matrix Factorization
- **Lecture 7**: Neural Collaborative Filtering
- **Lecture 8-9**: Content-Based and Hybrid Methods

## Author Notes

This implementation provides:
- ✓ 4 Collaborative Filtering methods (Lectures 2, 3-4, 6, 7)
- ✓ 4+ Content-Based methods (Lectures 8-9)
- ✓ 3 Knowledge-Based approaches
- ✓ 15+ Evaluation metrics (Lecture 5)
- ✓ Production-ready code with documentation
- ✓ Synthetic data generation for testing
- ✓ Comprehensive examples and best practices

All algorithms have been implemented from scratch with educational focus on understanding the underlying mathematics and principles.
