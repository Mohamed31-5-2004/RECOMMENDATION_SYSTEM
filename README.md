# 🛍️ Intelligent Multi-Approach E-Commerce Recommendation System

A professional, production-grade recommendation system supporting multiple AI approaches for e-commerce product recommendations. Built with Python and Streamlit.

## 📋 Overview

This system implements a comprehensive recommendation framework combining:

- **Collaborative Filtering** (12 methods)
- **Content-Based Filtering** (4 methods)
- **Knowledge-Based Filtering** (4 methods)

## ✨ Features

### 🤝 Collaborative Filtering Algorithms

1. **User-Based K-Nearest Neighbors (KNN)** - Finds similar users and recommends products they liked
2. **Cosine Similarity** - Uses cosine distance between user vectors
3. **Jaccard Similarity** - Binary similarity metric for item interaction sets
4. **Euclidean Distance** - Geometric distance-based similarity
5. **Manhattan Distance** - City-block distance metric
6. **Tanimoto Coefficient** - Generalized Jaccard similarity for continuous values
7. **Binary Cosine Similarity** - Cosine similarity on binary item interactions
8. **Mean Squared Difference** - MSD-based similarity metric
9. **Probabilistic Similarity** - Jensen-Shannon divergence-based approach
10. **Matrix Factorization** - SVD-based latent factor decomposition
11. **Neural Collaborative Filtering** - Deep learning embeddings with neural networks
12. **Transformer-Based CF** - Attention mechanism for user-item interactions

### 📋 Content-Based Filtering Methods

1. **TF-IDF + Embedding + DNN** - Text features with neural network
2. **Embedding + DNN + CNN** - Convolutional neural network approach
3. **Category-Based** - Rule-based category and price matching
4. **Hybrid Content** - Combines multiple feature types

### 🧠 Knowledge-Based Methods

1. **Rule-Based** - IF-THEN recommendation rules
2. **Constraint-Based** - Hard constraints filtering
3. **Hybrid Constraint** - Combines rules and constraints
4. **Interactive Critiquing** - User feedback refinement

## 🚀 Quick Start

### Installation

```bash
# Clone or download the project
cd recommendation_system

# Install dependencies
pip install -r requirements.txt
```

### Running the Application

```bash
# Run with Python 3
python3 -m streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

## 📁 Project Structure

```
recommendation_system/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── datasets/                       # Generated datasets
│   ├── products.csv               # 1000+ products
│   ├── users.csv                  # 500 users
│   ├── ratings.csv                # 20000+ ratings
│   ├── user_preferences.csv       # User preferences
│   └── reviews.csv                # Product reviews
├── collaborative/
│   ├── __init__.py
│   ├── algorithms.py              # Basic CF methods
│   └── advanced.py                # Advanced CF methods
├── content_based/
│   ├── __init__.py
│   └── algorithms.py              # Content-based methods
├── knowledge_based/
│   ├── __init__.py
│   └── algorithms.py              # Knowledge-based methods
├── evaluation/
│   └── metrics.py                 # Evaluation metrics
├── preprocessing/
│   ├── clean_data.py
│   └── feature_engineering.py
├── utils/
│   ├── data_generator.py          # Dataset generation
│   ├── data_loader.py             # Data loading utilities
│   └── base_recommender.py        # Base classes
├── models/                         # Trained models storage
└── README.md                       # This file
```

## 🎯 Dataset

### Synthetic E-Commerce Data

The system includes a complete synthetic e-commerce dataset with:

**Products Dataset** (1000 products)
- product_id, product_name, category, brand
- price, rating, stock_quantity
- description, features, tags

**Users Dataset** (500 users)
- user_id, age, gender, country
- favorite_category, preferred_brand, budget

**Ratings Dataset** (19,583 ratings)
- user_id, product_id, rating (1-5), timestamp

**User Preferences Dataset**
- preferred_category, max_budget, favorite_brand, price_range

**Reviews Dataset**
- review_id, user_id, product_id, review_text, sentiment

### Categories

- Electronics, Phones, Laptops, Gaming
- Fashion, Shoes, Watches
- Home Appliances, Books, Beauty

### Brands

Apple, Samsung, Sony, Dell, Nike, Adidas, and many more...

## 💡 Algorithm Explanations

### Collaborative Filtering

Collaborative filtering recommends products based on user-to-user or item-to-item similarities:

- **User-Based:** Finds users with similar preferences and recommends products they liked
- **Item-Based:** Finds products similar to those the user already likes
- **Matrix Factorization:** Decomposes the user-item matrix into latent factors
- **Neural Approaches:** Uses embeddings and neural networks for better representations

### Content-Based Filtering

Content-based methods recommend products based on product features and user preferences:

- Analyzes product attributes (category, brand, price, ratings)
- Creates user preference profiles
- Matches new products to user preferences
- No cold-start problem for new products

### Knowledge-Based Filtering

Knowledge-based methods use explicit business rules and constraints:

- **Rule-Based:** IF-THEN rules about product recommendations
- **Constraint-Based:** Hard constraints (budget, category, brand)
- **Critiquing:** Interactive feedback mechanism for refinement

## 📊 Evaluation Metrics

The system computes multiple evaluation metrics:

- **RMSE** - Root Mean Square Error for rating prediction
- **MAE** - Mean Absolute Error
- **Precision@K** - Precision at top-K recommendations
- **Recall@K** - Recall at top-K
- **F1@K** - F1 score at top-K
- **NDCG@K** - Normalized Discounted Cumulative Gain
- **Coverage** - Percentage of catalog recommended
- **Diversity** - Dissimilarity of recommendations
- **Novelty** - How new/unpopular the recommendations are

## 🎨 User Interface

### Main Tabs

1. **Collaborative Filtering**
   - 12 algorithm options
   - User selection
   - Real-time recommendations
   - Explanation generation

2. **Content-Based**
   - 4 method options
   - Category and brand preferences
   - Budget constraints
   - Price range filtering

3. **Knowledge-Based**
   - Rule-based recommendations
   - Constraint application
   - Interactive critiquing
   - Custom rule creation

4. **Comparison & Analytics**
   - Algorithm performance comparison
   - Rating distribution visualization
   - Category analysis
   - Metrics dashboard

### Sidebar

- Dataset statistics
- Recommendation history
- Parameter configuration
- Export recommendations

## 🔧 Configuration

### Data Generation

```python
from utils.data_generator import DatasetGenerator

generator = DatasetGenerator(seed=42)
generator.generate_all_datasets(
    output_dir='datasets',
    n_products=1000,
    n_users=500,
    n_ratings=20000
)
```

### Custom Recommendation

```python
from collaborative import UserKNNRecommender
from utils.data_loader import DataLoader

# Load data
loader = DataLoader()
loader.load_all_datasets()
matrix = loader.get_user_item_matrix().values

# Create recommender
recommender = UserKNNRecommender(matrix, k=10)
recommender.fit()

# Get recommendations
recommendations = recommender.predict(user_id=0, n_recommendations=5)
```

## 📈 Performance Considerations

- **User-Based KNN:** Good for small datasets, O(n²) similarity computation
- **Matrix Factorization:** Fast inference, handles sparsity well
- **Neural CF:** Best accuracy, requires GPU for large datasets
- **Transformer:** Superior long-term dependency modeling
- **Content-Based:** No cold-start for new products
- **Knowledge-Based:** Explainable, transparent recommendations

## 🔒 Production Deployment

For production deployment:

1. **Model Serialization:**
```python
import pickle
pickle.dump(recommender, open('model.pkl', 'wb'))
```

2. **API Integration:**
```bash
pip install fastapi uvicorn
# Create API endpoint
```

3. **Database Setup:**
```python
# Use SQLite or PostgreSQL for persistence
```

4. **Caching:**
```python
# Redis for fast recommendations
```

## 🤝 Contributing

Contributions are welcome! To contribute:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📚 References

- Ricci, F., et al. (2015). "Recommender Systems Handbook"
- Collaborative Filtering surveys
- Deep Learning for Recommendations
- Transformer models for sequential recommendations

## 📄 License

MIT License - Free for educational and commercial use

## 👨‍💻 Author

**Intelligent Recommendation Systems Team**

Built with ❤️ using Python, Scikit-learn, TensorFlow, and Streamlit

## 🙏 Acknowledgments

- Dataset inspired by real e-commerce platforms
- Algorithm implementations based on academic research
- UI/UX inspired by modern recommendation platforms

---

## Quick Tips

1. **First Run:** Will automatically generate synthetic datasets
2. **Performance:** Adjust K in KNN and n_factors in Matrix Factorization
3. **Customization:** Modify `app.py` to add custom algorithms
4. **Export:** Use sidebar to export recommendations as CSV

## Troubleshooting

**Q: Slow recommendations?**
A: Reduce dataset size or use Matrix Factorization/Neural methods

**Q: Memory issues?**
A: Enable sparse matrix computation or batch processing

**Q: How to add new algorithm?**
A: Create a new class inheriting from BaseRecommender in utils/base_recommender.py

---

**Happy Recommending! 🚀**
