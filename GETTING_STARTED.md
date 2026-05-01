# 🚀 Getting Started Guide

## Quick Setup (2 minutes)

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run the Application
```bash
python3 -m streamlit run app.py
```

The app opens automatically at `http://localhost:8501`

---

## Using the Application

### Tab 1: Collaborative Filtering
1. Select an algorithm from the dropdown (12 options)
2. Choose a user ID (0-499)
3. Adjust number of recommendations (1-20)
4. Click "Generate Recommendations"
5. View results with product details and scores

**Best Algorithms:**
- User-Based KNN - Most similar users approach
- Cosine Similarity - Vector-based similarity
- Matrix Factorization - Fast and accurate
- Neural CF - Most sophisticated

### Tab 2: Content-Based
1. Select a content-based method (4 options)
2. Set your preferences:
   - Preferred category
   - Preferred brand
   - Budget range
3. Click "Generate Recommendations"
4. View products matching your preferences

**Best For:**
- New products discovery
- Preference-based filtering
- Avoiding cold-start problems

### Tab 3: Knowledge-Based
1. Choose a knowledge-based method (4 options)
2. Apply filters:
   - Category filter
   - Price constraints
   - Rating threshold
   - In-stock only
3. Click "Generate Recommendations"
4. View constraint-satisfied recommendations

**Best For:**
- Business rule implementation
- Transparent recommendations
- Complex constraints

### Tab 4: Comparison & Analytics
- View algorithm speed vs complexity
- See rating distributions
- Analyze by category
- Compare key metrics

---

## Running the Demo

See all 20 algorithms in action:

```bash
python3 demo.py
```

Outputs:
- Dataset statistics
- Product catalog sample
- User profile example
- Recommendations from all algorithms
- Execution time and status

---

## Using Programmatically

### Basic Example
```python
from utils.data_loader import DataLoader
from collaborative import UserKNNRecommender

# Load data
loader = DataLoader()
loader.load_all_datasets()
matrix = loader.get_user_item_matrix().values

# Create and fit recommender
recommender = UserKNNRecommender(matrix, k=10)
recommender.fit()

# Get recommendations
recommendations = recommender.predict(user_id=0, n_recommendations=5)
for product_id, score in recommendations:
    print(f"Product {product_id}: Score {score:.3f}")
```

### Content-Based Example
```python
from content_based import TFIDFEmbeddingRecommender
from utils.data_loader import DataLoader

loader = DataLoader()
loader.load_all_datasets()
features = loader.get_product_features()
descriptions = loader.products['description'].tolist()

recommender = TFIDFEmbeddingRecommender(features, descriptions)
recs = recommender.predict(liked_items=[0, 5, 10], n_recommendations=5)
```

### Knowledge-Based Example
```python
from knowledge_based import ConstraintBasedRecommender
from utils.data_loader import DataLoader

loader = DataLoader()
loader.load_all_datasets()

recommender = ConstraintBasedRecommender(loader.products)

constraints = {
    'category': 'Electronics',
    'price_min': 100,
    'price_max': 1000,
    'rating_min': 4.0,
    'in_stock': True
}

recs = recommender.predict(constraints=constraints, n_recommendations=5)
```

---

## Dataset Information

### File Sizes
- products.csv: ~163 KB (1000 products)
- users.csv: ~21 KB (500 users)
- ratings.csv: ~957 KB (19,583 ratings)
- reviews.csv: ~1.4 MB (19,583 reviews)
- user_preferences.csv: ~20 KB (preferences)

### Data Statistics
- Total Products: 1000
- Total Users: 500
- Total Ratings: 19,583
- Data Sparsity: 96.08%
- Average Rating: 2.99/5
- Categories: 10
- Brands: 20

### Regenerate Datasets
```python
from utils.data_generator import DatasetGenerator

gen = DatasetGenerator(seed=42)
gen.generate_all_datasets(
    output_dir='datasets',
    n_products=2000,      # Adjust size
    n_users=1000,
    n_ratings=50000
)
```

---

## Troubleshooting

### Issue: "No module named 'streamlit'"
**Solution:**
```bash
pip install streamlit==1.28.1
```

### Issue: "No module named 'collaborative'"
**Solution:** Make sure you're in the right directory:
```bash
cd /path/to/recommendation_system
```

### Issue: Streamlit not starting
**Solution:** Check if port 8501 is available:
```bash
python3 -m streamlit run app.py --server.port 8502
```

### Issue: "Datasets not found" error
**Solution:** Datasets generate automatically on first run. If not:
```python
python3 -c "from utils.data_generator import DatasetGenerator; \
    gen = DatasetGenerator(); \
    gen.generate_all_datasets()"
```

### Issue: Slow recommendations
**Recommendation:** Use Matrix Factorization or reduce dataset size

### Issue: Out of memory
**Solution:** Reduce dataset or use sparse matrices

---

## Algorithm Recommendations

### For Best Accuracy
1. Neural Collaborative Filtering
2. Matrix Factorization
3. User-Based KNN
4. Cosine Similarity

### For Fastest Speed
1. Matrix Factorization (inference)
2. Content-Based (pre-computed features)
3. Rule-Based
4. Constraint-Based

### For Interpretability
1. Rule-Based
2. Constraint-Based
3. Category-Based
4. Content-Based

### For Cold-Start (New Users)
1. Content-Based
2. Knowledge-Based
3. Hybrid Approaches

### For Cold-Start (New Products)
1. Content-Based
2. Knowledge-Based
3. Attribute-Based

---

## System Requirements

### Minimum
- Python 3.7+
- 2GB RAM
- 500MB disk space
- Any OS (Windows/Mac/Linux)

### Recommended
- Python 3.9+
- 4GB RAM
- 2GB disk space
- SSD for faster I/O

### Optional
- GPU (NVIDIA CUDA) for neural methods
- PostgreSQL for production database

---

## File Locations

```
recommendation_system/
├── app.py                 # Main app - run this!
├── demo.py               # Run to see all algorithms
├── requirements.txt      # Dependencies list
├── README.md            # Full documentation
├── GETTING_STARTED.md   # This file
├── PROJECT_SUMMARY.md   # Complete summary
└── datasets/            # Data files
    ├── products.csv
    ├── users.csv
    ├── ratings.csv
    ├── reviews.csv
    └── user_preferences.csv
```

---

## Next Steps

1. ✅ Install dependencies
2. ✅ Run Streamlit app
3. ✅ Try different algorithms
4. ✅ Customize parameters
5. ✅ Export recommendations
6. ✅ Deploy to production

---

## Tips & Tricks

### Tip 1: Save Recommendations
Download recommendations from the app sidebar as CSV

### Tip 2: Compare Algorithms
Use the "Comparison & Analytics" tab for side-by-side comparison

### Tip 3: Adjust K in KNN
Try different K values (5, 10, 20) for different recommendation styles

### Tip 4: Filter Products
Use knowledge-based constraints for precise filtering

### Tip 5: Explore Data
Click "Dataset Statistics" to understand your data

---

## Performance Tips

1. **For Large Datasets:**
   - Use Matrix Factorization
   - Enable batch processing
   - Cache recommendations

2. **For Real-time:**
   - Pre-compute similarities
   - Use Redis caching
   - Deploy with load balancing

3. **For Accuracy:**
   - Use Neural CF
   - Combine multiple approaches
   - Evaluate on test set

4. **For Interpretability:**
   - Use Rule-Based
   - Show reasoning
   - Explain constraints

---

## Support

For issues or questions:
1. Check README.md
2. Run demo.py for examples
3. Review code comments
4. Check PROJECT_SUMMARY.md

---

## Version Info

- **Project:** Intelligent Multi-Approach E-Commerce Recommendation System
- **Version:** 1.0
- **Created:** May 2026
- **Status:** Production-Ready

**Ready to recommend! 🎯**
