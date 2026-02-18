# Retail Recommendation System - Classic SVD POC

A Proof of Concept for a collaborative filtering recommendation system using Singular Value Decomposition (SVD).

## Overview

This project demonstrates a complete pipeline for building and evaluating a recommendation system based on classic collaborative filtering using SVD. It includes:

- **Data Generation**: Synthetic retail transaction data with configurable sparsity
- **SVD Model**: TruncatedSVD-based collaborative filtering
- **Recommendation Engine**: Generate personalized recommendations with configurable exclusions
- **Evaluation Metrics**: Precision@k, Recall@k, Mean Reciprocal Rank (MRR)

## Project Structure

```
retail_recomendation_baseline/
├── main.py                          # Main demonstration script
├── requirements.txt                 # Python dependencies
├── src/
│   ├── __init__.py
│   ├── data_generator.py           # Synthetic data generation
│   ├── svd_recommender.py          # SVD-based recommendation model
│   └── evaluation.py               # Evaluation metrics
├── notebooks/
│   └── svd_recommendation_tutorial.ipynb  # Interactive tutorial
└── data/                           # Data storage (optional)
```

## Installation

```bash
# Create virtual environment (optional)
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Run the demonstration script:

```bash
python main.py
```

This will:
1. Generate synthetic retail data (150 users, 80 products)
2. Split into train/test sets
3. Train an SVD model with 20 latent factors
4. Generate sample recommendations
5. Evaluate model performance on test set

### Example output:

```
============================================================
SVD-BASED RETAIL RECOMMENDATION SYSTEM - POC
============================================================

[1] Generating synthetic retail data...
    ✓ Created 150 users × 80 products matrix
    ✓ Sparsity: 85.00%

[2] Splitting data into train/test...
    ✓ Training interactions: 1547
    ✓ Test interactions: 386

[3] Training SVD recommendation model...
    ✓ Model trained with 20 latent factors
    ✓ Cumulative variance explained by top 5 factors: 87.54%

[4] Generating sample recommendations...
    user_0:
      1. product_15 (electronics, $145.23) - Score: 0.847
      ...
```

## Usage Example

```python
from src.data_generator import RetailDataGenerator
from src.svd_recommender import SVDRecommender
from src.evaluation import RecommendationEvaluator

# Generate data
generator = RetailDataGenerator(random_state=42)
interaction_df, product_df = generator.generate_interaction_matrix(
    n_users=200, 
    n_products=100,
    sparsity=0.90
)

# Split data
train_df, test_df = generator.split_data(interaction_df, test_size=0.2)

# Train model
recommender = SVDRecommender(n_factors=20)
recommender.fit(train_df)

# Get recommendations
recs = recommender.recommend('user_0', n_recommendations=10)
# Returns: [('product_5', 0.85), ('product_12', 0.78), ...]

# Evaluate
results = RecommendationEvaluator.evaluate_model(
    recommender, train_df, test_df, k=10
)
print(f"Mean Precision@10: {results['precision@k'].mean():.4f}")
```

## Key Classes

### `RetailDataGenerator`
Generates synthetic user-product interaction matrices with realistic sparsity patterns.

Methods:
- `generate_interaction_matrix()`: Create random interaction matrix with product metadata
- `split_data()`: Split into train/test sets preserving data structure

### `SVDRecommender`
Collaborative filtering model using TruncatedSVD from scikit-learn.

Methods:
- `fit()`: Train model on interaction matrix
- `predict_matrix()`: Generate full predictions
- `recommend()`: Get top-k recommendations for a user
- `explain_factors()`: Analyze variance explained per factor

### `RecommendationEvaluator`
Evaluation utilities for recommendation systems.

Methods:
- `precision_at_k()`: Compute Precision@k
- `recall_at_k()`: Compute Recall@k
- `mean_reciprocal_rank()`: Compute MRR
- `evaluate_model()`: Full evaluation on test set

## Model Details

### SVD Decomposition

The interaction matrix $R$ is decomposed as:

$$R \approx U \cdot \Sigma \cdot V^T$$

Where:
- $U$: User factor matrix (150 × 20)
- $\Sigma$: Diagonal matrix of singular values (20 × 20)
- $V^T$: Product factor matrix (20 × 80)

Predictions are made by reconstructing: $\hat{R} = U \cdot \Sigma \cdot V^T$

### Evaluation Metrics

- **Precision@k**: $\frac{\text{# relevant recommendations in top-k}}{\text{k}}$
- **Recall@k**: $\frac{\text{# relevant recommendations in top-k}}{\text{# relevant items for user}}$
- **MRR**: $\frac{1}{\text{rank of first relevant recommendation}}$

## Parameters to Tune

- `n_factors`: Number of latent factors (default: 20)
  - Lower values = faster training, simpler model
  - Higher values = more expressive, risk of overfitting
- `sparsity`: Percentage of zero interactions (default: 0.85)
  - Higher = more realistic, but harder problem
- `test_size`: Fraction of interactions for testing (default: 0.2)

## Limitations & Future Work

### Current Limitations:
1. **Cold-start problem**: Cannot recommend for new users/products
2. **No temporal dynamics**: Ignores when interactions occurred
3. **No demographic/content features**: Pure collaborative filtering
4. **Dense computation**: Requires storing factorized matrices in memory

### Potential Improvements:
1. Implement **implicit feedback** handling
2. Add **regularization** to prevent overfitting
3. Use **hyperparameter tuning** for optimal n_factors
4. Implement **matrix factorization alternatives** (NMF, PMF, etc.)
5. Add **cold-start strategies** (content-based fallback)
6. Include **temporal modeling** for trend capture
7. Implement **ensemble methods** combining multiple models

## Interactive Exploration

For detailed exploration with visualizations, open the Jupyter notebook:

```bash
jupyter notebook notebooks/svd_recommendation_tutorial.ipynb
```

This includes:
- Data distribution analysis
- Matrix sparsity visualization
- Variance explained by latent factors
- Recommendation examples
- Evaluation metric distributions
- Category and price analysis

## Dependencies

- **numpy**: Numerical computing
- **pandas**: Data manipulation
- **scikit-learn**: SVD decomposition and utilities
- **scipy**: Scientific computing functions
- **matplotlib**: Visualization
- **seaborn**: Statistical plotting
- **jupyter**: Interactive notebooks (optional)

## References

- [Collaborative Filtering - Wikipedia](https://en.wikipedia.org/wiki/Collaborative_filtering)
- [Matrix Factorization - Stanford CS224W](http://snap.stanford.edu/class/cs224w-readings/koren08netflix.pdf)
- [scikit-learn TruncatedSVD](https://scikit-learn.org/stable/modules/decomposition.html#truncated-singular-value-decomposition)

## License

MIT License - Feel free to use and modify for your projects!

## Author

Roman Shcherbakov - 2026
