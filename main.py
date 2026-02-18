#!/usr/bin/env python3
"""
Main demonstration script for SVD-based recommendation system.
Shows how to use the library for training and evaluating recommendations.
"""

import sys

from src.data_generator import RetailDataGenerator
from src.svd_recommender import SVDRecommender
from src.evaluation import RecommendationEvaluator


def main():
    """Run complete recommendation pipeline."""
    
    print("\n" + "="*60)
    print("SVD-BASED RETAIL RECOMMENDATION SYSTEM - POC")
    print("="*60)
    
    # Step 1: Generate synthetic data
    print("\n[1] Generating synthetic retail data...")
    generator = RetailDataGenerator(random_state=42)
    interaction_df, product_df = generator.generate_interaction_matrix(
        n_users=150,
        n_products=80,
        sparsity=0.85
    )
    print(f"    ✓ Created {len(interaction_df)} users × {len(interaction_df.columns)} products matrix")
    print(f"    ✓ Sparsity: {(interaction_df == 0).sum().sum() / (len(interaction_df) * len(interaction_df.columns)):.2%}")
    
    # Step 2: Split data
    print("\n[2] Splitting data into train/test...")
    train_df, test_df = generator.split_data(interaction_df, test_size=0.2)
    print(f"    ✓ Training interactions: {(train_df > 0).sum().sum()}")
    print(f"    ✓ Test interactions: {(test_df > 0).sum().sum()}")
    
    # Step 3: Train SVD model
    print("\n[3] Training SVD recommendation model...")
    recommender = SVDRecommender(n_factors=20, random_state=42)
    recommender.fit(train_df)
    print(f"    ✓ Model trained with {recommender.n_factors} latent factors")
    
    # Show variance explained
    variance_df = recommender.explain_factors()
    print(f"    ✓ Cumulative variance explained by top 5 factors: {variance_df['cumulative_variance'].iloc[4]:.2%}")
    print(f"    ✓ Total variance explained by all factors: {variance_df['cumulative_variance'].iloc[-1]:.2%}")
    
    # Step 4: Generate recommendations
    print("\n[4] Generating sample recommendations...")
    sample_users = interaction_df.index[:5]
    for user_id in sample_users:
        recommendations = recommender.recommend(
            user_id, 
            n_recommendations=5,
            exclude_purchased=True,
            interaction_matrix=train_df
        )
        print(f"\n    {user_id}:")
        for i, (product_id, score) in enumerate(recommendations, 1):
            category = product_df[product_df['product_id'] == product_id]['category'].values[0]
            price = product_df[product_df['product_id'] == product_id]['price'].values[0]
            print(f"      {i}. {product_id} ({category}, ${price}) - Score: {score:.3f}")
    
    # Step 5: Evaluate model
    print("\n[5] Evaluating model performance...")
    eval_results = RecommendationEvaluator.evaluate_model(
        recommender,
        train_df,
        test_df,
        k=10
    )
    
    RecommendationEvaluator.print_summary(eval_results)
    
    # Additional insights
    print("\n[6] Model Insights:")
    print(f"    ✓ Average Precision@10: {eval_results['precision@k'].mean():.4f}")
    print(f"    ✓ Average Recall@10: {eval_results['recall@k'].mean():.4f}")
    print(f"    ✓ Average MRR: {eval_results['mrr'].mean():.4f}")
    
    # Show user coverage
    coverage = (eval_results['mrr'] > 0).sum() / len(eval_results) * 100
    print(f"    ✓ User Coverage (hit rate): {coverage:.2f}%")
    
    print("\n" + "="*60)
    print("POC DEMONSTRATION COMPLETE")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
