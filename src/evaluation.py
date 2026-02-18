"""
Evaluation metrics for recommendation systems.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple


class RecommendationEvaluator:
    """Evaluate recommendation system performance."""
    
    @staticmethod
    def precision_at_k(
        test_interactions: pd.Series,
        recommendations: List[Tuple[str, float]],
        k: int = 10
    ) -> float:
        """Calculate precision@k metric.
        
        Args:
            test_interactions: Series of true interactions
            recommendations: List of (item_id, score) tuples
            k: Number of recommendations to consider
            
        Returns:
            Precision@k score
        """
        rec_products = [rec[0] for rec in recommendations[:k]]
        relevant = sum(1 for product in rec_products if test_interactions.get(product, 0) > 0)
        
        return relevant / k if k > 0 else 0.0
    
    @staticmethod
    def recall_at_k(
        test_interactions: pd.Series,
        recommendations: List[Tuple[str, float]],
        k: int = 10
    ) -> float:
        """Calculate recall@k metric.
        
        Args:
            test_interactions: Series of true interactions
            recommendations: List of (item_id, score) tuples
            k: Number of recommendations to consider
            
        Returns:
            Recall@k score
        """
        rec_products = [rec[0] for rec in recommendations[:k]]
        relevant = sum(1 for product in rec_products if test_interactions.get(product, 0) > 0)
        total_relevant = sum(1 for val in test_interactions.values if val > 0)
        
        return relevant / total_relevant if total_relevant > 0 else 0.0
    
    @staticmethod
    def mean_reciprocal_rank(
        test_interactions: pd.Series,
        recommendations: List[Tuple[str, float]]
    ) -> float:
        """Calculate Mean Reciprocal Rank (MRR).
        
        Args:
            test_interactions: Series of true interactions
            recommendations: List of (item_id, score) tuples
            
        Returns:
            MRR score
        """
        for rank, (product, _) in enumerate(recommendations, 1):
            if test_interactions.get(product, 0) > 0:
                return 1.0 / rank
        return 0.0
    
    @staticmethod
    def evaluate_model(
        recommender,
        train_interactions: pd.DataFrame,
        test_interactions: pd.DataFrame,
        k: int = 10
    ) -> pd.DataFrame:
        """Evaluate recommender model on test set.
        
        Args:
            recommender: Trained recommender object
            train_interactions: Training interaction matrix
            test_interactions: Test interaction matrix
            k: Number of recommendations to evaluate at
            
        Returns:
            DataFrame with evaluation metrics per user
        """
        results = []
        
        for user_id in test_interactions.index:
            # Get test interactions
            test_user = test_interactions.loc[user_id]
            
            # Skip users with no test interactions
            if test_user.sum() == 0:
                continue
            
            # Get recommendations
            try:
                recommendations = recommender.recommend(
                    user_id, 
                    n_recommendations=k,
                    exclude_purchased=True,
                    interaction_matrix=train_interactions
                )
            except ValueError:
                continue
            
            # Calculate metrics
            precision = RecommendationEvaluator.precision_at_k(test_user, recommendations, k)
            recall = RecommendationEvaluator.recall_at_k(test_user, recommendations, k)
            mrr = RecommendationEvaluator.mean_reciprocal_rank(test_user, recommendations)
            
            results.append({
                'user_id': user_id,
                'precision@k': precision,
                'recall@k': recall,
                'mrr': mrr
            })
        
        return pd.DataFrame(results)
    
    @staticmethod
    def print_summary(eval_df: pd.DataFrame) -> None:
        """Print evaluation summary statistics.
        
        Args:
            eval_df: DataFrame with evaluation results
        """
        print("\n" + "="*50)
        print("EVALUATION SUMMARY")
        print("="*50)
        print(f"Number of evaluated users: {len(eval_df)}")
        print(f"\nAverage Precision@k: {eval_df['precision@k'].mean():.4f}")
        print(f"Average Recall@k: {eval_df['recall@k'].mean():.4f}")
        print(f"Average MRR: {eval_df['mrr'].mean():.4f}")
        print("="*50 + "\n")
