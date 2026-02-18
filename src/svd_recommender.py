"""
SVD-based collaborative filtering recommendation system.
Uses Singular Value Decomposition for latent factor modeling.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from typing import Tuple, List


class SVDRecommender:
    """Collaborative filtering recommender using SVD."""
    
    def __init__(self, n_factors: int = 20, random_state: int = 42):
        """Initialize SVD recommender.
        
        Args:
            n_factors: Number of latent factors
            random_state: Random seed for reproducibility
        """
        self.n_factors = n_factors
        self.random_state = random_state
        self.svd = TruncatedSVD(n_components=n_factors, random_state=random_state)
        self.user_factors = None
        self.product_factors = None
        self.user_index = None
        self.product_index = None
    
    def fit(self, interaction_matrix: pd.DataFrame) -> 'SVDRecommender':
        """Fit SVD model on interaction matrix.
        
        Args:
            interaction_matrix: User-product interaction matrix
            
        Returns:
            Self for method chaining
        """
        # Store indices
        self.user_index = interaction_matrix.index
        self.product_index = interaction_matrix.columns
        
        # Apply SVD decomposition
        self.product_factors = self.svd.fit_transform(interaction_matrix.values)
        self.user_factors = self.svd.components_.T
        
        return self
    
    def predict_matrix(self) -> pd.DataFrame:
        """Generate predicted interaction matrix.
        
        Returns:
            Predicted user-product interaction matrix
        """
        if self.user_factors is None or self.product_factors is None:
            raise ValueError("Model must be fitted before prediction")
        
        predictions = np.dot(self.product_factors, self.user_factors.T)
        
        return pd.DataFrame(
            predictions,
            index=self.user_index,
            columns=self.product_index
        )
    
    def recommend(
        self, 
        user_id: str, 
        n_recommendations: int = 10,
        exclude_purchased: bool = True,
        interaction_matrix: pd.DataFrame = None
    ) -> List[Tuple[str, float]]:
        """Generate recommendations for a user.
        
        Args:
            user_id: User identifier
            n_recommendations: Number of recommendations to return
            exclude_purchased: Whether to exclude already purchased items
            interaction_matrix: Original interaction matrix (for excluding purchases)
            
        Returns:
            List of (product_id, score) tuples
        """
        predictions = self.predict_matrix()
        
        if user_id not in predictions.index:
            raise ValueError(f"User {user_id} not found in model")
        
        user_scores = predictions.loc[user_id]
        
        # Exclude already purchased items
        if exclude_purchased and interaction_matrix is not None:
            purchased = interaction_matrix.loc[user_id]
            user_scores = user_scores[purchased == 0]
        
        # Sort and return top recommendations
        top_products = user_scores.nlargest(n_recommendations)
        
        return list(zip(top_products.index, top_products.values))
    
    def explain_factors(self) -> pd.DataFrame:
        """Return explained variance ratio for each factor.
        
        Returns:
            DataFrame with explained variance information
        """
        explained_var = self.svd.explained_variance_ratio_
        cumsum_var = np.cumsum(explained_var)
        
        return pd.DataFrame({
            'factor': range(len(explained_var)),
            'explained_variance': explained_var,
            'cumulative_variance': cumsum_var
        })
