"""
Data generator for synthetic retail recommendation dataset.
Creates user-product interaction matrix with realistic patterns.
"""

import numpy as np
import pandas as pd
from typing import Tuple


class RetailDataGenerator:
    """Generate synthetic retail transaction data."""
    
    def __init__(self, random_state: int = 42):
        """Initialize the data generator.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        np.random.seed(random_state)
    
    def generate_interaction_matrix(
        self, 
        n_users: int = 100, 
        n_products: int = 50,
        sparsity: float = 0.8
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Generate user-product interaction matrix.
        
        Args:
            n_users: Number of users
            n_products: Number of products
            sparsity: Fraction of missing interactions (0-1)
            
        Returns:
            Tuple of (interaction matrix, product info dataframe)
        """
        # Create interaction matrix
        interactions = np.random.choice(
            [0, 1, 2, 3, 4, 5],
            size=(n_users, n_products),
            p=[sparsity, 0.05, 0.05, 0.05, 0.05, 1-sparsity-0.15]
        )
        
        # Create interaction dataframe
        interaction_df = pd.DataFrame(
            interactions,
            index=[f'user_{i}' for i in range(n_users)],
            columns=[f'product_{j}' for j in range(n_products)]
        )
        
        # Create product metadata
        categories = ['electronics', 'clothing', 'home', 'sports', 'food']
        product_df = pd.DataFrame({
            'product_id': [f'product_{j}' for j in range(n_products)],
            'category': np.random.choice(categories, n_products),
            'price': np.random.uniform(10, 500, n_products).round(2)
        })
        
        return interaction_df, product_df
    
    def split_data(
        self, 
        interaction_df: pd.DataFrame, 
        test_size: float = 0.2
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split interaction matrix into train and test sets.
        
        Args:
            interaction_df: User-product interaction matrix
            test_size: Fraction of non-zero interactions for test
            
        Returns:
            Tuple of (train matrix, test matrix)
        """
        train_df = interaction_df.copy()
        test_df = pd.DataFrame(0, index=interaction_df.index, columns=interaction_df.columns)
        
        # Randomly select interactions for test set
        for user in interaction_df.index:
            user_interactions = interaction_df.loc[user]
            nonzero_indices = np.where(user_interactions > 0)[0]
            
            if len(nonzero_indices) > 0:
                n_test = max(1, int(len(nonzero_indices) * test_size))
                test_indices = np.random.choice(nonzero_indices, n_test, replace=False)
                
                test_df.loc[user, test_indices] = interaction_df.loc[user, test_indices]
                train_df.loc[user, test_indices] = 0
        
        return train_df, test_df
