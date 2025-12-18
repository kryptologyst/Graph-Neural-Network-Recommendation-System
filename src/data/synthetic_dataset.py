"""Synthetic dataset for recommendation systems."""

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from sklearn.model_selection import train_test_split


class SyntheticDataset:
    """Synthetic user-item interaction dataset for recommendation systems."""
    
    def __init__(self, 
                 num_users: int = 1000,
                 num_items: int = 1000,
                 num_interactions: int = 10000,
                 train_ratio: float = 0.8,
                 val_ratio: float = 0.1,
                 test_ratio: float = 0.1,
                 negative_sampling_ratio: float = 1.0,
                 seed: int = 42):
        """Initialize synthetic dataset.
        
        Args:
            num_users: Number of users
            num_items: Number of items
            num_interactions: Number of positive interactions
            train_ratio: Ratio of interactions for training
            val_ratio: Ratio of interactions for validation
            test_ratio: Ratio of interactions for testing
            negative_sampling_ratio: Ratio of negative samples per positive
            seed: Random seed
        """
        self.num_users = num_users
        self.num_items = num_items
        self.num_interactions = num_interactions
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.negative_sampling_ratio = negative_sampling_ratio
        self.seed = seed
        
        # Set random seed
        np.random.seed(seed)
        
        # Generate data
        self._generate_interactions()
        self._create_splits()
        self._create_negative_samples()
        
    def _generate_interactions(self) -> None:
        """Generate synthetic user-item interactions."""
        # Generate interactions with some structure
        # Users have preferences for certain item categories
        num_categories = 10
        items_per_category = self.num_items // num_categories
        
        interactions = []
        
        for _ in range(self.num_interactions):
            user_id = np.random.randint(0, self.num_users)
            
            # Users prefer items from certain categories
            preferred_categories = np.random.choice(
                num_categories, 
                size=np.random.randint(1, 4), 
                replace=False
            )
            
            # Choose item from preferred categories with higher probability
            if np.random.random() < 0.7:  # 70% from preferred categories
                category = np.random.choice(preferred_categories)
                item_id = np.random.randint(
                    category * items_per_category,
                    min((category + 1) * items_per_category, self.num_items)
                )
            else:  # 30% random
                item_id = np.random.randint(0, self.num_items)
            
            interactions.append((user_id, item_id))
        
        self.interactions = np.array(interactions)
        
    def _create_splits(self) -> None:
        """Create train/validation/test splits."""
        # Split interactions
        train_size = int(len(self.interactions) * self.train_ratio)
        val_size = int(len(self.interactions) * self.val_ratio)
        
        # Random split
        indices = np.random.permutation(len(self.interactions))
        
        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]
        
        self.train_interactions = self.interactions[train_indices]
        self.val_interactions = self.interactions[val_indices]
        self.test_interactions = self.interactions[test_indices]
        
    def _create_negative_samples(self) -> None:
        """Create negative samples for training."""
        # For each positive interaction, sample negative items
        train_negatives = []
        
        for user_id, _ in self.train_interactions:
            # Sample negative items that user hasn't interacted with
            user_items = set(self.interactions[self.interactions[:, 0] == user_id, 1])
            
            for _ in range(int(self.negative_sampling_ratio)):
                neg_item = np.random.randint(0, self.num_items)
                while neg_item in user_items:
                    neg_item = np.random.randint(0, self.num_items)
                train_negatives.append((user_id, neg_item))
        
        self.train_negatives = np.array(train_negatives)
        
    def get_train_data(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get training data (positives and negatives).
        
        Returns:
            Tuple of (positive_interactions, negative_interactions)
        """
        pos_tensor = torch.tensor(self.train_interactions, dtype=torch.long)
        neg_tensor = torch.tensor(self.train_negatives, dtype=torch.long)
        
        return pos_tensor, neg_tensor
    
    def get_val_data(self) -> torch.Tensor:
        """Get validation data.
        
        Returns:
            torch.Tensor: Validation interactions
        """
        return torch.tensor(self.val_interactions, dtype=torch.long)
    
    def get_test_data(self) -> torch.Tensor:
        """Get test data.
        
        Returns:
            torch.Tensor: Test interactions
        """
        return torch.tensor(self.test_interactions, dtype=torch.long)
    
    def get_graph_data(self) -> Data:
        """Get PyTorch Geometric Data object for the full graph.
        
        Returns:
            Data: PyG Data object
        """
        # Create edge index (user-item interactions)
        # Users are nodes 0 to num_users-1, items are nodes num_users to num_users+num_items-1
        user_indices = self.interactions[:, 0]
        item_indices = self.interactions[:, 1] + self.num_users
        
        # Create bidirectional edges
        edge_index = torch.stack([
            torch.cat([user_indices, item_indices]),
            torch.cat([item_indices, user_indices])
        ], dim=0)
        
        # Create node features (identity matrix)
        num_nodes = self.num_users + self.num_items
        x = torch.eye(num_nodes)
        
        # Create node types (0 for users, 1 for items)
        node_type = torch.zeros(num_nodes, dtype=torch.long)
        node_type[self.num_users:] = 1
        
        return Data(x=x, edge_index=edge_index, node_type=node_type)
    
    def get_user_item_masks(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get masks for users and items.
        
        Returns:
            Tuple of (user_mask, item_mask)
        """
        user_mask = torch.zeros(self.num_users + self.num_items, dtype=torch.bool)
        user_mask[:self.num_users] = True
        
        item_mask = torch.zeros(self.num_users + self.num_items, dtype=torch.bool)
        item_mask[self.num_users:] = True
        
        return user_mask, item_mask
    
    def save_to_csv(self, data_dir: str) -> None:
        """Save dataset to CSV files.
        
        Args:
            data_dir: Directory to save files
        """
        os.makedirs(data_dir, exist_ok=True)
        
        # Save interactions
        interactions_df = pd.DataFrame(self.interactions, columns=['user_id', 'item_id'])
        interactions_df.to_csv(os.path.join(data_dir, 'interactions.csv'), index=False)
        
        # Save splits
        train_df = pd.DataFrame(self.train_interactions, columns=['user_id', 'item_id'])
        val_df = pd.DataFrame(self.val_interactions, columns=['user_id', 'item_id'])
        test_df = pd.DataFrame(self.test_interactions, columns=['user_id', 'item_id'])
        
        train_df.to_csv(os.path.join(data_dir, 'train.csv'), index=False)
        val_df.to_csv(os.path.join(data_dir, 'val.csv'), index=False)
        test_df.to_csv(os.path.join(data_dir, 'test.csv'), index=False)
        
        # Save negatives
        negatives_df = pd.DataFrame(self.train_negatives, columns=['user_id', 'item_id'])
        negatives_df.to_csv(os.path.join(data_dir, 'train_negatives.csv'), index=False)
        
        # Save metadata
        metadata = {
            'num_users': self.num_users,
            'num_items': self.num_items,
            'num_interactions': self.num_interactions,
            'train_ratio': self.train_ratio,
            'val_ratio': self.val_ratio,
            'test_ratio': self.test_ratio,
            'negative_sampling_ratio': self.negative_sampling_ratio,
            'seed': self.seed
        }
        
        metadata_df = pd.DataFrame([metadata])
        metadata_df.to_csv(os.path.join(data_dir, 'metadata.csv'), index=False)
