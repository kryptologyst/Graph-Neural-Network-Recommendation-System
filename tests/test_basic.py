"""Basic tests for the recommendation system."""

import pytest
import torch
import numpy as np

from src.models.lightgcn import LightGCN
from src.models.ngcf import NGCF
from src.data.synthetic_dataset import SyntheticDataset
from src.utils.device import get_device, set_seed
from src.utils.metrics import compute_bpr_loss


class TestModels:
    """Test model implementations."""
    
    def test_lightgcn_initialization(self):
        """Test LightGCN model initialization."""
        model = LightGCN(
            num_users=100,
            num_items=100,
            embedding_dim=32,
            num_layers=2
        )
        
        assert model.num_users == 100
        assert model.num_items == 100
        assert model.embedding_dim == 32
        assert model.num_layers == 2
        assert len(model.convs) == 2
    
    def test_ngcf_initialization(self):
        """Test NGCF model initialization."""
        model = NGCF(
            num_users=100,
            num_items=100,
            embedding_dim=32,
            num_layers=2
        )
        
        assert model.num_users == 100
        assert model.num_items == 100
        assert model.embedding_dim == 32
        assert model.num_layers == 2
        assert len(model.convs) == 2
        assert len(model.transform_layers) == 2
    
    def test_lightgcn_forward(self):
        """Test LightGCN forward pass."""
        model = LightGCN(
            num_users=10,
            num_items=10,
            embedding_dim=16,
            num_layers=2
        )
        
        # Create dummy edge index
        edge_index = torch.tensor([[0, 1, 2], [10, 11, 12]], dtype=torch.long)
        
        user_embeddings, item_embeddings = model(edge_index)
        
        assert user_embeddings.shape == (10, 16)
        assert item_embeddings.shape == (10, 16)
    
    def test_ngcf_forward(self):
        """Test NGCF forward pass."""
        model = NGCF(
            num_users=10,
            num_items=10,
            embedding_dim=16,
            num_layers=2
        )
        
        # Create dummy edge index
        edge_index = torch.tensor([[0, 1, 2], [10, 11, 12]], dtype=torch.long)
        
        user_embeddings, item_embeddings = model(edge_index)
        
        assert user_embeddings.shape == (10, 16)
        assert item_embeddings.shape == (10, 16)


class TestDataset:
    """Test dataset functionality."""
    
    def test_synthetic_dataset_creation(self):
        """Test synthetic dataset creation."""
        dataset = SyntheticDataset(
            num_users=50,
            num_items=50,
            num_interactions=200,
            seed=42
        )
        
        assert dataset.num_users == 50
        assert dataset.num_items == 50
        assert len(dataset.interactions) == 200
        assert len(dataset.train_interactions) > 0
        assert len(dataset.val_interactions) > 0
        assert len(dataset.test_interactions) > 0
    
    def test_dataset_splits(self):
        """Test dataset splits sum correctly."""
        dataset = SyntheticDataset(
            num_users=100,
            num_items=100,
            num_interactions=1000,
            train_ratio=0.8,
            val_ratio=0.1,
            test_ratio=0.1,
            seed=42
        )
        
        total_split = (len(dataset.train_interactions) + 
                      len(dataset.val_interactions) + 
                      len(dataset.test_interactions))
        
        assert total_split == len(dataset.interactions)
    
    def test_graph_data_creation(self):
        """Test PyG Data object creation."""
        dataset = SyntheticDataset(
            num_users=20,
            num_items=20,
            num_interactions=100,
            seed=42
        )
        
        graph_data = dataset.get_graph_data()
        
        assert graph_data.x.shape[0] == 40  # 20 users + 20 items
        assert graph_data.edge_index.shape[0] == 2
        assert graph_data.node_type.shape[0] == 40


class TestUtils:
    """Test utility functions."""
    
    def test_device_detection(self):
        """Test device detection."""
        device = get_device()
        assert isinstance(device, torch.device)
    
    def test_seed_setting(self):
        """Test random seed setting."""
        set_seed(42)
        
        # Test that setting seed produces deterministic results
        torch.manual_seed(42)
        a = torch.randn(10)
        
        set_seed(42)
        torch.manual_seed(42)
        b = torch.randn(10)
        
        assert torch.allclose(a, b)
    
    def test_bpr_loss(self):
        """Test BPR loss computation."""
        batch_size = 32
        embedding_dim = 16
        num_items = 100
        
        user_embeddings = torch.randn(batch_size, embedding_dim)
        item_embeddings = torch.randn(num_items, embedding_dim)
        positive_items = torch.randint(0, num_items, (batch_size,))
        negative_items = torch.randint(0, num_items, (batch_size,))
        
        loss = compute_bpr_loss(
            user_embeddings,
            item_embeddings,
            positive_items,
            negative_items
        )
        
        assert isinstance(loss, torch.Tensor)
        assert loss.item() >= 0  # Loss should be non-negative


if __name__ == "__main__":
    pytest.main([__file__])
