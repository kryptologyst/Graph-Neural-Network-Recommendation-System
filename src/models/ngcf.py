"""NGCF model for recommendation systems."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class NGCF(nn.Module):
    """Neural Graph Collaborative Filtering (NGCF) model.
    
    NGCF extends GCN by incorporating user-item interaction modeling
    with non-linear transformations and residual connections.
    """
    
    def __init__(self, 
                 num_users: int,
                 num_items: int,
                 embedding_dim: int = 64,
                 num_layers: int = 3,
                 dropout: float = 0.1,
                 use_bias: bool = True,
                 normalize: bool = True):
        """Initialize NGCF model.
        
        Args:
            num_users: Number of users
            num_items: Number of items
            embedding_dim: Embedding dimension
            num_layers: Number of GCN layers
            dropout: Dropout rate
            use_bias: Whether to use bias in GCN layers
            normalize: Whether to normalize embeddings
        """
        super().__init__()
        
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.normalize = normalize
        
        # User and item embeddings
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        # GCN layers with non-linear activation
        self.convs = nn.ModuleList([
            GCNConv(embedding_dim, embedding_dim, add_self_loops=False, bias=use_bias)
            for _ in range(num_layers)
        ])
        
        # Non-linear transformation layers
        self.transform_layers = nn.ModuleList([
            nn.Linear(embedding_dim, embedding_dim)
            for _ in range(num_layers)
        ])
        
        # Dropout
        self.dropout_layer = nn.Dropout(dropout)
        
        # Initialize embeddings
        self._init_embeddings()
        
    def _init_embeddings(self) -> None:
        """Initialize embeddings."""
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)
        
    def forward(self, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.
        
        Args:
            edge_index: Edge index tensor [2, num_edges]
            
        Returns:
            Tuple of (user_embeddings, item_embeddings)
        """
        # Get initial embeddings
        user_emb = self.user_embedding.weight
        item_emb = self.item_embedding.weight
        
        # Concatenate user and item embeddings
        all_emb = torch.cat([user_emb, item_emb], dim=0)
        
        # Apply GCN layers with non-linear transformations
        embeddings = [all_emb]
        for conv, transform in zip(self.convs, self.transform_layers):
            # GCN aggregation
            aggregated = conv(all_emb, edge_index)
            
            # Non-linear transformation
            transformed = transform(aggregated)
            
            # Residual connection
            all_emb = all_emb + transformed
            
            # Activation and dropout
            all_emb = F.relu(all_emb)
            all_emb = self.dropout_layer(all_emb)
            
            embeddings.append(all_emb)
        
        # Average embeddings from all layers
        all_emb = torch.mean(torch.stack(embeddings), dim=0)
        
        # Normalize embeddings
        if self.normalize:
            all_emb = F.normalize(all_emb, p=2, dim=1)
        
        # Split back to users and items
        user_embeddings = all_emb[:self.num_users]
        item_embeddings = all_emb[self.num_users:]
        
        return user_embeddings, item_embeddings
    
    def get_user_item_embeddings(self, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Get user and item embeddings.
        
        Args:
            edge_index: Edge index tensor [2, num_edges]
            
        Returns:
            Tuple of (user_embeddings, item_embeddings)
        """
        return self.forward(edge_index)
    
    def predict(self, 
                user_ids: torch.Tensor, 
                item_ids: torch.Tensor,
                edge_index: torch.Tensor) -> torch.Tensor:
        """Predict scores for user-item pairs.
        
        Args:
            user_ids: User IDs [batch_size]
            item_ids: Item IDs [batch_size]
            edge_index: Edge index tensor [2, num_edges]
            
        Returns:
            torch.Tensor: Prediction scores [batch_size]
        """
        user_embeddings, item_embeddings = self.forward(edge_index)
        
        user_emb = user_embeddings[user_ids]
        item_emb = item_embeddings[item_ids]
        
        scores = torch.sum(user_emb * item_emb, dim=1)
        
        return scores
    
    def get_all_scores(self, user_id: int, edge_index: torch.Tensor) -> torch.Tensor:
        """Get scores for a user against all items.
        
        Args:
            user_id: User ID
            edge_index: Edge index tensor [2, num_edges]
            
        Returns:
            torch.Tensor: Scores for all items [num_items]
        """
        user_embeddings, item_embeddings = self.forward(edge_index)
        
        user_emb = user_embeddings[user_id]
        scores = torch.matmul(user_emb, item_embeddings.t())
        
        return scores
