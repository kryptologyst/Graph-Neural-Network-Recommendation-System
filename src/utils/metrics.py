"""Evaluation metrics for recommendation systems."""

from typing import List, Tuple

import torch
import torch.nn.functional as F
from torchmetrics import Metric, MetricCollection
from torchmetrics.retrieval import RetrievalMRR, RetrievalNDCG, RetrievalPrecisionRecall


class RecommendationMetrics(MetricCollection):
    """Collection of recommendation metrics."""
    
    def __init__(self, top_k: List[int] = [5, 10, 20]):
        """Initialize recommendation metrics.
        
        Args:
            top_k: List of k values for top-k metrics
        """
        metrics = {}
        
        for k in top_k:
            metrics.update({
                f"ndcg@{k}": RetrievalNDCG(top_k=k),
                f"precision@{k}": RetrievalPrecisionRecall(top_k=k, metric="precision"),
                f"recall@{k}": RetrievalPrecisionRecall(top_k=k, metric="recall"),
                f"hit_rate@{k}": RetrievalPrecisionRecall(top_k=k, metric="recall"),  # Same as recall
            })
        
        metrics["mrr"] = RetrievalMRR()
        
        super().__init__(metrics)


def compute_bpr_loss(user_embeddings: torch.Tensor, 
                    item_embeddings: torch.Tensor,
                    positive_items: torch.Tensor,
                    negative_items: torch.Tensor) -> torch.Tensor:
    """Compute Bayesian Personalized Ranking (BPR) loss.
    
    Args:
        user_embeddings: User embeddings [batch_size, embedding_dim]
        item_embeddings: Item embeddings [num_items, embedding_dim]
        positive_items: Positive item indices [batch_size]
        negative_items: Negative item indices [batch_size]
        
    Returns:
        torch.Tensor: BPR loss
    """
    # Get embeddings for positive and negative items
    pos_embeddings = item_embeddings[positive_items]  # [batch_size, embedding_dim]
    neg_embeddings = item_embeddings[negative_items]  # [batch_size, embedding_dim]
    
    # Compute scores
    pos_scores = torch.sum(user_embeddings * pos_embeddings, dim=1)  # [batch_size]
    neg_scores = torch.sum(user_embeddings * neg_embeddings, dim=1)  # [batch_size]
    
    # BPR loss: -log(sigmoid(pos_score - neg_score))
    loss = -torch.log(torch.sigmoid(pos_scores - neg_scores)).mean()
    
    return loss


def compute_ranking_loss(user_embeddings: torch.Tensor,
                        item_embeddings: torch.Tensor,
                        positive_items: torch.Tensor,
                        negative_items: torch.Tensor,
                        margin: float = 1.0) -> torch.Tensor:
    """Compute margin ranking loss.
    
    Args:
        user_embeddings: User embeddings [batch_size, embedding_dim]
        item_embeddings: Item embeddings [num_items, embedding_dim]
        positive_items: Positive item indices [batch_size]
        negative_items: Negative item indices [batch_size]
        margin: Margin for ranking loss
        
    Returns:
        torch.Tensor: Ranking loss
    """
    # Get embeddings for positive and negative items
    pos_embeddings = item_embeddings[positive_items]  # [batch_size, embedding_dim]
    neg_embeddings = item_embeddings[negative_items]  # [batch_size, embedding_dim]
    
    # Compute scores
    pos_scores = torch.sum(user_embeddings * pos_embeddings, dim=1)  # [batch_size]
    neg_scores = torch.sum(user_embeddings * neg_embeddings, dim=1)  # [batch_size]
    
    # Margin ranking loss: max(0, margin - pos_score + neg_score)
    loss = F.relu(margin - pos_scores + neg_scores).mean()
    
    return loss
