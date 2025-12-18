"""Evaluation module for recommendation models."""

from typing import Dict, List, Tuple

import torch
import numpy as np
from torchmetrics import MetricCollection
from torchmetrics.retrieval import RetrievalMRR, RetrievalNDCG, RetrievalPrecisionRecall


class RecommendationEvaluator:
    """Evaluator for recommendation models."""
    
    def __init__(self, top_k: List[int] = [5, 10, 20]):
        """Initialize evaluator.
        
        Args:
            top_k: List of k values for top-k metrics
        """
        self.top_k = top_k
        self.metrics = self._create_metrics()
    
    def _create_metrics(self) -> Dict[str, MetricCollection]:
        """Create metrics for each k value."""
        metrics = {}
        
        for k in self.top_k:
            metrics[f"k_{k}"] = MetricCollection({
                f"ndcg@{k}": RetrievalNDCG(top_k=k),
                f"precision@{k}": RetrievalPrecisionRecall(top_k=k, metric="precision"),
                f"recall@{k}": RetrievalPrecisionRecall(top_k=k, metric="recall"),
                f"hit_rate@{k}": RetrievalPrecisionRecall(top_k=k, metric="recall"),
            })
        
        metrics["mrr"] = MetricCollection({"mrr": RetrievalMRR()})
        
        return metrics
    
    def evaluate(self, 
                 model: torch.nn.Module,
                 test_data: torch.Tensor,
                 edge_index: torch.Tensor,
                 num_users: int,
                 num_items: int,
                 device: torch.device) -> Dict[str, float]:
        """Evaluate model on test data.
        
        Args:
            model: Trained model
            test_data: Test interactions [num_test, 2]
            edge_index: Graph edge index
            num_users: Number of users
            num_items: Number of items
            device: Device to use
            
        Returns:
            Dict of evaluation metrics
        """
        model.eval()
        
        with torch.no_grad():
            # Get user and item embeddings
            user_embeddings, item_embeddings = model(edge_index)
            
            # Evaluate for each user
            all_metrics = {}
            
            for k in self.top_k:
                all_metrics[f"ndcg@{k}"] = []
                all_metrics[f"precision@{k}"] = []
                all_metrics[f"recall@{k}"] = []
                all_metrics[f"hit_rate@{k}"] = []
            
            all_metrics["mrr"] = []
            
            # Group test data by user
            test_users = test_data[:, 0].unique()
            
            for user_id in test_users:
                user_id = user_id.item()
                
                # Get test items for this user
                user_test_items = test_data[test_data[:, 0] == user_id, 1]
                
                if len(user_test_items) == 0:
                    continue
                
                # Get user embedding
                user_emb = user_embeddings[user_id]
                
                # Compute scores for all items
                scores = torch.matmul(user_emb, item_embeddings.t())
                
                # Create target vector (1 for test items, 0 for others)
                targets = torch.zeros(num_items, device=device)
                targets[user_test_items] = 1
                
                # Compute metrics
                for k in self.top_k:
                    # Get top-k items
                    _, top_k_indices = torch.topk(scores, k)
                    
                    # Compute metrics
                    hits = targets[top_k_indices].sum().item()
                    precision = hits / k
                    recall = hits / len(user_test_items) if len(user_test_items) > 0 else 0
                    hit_rate = 1.0 if hits > 0 else 0.0
                    
                    # NDCG
                    dcg = 0.0
                    for i, idx in enumerate(top_k_indices):
                        if targets[idx] == 1:
                            dcg += 1.0 / np.log2(i + 2)
                    
                    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(k, len(user_test_items))))
                    ndcg = dcg / idcg if idcg > 0 else 0.0
                    
                    all_metrics[f"ndcg@{k}"].append(ndcg)
                    all_metrics[f"precision@{k}"].append(precision)
                    all_metrics[f"recall@{k}"].append(recall)
                    all_metrics[f"hit_rate@{k}"].append(hit_rate)
                
                # MRR
                sorted_indices = torch.argsort(scores, descending=True)
                for i, idx in enumerate(sorted_indices):
                    if targets[idx] == 1:
                        mrr = 1.0 / (i + 1)
                        all_metrics["mrr"].append(mrr)
                        break
                else:
                    all_metrics["mrr"].append(0.0)
            
            # Compute average metrics
            results = {}
            for metric_name, values in all_metrics.items():
                if values:
                    results[metric_name] = np.mean(values)
                else:
                    results[metric_name] = 0.0
            
            return results
    
    def evaluate_batch(self, 
                      model: torch.nn.Module,
                      test_data: torch.Tensor,
                      edge_index: torch.Tensor,
                      batch_size: int = 1000,
                      device: torch.device = None) -> Dict[str, float]:
        """Evaluate model in batches for efficiency.
        
        Args:
            model: Trained model
            test_data: Test interactions [num_test, 2]
            edge_index: Graph edge index
            batch_size: Batch size for evaluation
            device: Device to use
            
        Returns:
            Dict of evaluation metrics
        """
        model.eval()
        
        if device is None:
            device = next(model.parameters()).device
        
        with torch.no_grad():
            # Get user and item embeddings
            user_embeddings, item_embeddings = model(edge_index)
            
            # Initialize metrics
            all_metrics = {}
            for k in self.top_k:
                all_metrics[f"ndcg@{k}"] = []
                all_metrics[f"precision@{k}"] = []
                all_metrics[f"recall@{k}"] = []
                all_metrics[f"hit_rate@{k}"] = []
            all_metrics["mrr"] = []
            
            # Get unique users
            test_users = test_data[:, 0].unique()
            
            # Process users in batches
            for i in range(0, len(test_users), batch_size):
                batch_users = test_users[i:i + batch_size]
                
                for user_id in batch_users:
                    user_id = user_id.item()
                    
                    # Get test items for this user
                    user_test_items = test_data[test_data[:, 0] == user_id, 1]
                    
                    if len(user_test_items) == 0:
                        continue
                    
                    # Get user embedding
                    user_emb = user_embeddings[user_id]
                    
                    # Compute scores for all items
                    scores = torch.matmul(user_emb, item_embeddings.t())
                    
                    # Create target vector
                    targets = torch.zeros(item_embeddings.size(0), device=device)
                    targets[user_test_items] = 1
                    
                    # Compute metrics for each k
                    for k in self.top_k:
                        # Get top-k items
                        _, top_k_indices = torch.topk(scores, k)
                        
                        # Compute metrics
                        hits = targets[top_k_indices].sum().item()
                        precision = hits / k
                        recall = hits / len(user_test_items) if len(user_test_items) > 0 else 0
                        hit_rate = 1.0 if hits > 0 else 0.0
                        
                        # NDCG
                        dcg = 0.0
                        for i, idx in enumerate(top_k_indices):
                            if targets[idx] == 1:
                                dcg += 1.0 / np.log2(i + 2)
                        
                        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(k, len(user_test_items))))
                        ndcg = dcg / idcg if idcg > 0 else 0.0
                        
                        all_metrics[f"ndcg@{k}"].append(ndcg)
                        all_metrics[f"precision@{k}"].append(precision)
                        all_metrics[f"recall@{k}"].append(recall)
                        all_metrics[f"hit_rate@{k}"].append(hit_rate)
                    
                    # MRR
                    sorted_indices = torch.argsort(scores, descending=True)
                    for i, idx in enumerate(sorted_indices):
                        if targets[idx] == 1:
                            mrr = 1.0 / (i + 1)
                            all_metrics["mrr"].append(mrr)
                            break
                    else:
                        all_metrics["mrr"].append(0.0)
            
            # Compute average metrics
            results = {}
            for metric_name, values in all_metrics.items():
                if values:
                    results[metric_name] = np.mean(values)
                else:
                    results[metric_name] = 0.0
            
            return results
