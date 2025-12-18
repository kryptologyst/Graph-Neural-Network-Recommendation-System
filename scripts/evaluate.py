"""Evaluation script for trained models."""

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import pandas as pd

from src.data.synthetic_dataset import SyntheticDataset
from src.models.lightgcn import LightGCN
from src.models.ngcf import NGCF
from src.eval.evaluator import RecommendationEvaluator
from src.utils.device import get_device, set_seed


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main evaluation function."""
    # Set random seed
    set_seed(cfg.seed)
    
    # Get device
    device = get_device(cfg.device)
    print(f"Using device: {device}")
    
    # Create dataset
    print("Loading dataset...")
    dataset = SyntheticDataset(
        num_users=cfg.data.num_users,
        num_items=cfg.data.num_items,
        num_interactions=cfg.data.num_interactions,
        train_ratio=cfg.data.train_ratio,
        val_ratio=cfg.data.val_ratio,
        test_ratio=cfg.data.test_ratio,
        negative_sampling_ratio=cfg.data.negative_sampling_ratio,
        seed=cfg.seed
    )
    
    # Get test data
    test_data = dataset.get_test_data()
    graph_data = dataset.get_graph_data()
    edge_index = graph_data.edge_index.to(device)
    
    print(f"Test interactions: {len(test_data)}")
    
    # Create model
    print("Loading model...")
    if cfg.model._target_.endswith('LightGCN'):
        model = LightGCN(
            num_users=dataset.num_users,
            num_items=dataset.num_items,
            embedding_dim=cfg.model.embedding_dim,
            num_layers=cfg.model.num_layers,
            dropout=cfg.model.dropout,
            use_bias=cfg.model.use_bias,
            normalize=cfg.model.normalize
        )
    elif cfg.model._target_.endswith('NGCF'):
        model = NGCF(
            num_users=dataset.num_users,
            num_items=dataset.num_items,
            embedding_dim=cfg.model.embedding_dim,
            num_layers=cfg.model.num_layers,
            dropout=cfg.model.dropout,
            use_bias=cfg.model.use_bias,
            normalize=cfg.model.normalize
        )
    else:
        raise ValueError(f"Unknown model: {cfg.model._target_}")
    
    # Load checkpoint
    checkpoint_path = cfg.get('checkpoint_path', 'checkpoints/best.pt')
    if torch.cuda.is_available():
        checkpoint = torch.load(checkpoint_path)
    else:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    
    print(f"Model loaded from {checkpoint_path}")
    print(f"Best validation loss: {checkpoint.get('best_val_loss', 'N/A')}")
    
    # Create evaluator
    evaluator = RecommendationEvaluator(top_k=cfg.eval.top_k)
    
    # Evaluate model
    print("Evaluating model...")
    results = evaluator.evaluate_batch(
        model=model,
        test_data=test_data,
        edge_index=edge_index,
        device=device
    )
    
    # Display results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    
    # Create results DataFrame
    results_df = pd.DataFrame([results])
    
    # Display metrics
    for metric_name, value in results.items():
        print(f"{metric_name:20s}: {value:.4f}")
    
    # Save results
    results_df.to_csv('evaluation_results.csv', index=False)
    print(f"\nResults saved to evaluation_results.csv")
    
    # Create summary
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"Model: {cfg.model._target_.split('.')[-1]}")
    print(f"Dataset: {cfg.data.num_users} users, {cfg.data.num_items} items")
    print(f"Test interactions: {len(test_data)}")
    print(f"Best NDCG@10: {results.get('ndcg@10', 0):.4f}")
    print(f"Best Recall@10: {results.get('recall@10', 0):.4f}")
    print(f"MRR: {results.get('mrr', 0):.4f}")


if __name__ == "__main__":
    main()
