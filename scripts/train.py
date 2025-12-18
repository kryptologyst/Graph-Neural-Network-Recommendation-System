"""Main training script for recommendation models."""

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import wandb

from src.data.synthetic_dataset import SyntheticDataset
from src.models.lightgcn import LightGCN
from src.models.ngcf import NGCF
from src.train.trainer import Trainer
from src.utils.device import get_device, set_seed


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main training function."""
    # Set random seed
    set_seed(cfg.seed)
    
    # Initialize wandb if enabled
    if cfg.use_wandb:
        wandb.init(
            project=cfg.wandb_project,
            name=cfg.experiment_name,
            config=OmegaConf.to_container(cfg, resolve=True)
        )
    
    # Get device
    device = get_device(cfg.device)
    print(f"Using device: {device}")
    
    # Create dataset
    print("Creating dataset...")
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
    
    # Save dataset
    dataset.save_to_csv(cfg.data_dir)
    
    # Get training data
    train_positives, train_negatives = dataset.get_train_data()
    val_data = dataset.get_val_data()
    test_data = dataset.get_test_data()
    
    # Get graph data
    graph_data = dataset.get_graph_data()
    edge_index = graph_data.edge_index
    
    print(f"Dataset created:")
    print(f"  Users: {dataset.num_users}")
    print(f"  Items: {dataset.num_items}")
    print(f"  Train interactions: {len(train_positives)}")
    print(f"  Train negatives: {len(train_negatives)}")
    print(f"  Val interactions: {len(val_data)}")
    print(f"  Test interactions: {len(test_data)}")
    
    # Create model
    print("Creating model...")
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
    
    print(f"Model created with {sum(p.numel() for p in model.parameters() if p.requires_grad):,} parameters")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_data=(train_positives, train_negatives),
        val_data=val_data,
        edge_index=edge_index,
        config=cfg.train,
        device=device
    )
    
    # Train model
    print("Starting training...")
    results = trainer.train()
    
    print("Training completed!")
    print(f"Best validation loss: {results['best_val_loss']:.4f}")
    
    # Save final model
    trainer.save_checkpoint('final')
    
    # Close wandb
    if cfg.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
