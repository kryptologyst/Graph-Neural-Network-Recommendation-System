"""Training module for recommendation models."""

import os
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import wandb

from src.utils.device import get_device
from src.utils.metrics import compute_bpr_loss, RecommendationMetrics


class Trainer:
    """Trainer class for recommendation models."""
    
    def __init__(self,
                 model: nn.Module,
                 train_data: tuple[torch.Tensor, torch.Tensor],
                 val_data: torch.Tensor,
                 edge_index: torch.Tensor,
                 config: Dict[str, Any],
                 device: Optional[torch.device] = None):
        """Initialize trainer.
        
        Args:
            model: Model to train
            train_data: Training data (positives, negatives)
            val_data: Validation data
            edge_index: Graph edge index
            config: Training configuration
            device: Device to use
        """
        self.model = model
        self.train_positives, self.train_negatives = train_data
        self.val_data = val_data
        self.edge_index = edge_index.to(device or get_device())
        self.config = config
        self.device = device or get_device()
        
        # Move model to device
        self.model.to(self.device)
        
        # Initialize optimizer
        self.optimizer = self._get_optimizer()
        
        # Initialize scheduler
        self.scheduler = self._get_scheduler()
        
        # Initialize metrics
        self.metrics = RecommendationMetrics(top_k=config.get('top_k', [5, 10, 20]))
        
        # Training state
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.epoch = 0
        
        # Create data loaders
        self.train_loader = self._create_train_loader()
        
    def _get_optimizer(self) -> optim.Optimizer:
        """Get optimizer."""
        optimizer_name = self.config.get('optimizer', 'adam').lower()
        
        if optimizer_name == 'adam':
            return optim.Adam(
                self.model.parameters(),
                lr=self.config.get('learning_rate', 0.001),
                weight_decay=self.config.get('weight_decay', 1e-4)
            )
        elif optimizer_name == 'sgd':
            return optim.SGD(
                self.model.parameters(),
                lr=self.config.get('learning_rate', 0.001),
                weight_decay=self.config.get('weight_decay', 1e-4),
                momentum=0.9
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    def _get_scheduler(self) -> Optional[optim.lr_scheduler._LRScheduler]:
        """Get learning rate scheduler."""
        scheduler_name = self.config.get('scheduler', 'cosine').lower()
        
        if scheduler_name == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.get('num_epochs', 100)
            )
        elif scheduler_name == 'step':
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=30,
                gamma=0.1
            )
        else:
            return None
    
    def _create_train_loader(self) -> DataLoader:
        """Create training data loader."""
        # Create dataset with user-item pairs and labels
        users_pos = self.train_positives[:, 0]
        items_pos = self.train_positives[:, 1]
        users_neg = self.train_negatives[:, 0]
        items_neg = self.train_negatives[:, 1]
        
        # Combine positive and negative samples
        users = torch.cat([users_pos, users_neg])
        items = torch.cat([items_pos, items_neg])
        labels = torch.cat([torch.ones(len(users_pos)), torch.zeros(len(users_neg))])
        
        dataset = TensorDataset(users, items, labels)
        
        return DataLoader(
            dataset,
            batch_size=self.config.get('batch_size', 1024),
            shuffle=True,
            num_workers=0  # Set to 0 for compatibility
        )
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.epoch}")
        
        for users, items, labels in progress_bar:
            users = users.to(self.device)
            items = items.to(self.device)
            labels = labels.to(self.device)
            
            # Use the stored edge_index
            edge_index = self.edge_index
            
            # Forward pass
            user_embeddings, item_embeddings = self.model(edge_index)
            
            # Compute BPR loss
            pos_mask = labels == 1
            neg_mask = labels == 0
            
            if pos_mask.sum() > 0 and neg_mask.sum() > 0:
                pos_users = users[pos_mask]
                pos_items = items[pos_mask]
                neg_users = users[neg_mask]
                neg_items = items[neg_mask]
                
                loss = compute_bpr_loss(
                    user_embeddings[pos_users],
                    item_embeddings,
                    pos_items,
                    neg_items
                )
            else:
                # Fallback to MSE loss
                user_emb = user_embeddings[users]
                item_emb = item_embeddings[items]
                scores = torch.sum(user_emb * item_emb, dim=1)
                loss = nn.functional.binary_cross_entropy_with_logits(scores, labels)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / num_batches
        
        # Update learning rate
        if self.scheduler is not None:
            self.scheduler.step()
        
        return {'train_loss': avg_loss}
    
    def validate(self) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        
        with torch.no_grad():
            # Use the stored edge_index
            edge_index = self.edge_index
            
            # Get embeddings
            user_embeddings, item_embeddings = self.model(edge_index)
            
            # Compute validation loss (simplified)
            val_users = self.val_data[:, 0].to(self.device)
            val_items = self.val_data[:, 1].to(self.device)
            
            user_emb = user_embeddings[val_users]
            item_emb = item_embeddings[val_items]
            scores = torch.sum(user_emb * item_emb, dim=1)
            
            # Use a simple loss for validation
            val_loss = -torch.log(torch.sigmoid(scores)).mean().item()
        
        return {'val_loss': val_loss}
    
    def train(self) -> Dict[str, Any]:
        """Train the model."""
        print(f"Starting training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
        
        train_history = []
        val_history = []
        
        for epoch in range(self.config.get('num_epochs', 100)):
            self.epoch = epoch
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            if epoch % self.config.get('eval_every', 5) == 0:
                val_metrics = self.validate()
                val_history.append(val_metrics)
                
                # Check for improvement
                if val_metrics['val_loss'] < self.best_val_loss:
                    self.best_val_loss = val_metrics['val_loss']
                    self.patience_counter = 0
                    self.save_checkpoint('best')
                else:
                    self.patience_counter += 1
                
                print(f"Epoch {epoch}: Train Loss: {train_metrics['train_loss']:.4f}, "
                      f"Val Loss: {val_metrics['val_loss']:.4f}")
                
                # Early stopping
                if self.patience_counter >= self.config.get('early_stopping_patience', 10):
                    print(f"Early stopping at epoch {epoch}")
                    break
            else:
                print(f"Epoch {epoch}: Train Loss: {train_metrics['train_loss']:.4f}")
            
            train_history.append(train_metrics)
            
            # Save checkpoint
            if epoch % self.config.get('save_every', 10) == 0:
                self.save_checkpoint(f'epoch_{epoch}')
        
        return {
            'train_history': train_history,
            'val_history': val_history,
            'best_val_loss': self.best_val_loss
        }
    
    def save_checkpoint(self, name: str) -> None:
        """Save model checkpoint."""
        checkpoint_dir = self.config.get('checkpoint_dir', 'checkpoints')
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epoch': self.epoch,
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        torch.save(checkpoint, os.path.join(checkpoint_dir, f'{name}.pt'))
    
    def load_checkpoint(self, path: str) -> None:
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
