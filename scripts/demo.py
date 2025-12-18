"""Simple demo script for recommendation system."""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

from src.data.synthetic_dataset import SyntheticDataset
from src.models.lightgcn import LightGCN
from src.models.ngcf import NGCF
from src.utils.device import get_device, set_seed


def create_and_train_model(dataset, model_type="lightgcn", epochs=50):
    """Create and train a model."""
    print(f"Creating {model_type} model...")
    
    if model_type == "lightgcn":
        model = LightGCN(
            num_users=dataset.num_users,
            num_items=dataset.num_items,
            embedding_dim=32,
            num_layers=2,
            dropout=0.1
        )
    elif model_type == "ngcf":
        model = NGCF(
            num_users=dataset.num_users,
            num_items=dataset.num_items,
            embedding_dim=32,
            num_layers=2,
            dropout=0.1
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Get training data
    train_positives, train_negatives = dataset.get_train_data()
    graph_data = dataset.get_graph_data()
    edge_index = graph_data.edge_index
    
    # Simple training loop
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    
    print(f"Training {model_type} for {epochs} epochs...")
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        # Forward pass
        user_embeddings, item_embeddings = model(edge_index)
        
        # Simple loss: encourage positive interactions to have higher scores
        pos_users = train_positives[:, 0]
        pos_items = train_positives[:, 1]
        
        user_emb = user_embeddings[pos_users]
        item_emb = item_embeddings[pos_items]
        pos_scores = torch.sum(user_emb * item_emb, dim=1)
        
        # Negative sampling
        neg_users = train_negatives[:, 0]
        neg_items = train_negatives[:, 1]
        
        user_emb_neg = user_embeddings[neg_users]
        item_emb_neg = item_embeddings[neg_items]
        neg_scores = torch.sum(user_emb_neg * item_emb_neg, dim=1)
        
        # BPR loss
        loss = -torch.log(torch.sigmoid(pos_scores - neg_scores)).mean()
        
        loss.backward()
        optimizer.step()
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
    
    return model


def get_recommendations(model, dataset, user_id, top_k=5):
    """Get recommendations for a user."""
    model.eval()
    
    with torch.no_grad():
        user_embeddings, item_embeddings = model(dataset.get_graph_data().edge_index)
        
        # Get user embedding
        user_emb = user_embeddings[user_id]
        
        # Compute scores for all items
        scores = torch.matmul(user_emb, item_embeddings.t())
        
        # Get top-k items
        top_scores, top_items = torch.topk(scores, top_k)
        
        return top_items.numpy(), top_scores.numpy()


def visualize_interactions(dataset):
    """Visualize user-item interactions."""
    interactions = dataset.interactions
    
    # Create interaction matrix
    interaction_matrix = np.zeros((dataset.num_users, dataset.num_items))
    for user_id, item_id in interactions:
        interaction_matrix[user_id, item_id] = 1
    
    # Plot heatmap
    plt.figure(figsize=(12, 8))
    sns.heatmap(interaction_matrix, cmap='Blues', cbar=True)
    plt.title('User-Item Interaction Matrix')
    plt.xlabel('Items')
    plt.ylabel('Users')
    plt.tight_layout()
    plt.savefig('assets/interaction_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()


def visualize_embeddings(model, dataset):
    """Visualize user and item embeddings."""
    model.eval()
    
    with torch.no_grad():
        user_embeddings, item_embeddings = model(dataset.get_graph_data().edge_index)
        
        # Reduce dimensionality using PCA
        all_embeddings = torch.cat([user_embeddings, item_embeddings], dim=0)
        embeddings_2d = PCA(n_components=2).fit_transform(all_embeddings.cpu().numpy())
        
        # Create plot
        plt.figure(figsize=(12, 8))
        
        # Plot users
        user_emb_2d = embeddings_2d[:dataset.num_users]
        plt.scatter(user_emb_2d[:, 0], user_emb_2d[:, 1], 
                   c='blue', alpha=0.6, label='Users', s=50)
        
        # Plot items
        item_emb_2d = embeddings_2d[dataset.num_users:]
        plt.scatter(item_emb_2d[:, 0], item_emb_2d[:, 1], 
                   c='red', alpha=0.6, label='Items', s=50)
        
        plt.title('User and Item Embeddings (2D PCA)')
        plt.xlabel('PC1')
        plt.ylabel('PC2')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('assets/embeddings_2d.png', dpi=300, bbox_inches='tight')
        plt.show()


def main():
    """Main demo function."""
    print("="*60)
    print("Graph Neural Network Recommendation System Demo")
    print("="*60)
    
    # Set random seed
    set_seed(42)
    
    # Create dataset
    print("Creating synthetic dataset...")
    dataset = SyntheticDataset(
        num_users=100,
        num_items=100,
        num_interactions=1000,
        seed=42
    )
    
    print(f"Dataset created:")
    print(f"  Users: {dataset.num_users}")
    print(f"  Items: {dataset.num_items}")
    print(f"  Interactions: {len(dataset.interactions)}")
    print(f"  Sparsity: {1 - len(dataset.interactions) / (dataset.num_users * dataset.num_items):.3f}")
    
    # Visualize interactions
    print("\nVisualizing user-item interactions...")
    visualize_interactions(dataset)
    
    # Train LightGCN model
    print("\nTraining LightGCN model...")
    lightgcn_model = create_and_train_model(dataset, "lightgcn", epochs=50)
    
    # Train NGCF model
    print("\nTraining NGCF model...")
    ngcf_model = create_and_train_model(dataset, "ngcf", epochs=50)
    
    # Compare recommendations
    print("\nComparing recommendations...")
    user_id = 0
    
    # Get user's actual interactions
    user_interactions = dataset.interactions[dataset.interactions[:, 0] == user_id]
    print(f"User {user_id} has interacted with items: {user_interactions[:, 1]}")
    
    # Get recommendations from both models
    lightgcn_recs, lightgcn_scores = get_recommendations(lightgcn_model, dataset, user_id, top_k=5)
    ngcf_recs, ngcf_scores = get_recommendations(ngcf_model, dataset, user_id, top_k=5)
    
    print(f"\nLightGCN recommendations for User {user_id}:")
    for i, (item, score) in enumerate(zip(lightgcn_recs, lightgcn_scores)):
        print(f"  {i+1}. Item {item} (score: {score:.3f})")
    
    print(f"\nNGCF recommendations for User {user_id}:")
    for i, (item, score) in enumerate(zip(ngcf_recs, ngcf_scores)):
        print(f"  {i+1}. Item {item} (score: {score:.3f})")
    
    # Visualize embeddings
    print("\nVisualizing LightGCN embeddings...")
    visualize_embeddings(lightgcn_model, dataset)
    
    print("\nVisualizing NGCF embeddings...")
    visualize_embeddings(ngcf_model, dataset)
    
    # Model comparison
    print("\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)
    
    lightgcn_params = sum(p.numel() for p in lightgcn_model.parameters() if p.requires_grad)
    ngcf_params = sum(p.numel() for p in ngcf_model.parameters() if p.requires_grad)
    
    print(f"LightGCN parameters: {lightgcn_params:,}")
    print(f"NGCF parameters: {ngcf_params:,}")
    
    # Test on multiple users
    print("\nTesting recommendations on multiple users...")
    test_users = [0, 1, 2, 3, 4]
    
    for user_id in test_users:
        user_interactions = dataset.interactions[dataset.interactions[:, 0] == user_id]
        lightgcn_recs, _ = get_recommendations(lightgcn_model, dataset, user_id, top_k=3)
        ngcf_recs, _ = get_recommendations(ngcf_model, dataset, user_id, top_k=3)
        
        print(f"User {user_id}:")
        print(f"  Actual items: {user_interactions[:, 1] if len(user_interactions) > 0 else 'None'}")
        print(f"  LightGCN recs: {lightgcn_recs}")
        print(f"  NGCF recs: {ngcf_recs}")
        print()
    
    print("Demo completed! Check the 'assets' folder for saved visualizations.")


if __name__ == "__main__":
    main()
