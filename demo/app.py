"""Streamlit demo for recommendation system."""

import streamlit as st
import torch
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.data.synthetic_dataset import SyntheticDataset
from src.models.lightgcn import LightGCN
from src.models.ngcf import NGCF
from src.utils.device import get_device


def load_model_and_data():
    """Load model and data."""
    # Create dataset
    dataset = SyntheticDataset(
        num_users=100,
        num_items=100,
        num_interactions=1000,
        seed=42
    )
    
    # Create model (simplified for demo)
    model = LightGCN(
        num_users=dataset.num_users,
        num_items=dataset.num_items,
        embedding_dim=32,
        num_layers=2
    )
    
    # Get graph data
    graph_data = dataset.get_graph_data()
    
    return dataset, model, graph_data


def get_recommendations(model, dataset, user_id, top_k=10):
    """Get recommendations for a user."""
    model.eval()
    
    with torch.no_grad():
        # Get embeddings
        user_embeddings, item_embeddings = model(dataset.get_graph_data().edge_index)
        
        # Get user embedding
        user_emb = user_embeddings[user_id]
        
        # Compute scores for all items
        scores = torch.matmul(user_emb, item_embeddings.t())
        
        # Get top-k items
        top_scores, top_items = torch.topk(scores, top_k)
        
        return top_items.numpy(), top_scores.numpy()


def visualize_user_item_interactions(dataset):
    """Visualize user-item interactions."""
    interactions = dataset.interactions
    
    # Create interaction matrix
    interaction_matrix = np.zeros((dataset.num_users, dataset.num_items))
    for user_id, item_id in interactions:
        interaction_matrix[user_id, item_id] = 1
    
    # Create heatmap
    fig = px.imshow(
        interaction_matrix,
        labels=dict(x="Items", y="Users", color="Interaction"),
        title="User-Item Interaction Matrix",
        color_continuous_scale="Blues"
    )
    
    return fig


def visualize_embeddings(model, dataset):
    """Visualize user and item embeddings."""
    model.eval()
    
    with torch.no_grad():
        user_embeddings, item_embeddings = model(dataset.get_graph_data().edge_index)
        
        # Reduce dimensionality using PCA
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2)
        
        # Combine user and item embeddings
        all_embeddings = torch.cat([user_embeddings, item_embeddings], dim=0)
        embeddings_2d = pca.fit_transform(all_embeddings.cpu().numpy())
        
        # Create DataFrame
        df = pd.DataFrame({
            'x': embeddings_2d[:, 0],
            'y': embeddings_2d[:, 1],
            'type': ['User'] * dataset.num_users + ['Item'] * dataset.num_items,
            'id': list(range(dataset.num_users)) + list(range(dataset.num_items))
        })
        
        # Create scatter plot
        fig = px.scatter(
            df,
            x='x',
            y='y',
            color='type',
            hover_data=['id'],
            title="User and Item Embeddings (2D PCA)",
            labels={'x': 'PC1', 'y': 'PC2'}
        )
        
        return fig


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="GNN Recommendation System",
        page_icon="🔗",
        layout="wide"
    )
    
    st.title("🔗 Graph Neural Network Recommendation System")
    st.markdown("Explore user-item interactions and get personalized recommendations using LightGCN")
    
    # Load data and model
    with st.spinner("Loading model and data..."):
        dataset, model, graph_data = load_model_and_data()
    
    # Sidebar
    st.sidebar.header("Controls")
    
    # User selection
    user_id = st.sidebar.selectbox(
        "Select User",
        options=list(range(dataset.num_users)),
        format_func=lambda x: f"User {x}"
    )
    
    # Number of recommendations
    top_k = st.sidebar.slider("Number of Recommendations", 5, 20, 10)
    
    # Model type
    model_type = st.sidebar.selectbox("Model Type", ["LightGCN", "NGCF"])
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("User-Item Interactions")
        
        # Show user's interactions
        user_interactions = dataset.interactions[dataset.interactions[:, 0] == user_id]
        
        if len(user_interactions) > 0:
            st.write(f"User {user_id} has interacted with {len(user_interactions)} items:")
            items = user_interactions[:, 1]
            st.write(f"Items: {', '.join(map(str, items))}")
        else:
            st.write(f"User {user_id} has no interactions")
        
        # Visualization
        fig = visualize_user_item_interactions(dataset)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Recommendations")
        
        # Get recommendations
        recommendations, scores = get_recommendations(model, dataset, user_id, top_k)
        
        # Display recommendations
        st.write(f"Top {top_k} recommendations for User {user_id}:")
        
        for i, (item_id, score) in enumerate(zip(recommendations, scores)):
            st.write(f"{i+1}. Item {item_id} (score: {score:.3f})")
        
        # Recommendations chart
        fig = go.Figure(data=[
            go.Bar(
                x=[f"Item {item_id}" for item_id in recommendations],
                y=scores,
                marker_color='lightblue'
            )
        ])
        
        fig.update_layout(
            title=f"Recommendation Scores for User {user_id}",
            xaxis_title="Items",
            yaxis_title="Score"
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Embeddings visualization
    st.subheader("Embedding Visualization")
    
    with st.spinner("Computing embeddings..."):
        fig = visualize_embeddings(model, dataset)
        st.plotly_chart(fig, use_container_width=True)
    
    # Dataset statistics
    st.subheader("Dataset Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Users", dataset.num_users)
    
    with col2:
        st.metric("Items", dataset.num_items)
    
    with col3:
        st.metric("Interactions", len(dataset.interactions))
    
    with col4:
        sparsity = 1 - len(dataset.interactions) / (dataset.num_users * dataset.num_items)
        st.metric("Sparsity", f"{sparsity:.3f}")
    
    # Model information
    st.subheader("Model Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Model Architecture:**")
        st.write(f"- Type: {model_type}")
        st.write(f"- Embedding Dimension: 32")
        st.write(f"- Number of Layers: 2")
        st.write(f"- Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    with col2:
        st.write("**Training Configuration:**")
        st.write("- Loss: BPR (Bayesian Personalized Ranking)")
        st.write("- Optimizer: Adam")
        st.write("- Learning Rate: 0.001")
        st.write("- Batch Size: 1024")


if __name__ == "__main__":
    main()
