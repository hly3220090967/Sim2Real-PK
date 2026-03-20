"""
Figure 4D: t-SNE and UMAP visualization of embeddings
Visualize population, merge, and highdim embeddings using t-SNE and UMAP

Usage:
    python plot/Figure4D_tsne_umap.py
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
import umap
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def plot_embedding_scatter(coords, auc_values, title, output_path, method_name="t-SNE"):
    """
    Plot 2D scatter plot with AUC0-∞ coloring
    
    Args:
        coords: (n_samples, 2) array of 2D coordinates
        auc_values: (n_samples,) array of AUC0-∞ values
        title: Plot title
        output_path: Output file path
        method_name: Name of the method (t-SNE or UMAP)
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create scatter plot with AUC coloring
    scatter = ax.scatter(
        coords[:, 0], 
        coords[:, 1],
        c=auc_values,
        cmap='RdYlBu_r',  # Red-Yellow-Blue reversed (high AUC = red, low AUC = blue)
        s=50,
        alpha=0.7,
        edgecolors='k',
        linewidths=0.5
    )
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('AUC0-∞', fontsize=12)
    
    # Labels and title
    ax.set_xlabel(f'{method_name}1', fontsize=12)
    ax.set_ylabel(f'{method_name}2', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    # Grid
    ax.grid(True, alpha=0.3)
    
    # Save
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved {method_name} plot to: {output_path}")


def main():
    # Configuration
    csv_files = [
        "plot/figure4/Figure4D_population_embed.csv",
        "plot/figure4/Figure4D_merge_embed.csv",
        "plot/figure4/Figure4D_highdim_embed.csv"
    ]
    
    file_names = ["population", "merge", "highdim"]
    output_dir = "plot/figure4"
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*60)
    print("t-SNE and UMAP Visualization of Embeddings")
    print("="*60)
    
    # Loop through each CSV file
    for csv_path, file_name in zip(csv_files, file_names):
        print(f"\n{'='*60}")
        print(f"Processing {file_name} embeddings...")
        print(f"{'='*60}")
        
        # Check if file exists
        if not os.path.exists(csv_path):
            print(f"  Warning: File not found: {csv_path}")
            continue
        
        # Read data
        df = pd.read_csv(csv_path)
        print(f"  Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")
        
        # Extract embedding matrix (exclude ID and AUC0_inf columns)
        dim_cols = [col for col in df.columns if col.startswith('Dim_')]
        embedding_mat = df[dim_cols].values
        auc_values = df['Cmin_ss'].values
        
        print(f"  Embedding dimensions: {len(dim_cols)}")
        print(f"  AUC0-∞ range: [{auc_values.min():.4f}, {auc_values.max():.4f}]")
        
        # ============================================================
        # t-SNE Analysis
        # ============================================================
        print(f"\n  --- Performing t-SNE ---")
        
        # t-SNE parameters
        perplexity = min(30, (len(embedding_mat) - 1) // 3)  # t-SNE requires perplexity < n_samples/3
        if perplexity < 5:
            perplexity = 5
        
        print(f"    Using perplexity: {perplexity}")
        
        tsne = TSNE(
            n_components=2,
            perplexity=perplexity,
            random_state=42,
            verbose=0
        )
        
        tsne_coords = tsne.fit_transform(embedding_mat)
        
        # Plot t-SNE
        tsne_title = f"{file_name.upper()} Embeddings - t-SNE"
        tsne_output_path = os.path.join(output_dir, f"Figure4D_{file_name}_tsne.png")
        plot_embedding_scatter(tsne_coords, auc_values, tsne_title, tsne_output_path, method_name="t-SNE")
        
        # Save t-SNE coordinates
        tsne_df = pd.DataFrame({
            'ID': df['ID'].values,
            'tSNE1': tsne_coords[:, 0],
            'tSNE2': tsne_coords[:, 1],
            'AUC0_inf': auc_values
        })
        tsne_coords_path = os.path.join(output_dir, f"Figure4D_{file_name}_tsne_coordinates.csv")
        tsne_df.to_csv(tsne_coords_path, index=False)
        print(f"  Saved t-SNE coordinates to: {tsne_coords_path}")
        
        # ============================================================
        # UMAP Analysis
        # ============================================================
        print(f"\n  --- Performing UMAP ---")
        
        # UMAP parameters
        n_neighbors = min(15, len(embedding_mat) - 1)  # UMAP requires n_neighbors < n_samples
        if n_neighbors < 2:
            n_neighbors = 2
        
        print(f"    Using n_neighbors: {n_neighbors}")
        
        umap_reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            n_components=2,
            min_dist=0.1,
            metric='euclidean',
            random_state=42,
            verbose=False
        )
        
        umap_coords = umap_reducer.fit_transform(embedding_mat)
        
        # Plot UMAP
        umap_title = f"{file_name.upper()} Embeddings - UMAP"
        umap_output_path = os.path.join(output_dir, f"Figure4D_{file_name}_umap.png")
        plot_embedding_scatter(umap_coords, auc_values, umap_title, umap_output_path, method_name="UMAP")
        
        # Save UMAP coordinates
        umap_df = pd.DataFrame({
            'ID': df['ID'].values,
            'UMAP1': umap_coords[:, 0],
            'UMAP2': umap_coords[:, 1],
            'AUC0_inf': auc_values
        })
        umap_coords_path = os.path.join(output_dir, f"Figure4D_{file_name}_umap_coordinates.csv")
        umap_df.to_csv(umap_coords_path, index=False)
        print(f"  Saved UMAP coordinates to: {umap_coords_path}")
        
        # ============================================================
        # Calculate Silhouette Coefficient for UMAP
        # ============================================================
        print(f"\n  --- Calculating Silhouette Coefficient for UMAP ---")
        
        # Create labels based on AUC thresholds
        # High AUC group: AUC > 400000
        # Low AUC group: AUC < 300000
        # Middle AUC group: 300000 <= AUC <= 400000
        high_auc_mask = auc_values > 236
        low_auc_mask = auc_values < 170
       
        n_high_auc = np.sum(high_auc_mask)
        n_low_auc = np.sum(low_auc_mask)
        
        print(f"    High AUC (>236) samples: {n_high_auc}")
        print(f"    Low AUC (<236) samples: {n_low_auc}")
        
        # Calculate silhouette coefficient for high AUC group
        # Method: Treat high AUC group as one cluster (label=1) and all others as another cluster (label=0)
        if n_high_auc >= 2:  # Need at least 2 samples for silhouette score
            # Create binary labels: 1 for high AUC, 0 for others
            labels_high = np.zeros(len(auc_values))
            labels_high[high_auc_mask] = 1
            
            # Calculate silhouette for high AUC group (using all data)
            silhouette_high = silhouette_score(umap_coords, labels_high)
            print(f"    Silhouette coefficient (High AUC >50000): {silhouette_high:.4f}")
        else:
            print(f"    Silhouette coefficient (High AUC >50000): Not enough samples (need >= 2)")
            silhouette_high = None
        
        # Calculate silhouette coefficient for low AUC group
        # Method: Treat low AUC group as one cluster (label=1) and all others as another cluster (label=0)
        if n_low_auc >= 2:  # Need at least 2 samples for silhouette score
            # Create binary labels: 1 for low AUC, 0 for others
            labels_low = np.zeros(len(auc_values))
            labels_low[low_auc_mask] = 1
            
            # Calculate silhouette for low AUC group (using all data)
            silhouette_low = silhouette_score(umap_coords, labels_low)
            print(f"    Silhouette coefficient (Low AUC <20000): {silhouette_low:.4f}")
        else:
            print(f"    Silhouette coefficient (Low AUC <20000): Not enough samples (need >= 2)")
            silhouette_low = None
        
        # Also calculate overall silhouette if we have both groups
        if n_high_auc >= 2 and n_low_auc >= 2:
            # Create three-class labels: 0=low AUC, 1=middle AUC, 2=high AUC
            labels_three = np.zeros(len(auc_values))
            labels_three[low_auc_mask] = 0
            labels_three[high_auc_mask] = 2
            # Middle group (20000 <= AUC <= 50000) gets label 1
            middle_mask = ~(high_auc_mask | low_auc_mask)
            labels_three[middle_mask] = 1
            
            # Only calculate if we have samples in all groups or at least 2 groups
            unique_labels = np.unique(labels_three)
            if len(unique_labels) >= 2:
                silhouette_overall = silhouette_score(umap_coords, labels_three)
                print(f"    Silhouette coefficient (Overall, 3 groups): {silhouette_overall:.4f}")
        
        # Save silhouette results to file
        silhouette_results = {
            'file_name': file_name,
            'n_samples': len(auc_values),
            'n_high_auc': int(n_high_auc),
            'n_low_auc': int(n_low_auc),
            'silhouette_high_auc': float(silhouette_high) if silhouette_high is not None else None,
            'silhouette_low_auc': float(silhouette_low) if silhouette_low is not None else None
        }
        
        silhouette_path = os.path.join(output_dir, f"Figure4D_{file_name}_umap_silhouette.csv")
        silhouette_df = pd.DataFrame([silhouette_results])
        silhouette_df.to_csv(silhouette_path, index=False)
        print(f"  Saved silhouette results to: {silhouette_path}")
    
    print("\n" + "="*60)
    print("All visualizations completed!")
    print("="*60)


if __name__ == '__main__':
    main()
