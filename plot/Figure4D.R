# ============================================================
# Figure 4D: PCA and Heatmap visualization of embeddings
# Loop through population and highdim embeddings
# ============================================================

# Load necessary packages
library(ggplot2)
library(dplyr)
library(pheatmap)
library(RColorBrewer)

# ============================================================
# 1. Define file paths and output directory
# ============================================================
csv_files <- c(
  "plot/figure4/Figure4D_population_embed.csv",
  "plot/figure4/Figure4D_merge_embed.csv",
  "plot/figure4/Figure4D_highdim_embed.csv"
)

file_names <- c("population", "merge", "highdim")
out_dir <- "plot/figure4"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# ============================================================
# 2. Loop through each CSV file
# ============================================================
for (i in seq_along(csv_files)) {
  csv_path <- csv_files[i]
  file_name <- file_names[i]
  
  cat("\n", strrep("=", 60), "\n")
  cat(sprintf("Processing %s embeddings...\n", file_name))
  cat(strrep("=", 60), "\n")
  
  # Read data
  df <- read.csv(csv_path)
  cat(sprintf("Loaded data: %d rows, %d columns\n", nrow(df), ncol(df)))
  
  # Sort by AUC0_inf
  df_sorted <- df %>% arrange(Cmin_ss)
  
  # Extract embedding matrix (exclude ID and AUC0_inf columns)
  dim_cols <- grep("^Dim_", colnames(df_sorted), value = TRUE)
  embedding_mat <- as.matrix(df_sorted[, dim_cols])
  rownames(embedding_mat) <- df_sorted$ID
  auc_values <- df_sorted$Cmin_ss
  
  cat(sprintf("Embedding dimensions: %d\n", ncol(embedding_mat)))
  cat(sprintf("AUC0-∞ range: [%.2f, %.2f]\n", min(auc_values), max(auc_values)))
  
  # ============================================================
  # 3. PCA Analysis
  # ============================================================
  cat("\n--- Performing PCA ---\n")
  pca_result <- prcomp(embedding_mat, center = TRUE, scale. = TRUE)
  
  # Extract first two principal components
  pca_df <- data.frame(
    PC1 = pca_result$x[, 1],
    PC2 = pca_result$x[, 2],
    AUC0_inf = auc_values,
    ID = df_sorted$ID
  )
  
  # Calculate variance explained
  var_explained <- summary(pca_result)$importance[2, 1:2] * 100
  cat(sprintf("PC1 variance explained: %.2f%%\n", var_explained[1]))
  cat(sprintf("PC2 variance explained: %.2f%%\n", var_explained[2]))
  
  # Plot PCA
  p_pca <- ggplot(pca_df, aes(x = PC1, y = PC2, color = AUC0_inf)) +
    geom_point(size = 2, alpha = 0.7) +
    scale_color_gradient2(
      low = "#4DBBD5",
      mid = "white",
      high = "#E64B35",
      midpoint = median(auc_values),
      name = "AUC0-∞"
    ) +
    labs(
      title = sprintf("%s Embeddings - PCA", toupper(file_name)),
      x = sprintf("PC1 (%.2f%% variance)", var_explained[1]),
      y = sprintf("PC2 (%.2f%% variance)", var_explained[2])
    ) +
    theme_minimal() +
    theme(
      plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
      axis.title = element_text(size = 12),
      legend.position = "right"
    )
  
  # Save PCA plot
  pca_output_path <- file.path(out_dir, sprintf("Figure4D_%s_PCA.png", file_name))
  ggsave(
    pca_output_path,
    plot = p_pca,
    width = 10,
    height = 8,
    dpi = 300
  )
  cat(sprintf("Saved PCA plot to: %s\n", pca_output_path))
  
  # ============================================================
  # 4. Heatmap (Clustered Heatmap)
  # ============================================================
  cat("\n--- Creating Heatmap ---\n")
  
  # Prepare annotation row (must match matrix row order)
  annotation_row <- data.frame(
    Exposure_AUC = auc_values
  )
  rownames(annotation_row) <- rownames(embedding_mat)
  
  # Annotation colors: blue -> white -> red
  ann_colors <- list(
    Exposure_AUC = colorRampPalette(c("#4DBBD5", "white", "#E64B35"))(100)
  )
  
  # Create heatmap
  p_heatmap <- pheatmap(
    embedding_mat, 
    
    # Core settings
    cluster_rows = FALSE,   # Don't cluster rows - already sorted by AUC
    cluster_cols = TRUE,    # Cluster columns to group similar features
    
    # Visual optimization
    scale = "column",       # Column normalization
    show_rownames = FALSE,  # Don't show ID labels
    show_colnames = FALSE,  # Don't show dimension labels
    
    # Colors and annotations
    annotation_row = annotation_row,
    annotation_colors = ann_colors,
    color = colorRampPalette(c("navy", "white", "firebrick3"))(100),
    
    # Title and layout
    main = sprintf("%s Embeddings Sorted by AUC0-∞ (Gradient Analysis)", toupper(file_name)),
    border_color = NA
  )
  
  # Save heatmap
  heatmap_output_path <- file.path(out_dir, sprintf("Figure4D_%s_heatmap.png", file_name))
  # pheatmap uses grid graphics, so we need to save it differently
  png(
    heatmap_output_path,
    width = 18,
    height = 15,
    units = "in",
    res = 300
  )
  print(p_heatmap)
  dev.off()
  cat(sprintf("Saved heatmap to: %s\n", heatmap_output_path))
  
  # ============================================================
  # 5. Save PCA coordinates for further analysis
  # ============================================================
  pca_output_csv <- file.path(out_dir, sprintf("Figure4D_%s_PCA_coordinates.csv", file_name))
  write.csv(pca_df, pca_output_csv, row.names = FALSE)
  cat(sprintf("Saved PCA coordinates to: %s\n", pca_output_csv))
}

cat("\n", strrep("=", 60), "\n")
cat("All visualizations completed!\n")
cat(strrep("=", 60), "\n")
