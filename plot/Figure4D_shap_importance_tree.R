# ============================================================
# Figure 4D: SHAP Feature Importance (Tree Model)
# Read feature_importance_tree.csv and draw horizontal bar plot
# ============================================================

# Load necessary packages
library(ggplot2)
library(dplyr)

# ============================================================
# 1. Read data
# ============================================================

input_path <- "plot/figure4/feature_importance_tree.csv"
out_dir <- "plot/figure4"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

cat("\n", strrep("=", 60), "\n")
cat("Drawing SHAP feature importance (tree model)...\n")
cat(strrep("=", 60), "\n")

df <- read.csv(input_path)
cat(sprintf("Loaded data: %d rows, %d columns\n", nrow(df), ncol(df)))

# Expect columns: feature, importance
if (!all(c("feature", "importance") %in% colnames(df))) {
  stop("Input CSV must contain 'feature' and 'importance' columns.")
}

# Sort by importance (descending)
df_sorted <- df %>%
  arrange(desc(importance))

# Optionally keep top N features
top_n <- min(20, nrow(df_sorted))
df_top <- df_sorted %>%
  slice(1:top_n)

cat(sprintf("Plotting top %d features\n", top_n))

# Reorder factor levels so that bars are ordered from low to high vertically
df_top$feature <- factor(df_top$feature, levels = rev(df_top$feature))

# ============================================================
# 2. Draw bar plot (horizontal)
# ============================================================

p <- ggplot(df_top, aes(x = importance, y = feature)) +
  geom_col(fill = "#FF0051") +  # consistent with Python version
  labs(
    x = "Mean SHAP value (absolute)",
    y = NULL
  ) +
  theme_classic() +
  theme(
    axis.text.x = element_text(angle = 0, hjust = 0.5, color = "black", size = 12),
    axis.text.y = element_text(color = "black", size = 12),
    axis.title = element_text(color = "black", size = 12),
    panel.border = element_rect(linetype = "solid", linewidth = 1, fill = NA),
    axis.line.y = element_line(linetype = "solid", linewidth = 0),
    axis.line.x = element_line(linetype = "solid", linewidth = 0),
    plot.margin = margin(0.3, 0.5, 0.3, 0.3, unit = "cm")
  )
output_path <- file.path(out_dir, "Figure4D_shap_importance_tree.png")
ggsave(
  filename = output_path,
  plot = p,
  width = 5.81,
  height = 8.19,
  dpi = 300
)

cat(sprintf("Saved SHAP feature importance plot to: %s\n", output_path))
cat(strrep("=", 60), "\n")

