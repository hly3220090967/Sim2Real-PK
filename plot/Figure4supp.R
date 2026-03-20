# ============================================================
# Figure 4supp: Correlation heatmap of population features
# Data source:
#   log/finetune/RNN-residue-model_size=M-log_id=0126_highdim_heatmap_test/result/mode=valid_epoch=0.csv
# Population features defined in data/data_utils.py (population_columns)
# ============================================================

library(ggplot2)
library(dplyr)
library(pheatmap)
library(RColorBrewer)

# ------------------------------------------------------------
# 1. Paths and population feature names (match data_utils.py)
# ------------------------------------------------------------

result_csv <- "log/finetune/RNN-residue-model_size=M-log_id=0126_highdim_heatmap_test/result/mode=valid_epoch=0.csv"
# result_csv <- "log/finetune/RNN-residue-model_size=M-log_id=0129_rollout_test_dara_pop_simulation/result/mode=valid_epoch=0.csv"
out_dir <- "plot/figure4"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

population_cols <- c(
  "WEIGHT","SEX","TPMM","ALB",
  "HEIGHT","AGE","ASIAN","BLACK","WHITE",
  "ALT","ALP","AST","LDH","BILI","CREAT","URATE_S","BUN",
  "CA","CL","K","SODIUM","MG","PHOS","BICARB",
  "NEUT","MONO","HGB","PLAT","LYM","WBC",
  "DIABP","SYSBP","TEMP","PULSE",
  "IGG","IGA","IGM","IGD","IGE",
  "MCPROT_S","MPROTS_S","PROT","MPROTSPT_S","PROT_U",
  "PLSCECE_BMA","KLCFR_S","LLCFR_S","KLCLLCFR_S",
  "CFZDEX","KRD"
)

cat("\n", strrep("=", 60), "\n")
cat("Figure 4supp: Population feature correlation heatmap\n")
cat(strrep("=", 60), "\n")

# ------------------------------------------------------------
# 2. Read data and subset population rows
# ------------------------------------------------------------

df <- read.csv(result_csv)
cat(sprintf("Loaded data: %d rows, %d columns\n", nrow(df), ncol(df)))

# Keep only time == 0 rows so each ID appears once (baseline population features)
if ("time" %in% colnames(df)) {
  df_base <- df %>% filter(time == 0)
  cat(sprintf("Filtered to time == 0: %d rows\n", nrow(df_base)))
} else {
  df_base <- df
}

# Ensure all population columns exist
missing_cols <- setdiff(population_cols, colnames(df_base))
if (length(missing_cols) > 0) {
  warning(sprintf("Missing population columns in CSV: %s", paste(missing_cols, collapse = ", ")))
  population_cols_use <- setdiff(population_cols, missing_cols)
} else {
  population_cols_use <- population_cols
}

cat(sprintf("Using %d population features for correlation\n", length(population_cols_use)))

pop_mat <- as.matrix(df_base[, population_cols_use])
rownames(pop_mat) <- if ("ID" %in% colnames(df_base)) as.character(df_base$ID) else NULL

# ------------------------------------------------------------
# 3. Compute correlation matrix
# ------------------------------------------------------------

cor_mat <- cor(pop_mat, use = "pairwise.complete.obs", method = "pearson")

# Full matrix: rows and columns are variable names, values are correlation coefficients
cor_table_path <- file.path(out_dir, "Figure4supp_correlation_matrix.csv")
write.csv(cor_mat, file = cor_table_path, row.names = TRUE)
cat(sprintf("Saved correlation matrix (wide) to: %s\n", cor_table_path))
cat("Correlation matrix computed\n")

# ------------------------------------------------------------
# 4. Map variable names to professional labels
#    using data/dara/poppk_data/variable_explain.csv
# ------------------------------------------------------------

var_explain_path <- "data/dara/poppk_data/variable_explain.csv"
if (file.exists(var_explain_path)) {
  var_explain <- read.csv(var_explain_path)
  if (all(c("NAME", "Explanation") %in% colnames(var_explain))) {
    name_to_label <- setNames(as.character(var_explain$Explanation), var_explain$NAME)
    # Map column names to professional labels; fall back to original name if missing
    pretty_labels <- sapply(
      colnames(cor_mat),
      function(nm) if (!is.na(name_to_label[nm])) name_to_label[nm] else nm
    )
    rownames(cor_mat) <- pretty_labels
    colnames(cor_mat) <- pretty_labels
    cat("Mapped variable names to professional labels from variable_explain.csv\n")
  } else {
    warning("variable_explain.csv does not contain expected columns 'NAME' and 'Explanation'. Using raw names.")
  }
} else {
  warning(sprintf("variable_explain.csv not found at: %s. Using raw variable names.", var_explain_path))
}

# ------------------------------------------------------------
# 4b. Export correlation matrix to table (CSV)
# ------------------------------------------------------------


# Long format: Var1, Var2, Correlation (for downstream analysis or plotting)
cor_long <- data.frame(
  Var1 = rep(rownames(cor_mat), each = ncol(cor_mat)),
  Var2 = rep(colnames(cor_mat), times = nrow(cor_mat)),
  Correlation = as.vector(cor_mat)
)
cor_long <- cor_long[cor_long$Var1 != cor_long$Var2, ]  # drop diagonal (self-correlation)
cor_long_path <- file.path(out_dir, "Figure4supp_correlation_long.csv")
write.csv(cor_long, file = cor_long_path, row.names = FALSE)
cat(sprintf("Saved correlation table (long) to: %s\n", cor_long_path))

# ------------------------------------------------------------
# 5. Draw correlation heatmap
# ------------------------------------------------------------

breaks <- seq(-1, 1, length.out = 101)
col_fun <- colorRampPalette(c("navy", "white", "firebrick3"))


p <- pheatmap(
  cor_mat,
  color = col_fun(length(breaks) - 1),
  breaks = breaks,
  cluster_rows = TRUE,
  cluster_cols = TRUE,
  show_rownames = TRUE,
  show_colnames = TRUE,
  fontsize_row = 12,
  fontsize_col = 12,
  border_color = NA
)

output_path <- file.path(out_dir, "Figure4supp_population_correlation.png")
png(
  filename = output_path,
  width = 13,
  height = 13,
  units = "in",
  res = 300
)
print(p)
dev.off()

cat(sprintf("Saved correlation heatmap to: %s\n", output_path))
cat(strrep("=", 60), "\n")

