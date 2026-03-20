# ============================================================
# Temporary check: correlation heatmap for two CSVs, no clustering,
# order by existing population_columns.
# ============================================================

library(ggplot2)
library(dplyr)
library(pheatmap)
library(RColorBrewer)

# ------------------------------------------------------------
# Paths and population feature names (match data_utils.py)
# ------------------------------------------------------------

result_csvs <- c(
  "log/finetune/RNN-residue-model_size=M-log_id=0126_highdim_heatmap_test/result/mode=valid_epoch=0.csv",
  "log/finetune/RNN-residue-model_size=M-log_id=0129_rollout_test_dara_pop_simulation/result/mode=valid_epoch=0.csv"
)

# Short labels for output filenames
csv_labels <- c("0126_highdim_heatmap", "0129_rollout_dara_pop")

out_dir <- "plot/figure4"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

population_cols <- c(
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

# ------------------------------------------------------------
# Variable name -> label (optional, from variable_explain.csv)
# ------------------------------------------------------------
var_explain_path <- "data/dara/poppk_data/variable_explain.csv"
name_to_label <- character(0)
if (file.exists(var_explain_path)) {
  var_explain <- read.csv(var_explain_path)
  if (all(c("NAME", "Explanation") %in% colnames(var_explain))) {
    name_to_label <- setNames(as.character(var_explain$Explanation), var_explain$NAME)
  }
}

# ------------------------------------------------------------
# Process each CSV
# ------------------------------------------------------------

for (i in seq_along(result_csvs)) {
  result_csv <- result_csvs[i]
  label <- csv_labels[i]

  cat("\n", strrep("=", 60), "\n")
  cat("Check correlation:", label, "\n")
  cat("CSV:", result_csv, "\n")
  cat(strrep("=", 60), "\n")

  if (!file.exists(result_csv)) {
    warning(sprintf("File not found: %s", result_csv))
    next
  }

  df <- read.csv(result_csv)
  cat(sprintf("Loaded: %d rows, %d columns\n", nrow(df), ncol(df)))

  if ("time" %in% colnames(df)) {
    df_base <- df %>% filter(time == 0)
    cat(sprintf("Filtered time == 0: %d rows\n", nrow(df_base)))
  } else {
    df_base <- df
  }

  missing_cols <- setdiff(population_cols, colnames(df_base))
  if (length(missing_cols) > 0) {
    warning(sprintf("Missing: %s", paste(missing_cols, collapse = ", ")))
  }
  population_cols_use <- intersect(population_cols, colnames(df_base))
  # Keep order as in population_cols
  population_cols_use <- population_cols[population_cols %in% population_cols_use]

  pop_mat <- as.matrix(df_base[, population_cols_use])
  rownames(pop_mat) <- if ("ID" %in% colnames(df_base)) as.character(df_base$ID) else NULL

  cor_mat <- cor(pop_mat, use = "pairwise.complete.obs", method = "pearson")

  # Optional: map to professional labels
  if (length(name_to_label) > 0) {
    pretty_labels <- sapply(
      colnames(cor_mat),
      function(nm) if (!is.na(name_to_label[nm])) name_to_label[nm] else nm
    )
    rownames(cor_mat) <- pretty_labels
    colnames(cor_mat) <- pretty_labels
  }

  breaks <- seq(-1, 1, length.out = 101)
  col_fun <- colorRampPalette(c("navy", "white", "firebrick3"))

  # No clustering: keep population order
  p <- pheatmap(
    cor_mat,
    color = col_fun(length(breaks) - 1),
    breaks = breaks,
    cluster_rows = FALSE,
    cluster_cols = FALSE,
    show_rownames = TRUE,
    show_colnames = TRUE,
    fontsize_row = 12,
    fontsize_col = 12,
    border_color = NA
  )

  output_path <- file.path(out_dir, sprintf("check_correlation_%s.png", label))
  png(
    filename = output_path,
    width = 13,
    height = 13,
    units = "in",
    res = 300
  )
  print(p)
  dev.off()

  cat(sprintf("Saved: %s\n", output_path))
}

cat("\n", strrep("=", 60), "\n")
cat("Done. Check plot/figure4/check_correlation_*.png\n")
cat(strrep("=", 60), "\n")
