# Figure 3B: 5-fold CV boxplots (RMSE, F20, F30, MAPE)
# Data from evaluate outputs: poppk_metrics.csv, metrics_300.csv (PopPK / Finetune)
# Faceted by parameter; paired lines connect same fold across models.

library(ggplot2)
library(dplyr)
library(ggsci)
library(scales)

# Match Figure3A data source (same result_dir)
drug_name <- "ibru"
result_dir <- "evaluate/outer_0119_ibru_pop_highdim_256_cmax0.02_lr0.0005"
# drug_name <- "dara"
# result_dir <- "evaluate/outer_0119_dara_pop_highdim_256_cmax0.1_lr0.0005"

# Read precomputed metrics from evaluate (no separate calculation)
poppk_raw <- read.csv(paste0(result_dir, "/poppk_metrics.csv"), na.strings = "nan")
finetune_raw <- read.csv(paste0(result_dir, "/metrics_300.csv"), na.strings = "nan")

# Filter tmax; optional drug-specific filter (e.g. drop "first" for dara)
poppk_raw <- poppk_raw %>% filter(!grepl("tmax", parameter, ignore.case = TRUE))
finetune_raw <- finetune_raw %>% filter(!grepl("tmax", parameter, ignore.case = TRUE))
if (drug_name == "dara") {
  poppk_raw <- poppk_raw %>% filter(!grepl("first", parameter, ignore.case = TRUE))
  finetune_raw <- finetune_raw %>% filter(!grepl("first", parameter, ignore.case = TRUE))
}

# Use 5-fold only (exclude fold 99 if present)
poppk_raw <- poppk_raw %>% filter(fold %in% c(0, 1, 2, 3, 4))
finetune_raw <- finetune_raw %>% filter(fold %in% c(0, 1, 2, 3, 4), epoch == 300, model == "RNN")

# Standardize columns: parameter -> metrics; use rmse_all, F20_all, F30_all, F50_all, mape_all
poppk <- poppk_raw %>%
  distinct(fold, parameter, model, .keep_all = TRUE) %>%
  transmute(
    fold = fold,
    metrics = parameter,
    model = "PopPK",
    rmse = as.numeric(rmse_all),
    F20 = as.numeric(F20_all),
    F30 = as.numeric(F30_all),
    F50 = as.numeric(F50_all),
    MAPE = as.numeric(mape_all)
  )

finetune <- finetune_raw %>%
  distinct(fold, parameter, .keep_all = TRUE) %>%
  transmute(
    fold = fold,
    metrics = parameter,
    model = "Finetune",
    rmse = as.numeric(rmse_all),
    F20 = as.numeric(F20_all),
    F30 = as.numeric(F30_all),
    F50 = as.numeric(F50_all),
    MAPE = as.numeric(mape_all)
  )

fold_metrics <- bind_rows(poppk, finetune) %>%
  filter(!(is.na(rmse) & is.na(F20) & is.na(F30) & is.na(F50) & is.na(MAPE)))

math_labels <- c(
  
  # --- 整体浓度 ---
  # 效果：Conc (下标 Overall)
  "y"    = "Conc['. Overall']",
  "y_ss" = "Conc['. ss']",

  
  # --- 稳态 (Steady State) ---
  # 效果：Cmax (下标 ss) -> C_max,ss
  "cmax_steady_state" = "C['max, ss']", 
  "cmin_steady_state" = "C['min, ss']",
  "auc_steady_state"  = "AUC[ss]",
  "tmax_steady_state" = "T['max, ss']",

  # --- 末次给药 (Last Dose) ---
  # 效果：AUC (下标 Last)
  "auc_last"  = "AUC['Last']",
  "cmax_last" = "C['max, Last']",
  "cmin_last" = "C['min, Last']",
  # --- 首次给药 (First Dose) ---
  # 效果：AUC (下标 1st Dose)
  "auc_first" = "AUC['1st, Dose']",
  
  # 效果：Cmax (下标 1st) -> C_max,1st
  "cmax_first" = "C['max, 1st']",
  "cmin_first" = "C['min, 1st']",
  "tmax_first" = "T['max, 1st']" # 如果有的话
)

# Model order and colors (PopPK, Finetune)
model_levels <- c("PopPK", "Finetune")
fold_metrics <- fold_metrics %>% mutate(model = factor(model, levels = model_levels))
if (drug_name == "dara") {
  cols <- setNames(c(pal_jco()(10)[3], pal_jco()(10)[4]), model_levels)
} else {
  cols <- setNames(c(pal_jco()(10)[2], pal_jco()(10)[1]), model_levels)
}

# Parameter order - use math_labels order
param_order_all <- names(math_labels)
# Only keep parameters that exist in the data
param_order <- intersect(param_order_all, unique(as.character(fold_metrics$metrics)))
fold_metrics <- fold_metrics %>% mutate(metrics = factor(metrics, levels = param_order))

theme_box <- theme(
  panel.border = element_rect(linetype = "solid", linewidth = 1, fill = NA),
  axis.text.x = element_text(angle = 45, hjust = 1, color = "black", face = "bold", size = 12),
  axis.text.y = element_text(color = "black", face = "bold", size = 12),
  axis.title = element_text(color = "black", face = "bold", size = 14),
  legend.title = element_text(face = "bold", size = 10),
  legend.position = "right",
  panel.grid.minor = element_blank()
)

# One plot per metric - select metrics based on drug_name
if (drug_name == "dara") {
  metrics_to_plot <- c("rmse" = "RMSE", "F20" = "F20 (%)", "F30" = "F30 (%)", "MAPE" = "MAPE (%)")
} else {
  metrics_to_plot <- c("rmse" = "RMSE", "F30" = "F30 (%)", "F50" = "F50 (%)", "MAPE" = "MAPE (%)")
}
output_dir <- "plot/figure3/B"
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

for (idx in seq_along(metrics_to_plot)) {
  m <- names(metrics_to_plot)[idx]
  ylab <- metrics_to_plot[idx]
  df <- fold_metrics %>%
    filter(!is.na(.data[[m]])) %>%
    mutate(metrics = factor(as.character(metrics), levels = param_order))
  if (nrow(df) == 0) {
    message("Skip ", m, ": no valid values")
    next
  }

  # Calculate mean and SD for each model and metrics combination
  df_summary <- df %>%
    group_by(model, metrics) %>%
    summarise(
      mean_val = mean(.data[[m]], na.rm = TRUE),
      sd_val = sd(.data[[m]], na.rm = TRUE),
      .groups = "drop"
    )

  p <- ggplot(df, aes(x = model, y = .data[[m]], fill = model)) +
    # Mean±SD box (thin, in lower layer)
    geom_crossbar(
      data = df_summary,
      aes(y = mean_val, ymin = mean_val - sd_val, ymax = mean_val + sd_val),
      width = 0.3,
      fatten = 0,
      alpha = 0.4,
      color = NA,
      show.legend = FALSE
    ) +
    # Error bars for mean±SD
    geom_errorbar(
      data = df_summary,
      aes(y = mean_val, ymin = mean_val - sd_val, ymax = mean_val + sd_val),
      width = 0.15,
      linewidth = 0.5,
      alpha = 0.6,
      show.legend = FALSE
    ) +
    # Mean bar (horizontal line at mean)
    geom_errorbar(
      data = df_summary,
      aes(y = mean_val, ymin = mean_val, ymax = mean_val),
      width = 0.2,
      linewidth = 0.5,
      color = "black",
      show.legend = FALSE
    ) +
    # # Mean point
    # geom_point(
    #   data = df_summary,
    #   aes(y = mean_val, fill = model),
    #   shape = 21,
    #   size = 2.5,
    #   color = "white",
    #   stroke = 0.5,
    #   show.legend = FALSE
    # ) +
    # Lines connecting same fold (middle layer)
    geom_line(
      aes(group = fold),
      color = "gray60",
      alpha = 0.4,
      linewidth = 0.5
    ) +
    # Individual points (top layer, no jitter, with black border)
    geom_point(
      aes(fill = model),
      shape = 21,
      color = "black",
      size = 1.8,
      alpha = 0.8,
      stroke = 0.3,
      show.legend = FALSE
    ) +
    facet_wrap(~ metrics, scales = "free_y", ncol=8,
        labeller = as_labeller(math_labels, default = label_parsed)) +
    scale_fill_manual(values = cols, name = "Model") +
    # scale_color_manual(values = cols) +
    scale_y_continuous(expand = expansion(mult = c(0.2, 0.2))) +
    labs(x = NULL, y = ylab) +
    theme_bw() +
    theme_box +
    theme(
      strip.text = element_text(face = "bold", size = 12),
      strip.background = element_rect(fill = "#e5e5e5da",color ="black", linewidth = 0),
      strip.placement = "inside",
      panel.grid.major = element_blank(),
      panel.grid.minor = element_blank(),
      axis.title.x = element_blank(),
      axis.text.x = element_blank(),
      axis.ticks.x = element_blank()
    )

  fname <- paste0(output_dir, "/Figure3B_", toupper(m), "_", drug_name, ".png")
  ggsave(fname, plot = p, width = 12, height = 2, dpi = 300, bg = "white")
  message("Saved ", fname)
}

message("Figure3B boxplots done.")
