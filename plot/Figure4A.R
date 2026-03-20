# Figure 4A: Ablation – y RMSE & F20% by population scenario (fold 3)
# Bar: y RMSE; Line: F20%. Dual y-axis.
# Run from project root.

library(ggplot2)
library(dplyr)
library(ggsci)

# Paths and scenario order (pop -> pop_res -> demographic -> ... -> tpmm_chain)
base <- "evaluate"
fold_use <- 3L
# scenario_order <- c(
#   "pop", "pop_res",
#   "demographic", "concomitant", "lab1", "lab2", "lab3",
#   "mpro", "temp", "tpmm", "tpmm_chain","all"
# )

path_map <- c(
  "pop"          = file.path(base, "ablation_0125_dara_pop"),
  "pop_res"      = file.path(base, "ablation_0125_dara_pop_res"),
  "all"          = file.path(base, "ablation_0127_dara_pop_highdim_res_all"),
  "tpmm"         = file.path(base, "ablation_0127_dara_pop_highdim_res_tpmm"),
  "chain"        = file.path(base, "ablation_0127_dara_pop_highdim_res_chain"),
  "demo"         = file.path(base, "ablation_0127_dara_pop_highdim_res_demo"),
  "mpro"         = file.path(base, "ablation_0127_dara_pop_highdim_res_mpro"),
  "vs"           = file.path(base, "ablation_0127_dara_pop_highdim_res_vs"),
  "com"          = file.path(base, "ablation_0127_dara_pop_highdim_res_com"),
  "lab"          = file.path(base, "ablation_0127_dara_pop_highdim_res_lab")
)
# 直接从path_map中获取order
scenario_order <- names(path_map)

# Create formal labels for x-axis
scenario_labels <- c(
  "pop"           = "Identified Covariates",
  "pop_res"       = "+ Residual Network",
  "all"           = "+ Extended Covariates",
  "vs"            = "- Vital Signs",
  "lab"           = "- Lab Tests",
  "com"           = "- Therapies group",
  "demo"          = "- Demographics",
  "mpro"          = "- M protein",
  "tpmm"          = "- Immunologulins",
  "chain"         = "- Free Light Chains"
)
# Read metrics_300.csv, filter y & fold 3, extract rmse_all & F20_all
dat <- vector("list", length(scenario_order))
for (i in seq_along(scenario_order)) {
  s <- scenario_order[i]
  p <- path_map[s]
  f <- file.path(p, "metrics_300.csv")
  if (!file.exists(f)) stop("file not found: ", f)
  raw <- read.csv(f, na.strings = "nan", stringsAsFactors = FALSE)
  row <- raw %>%
    filter(parameter == "y", fold == fold_use) %>%
    distinct(parameter, fold, .keep_all = TRUE) %>%
    transmute(
      scenario = s,
      rmse = as.numeric(rmse_all),
      F20 = as.numeric(F20_all)
    )
  if (nrow(row) == 0) stop("no y fold ", fold_use, " in ", f)
  dat[[i]] <- row
}
dat <- bind_rows(dat)
dat$scenario <- factor(dat$scenario, levels = scenario_order)
dat$idx <- as.integer(dat$scenario)

# Scale F20 (0–100) to RMSE axis for overlaying
rmse_max <- max(dat$rmse, na.rm = TRUE)
scale_f20 <- rmse_max / 100
dat$F20_scaled <- dat$F20 * scale_f20

# Read PopPK metrics for fold 3 (baseline reference)
poppk_path <- file.path(base, "outer_0119_dara_pop_highdim_256_cmax0.1_lr0.0005", "poppk_metrics.csv")
if (file.exists(poppk_path)) {
  poppk_raw <- read.csv(poppk_path, na.strings = "nan", stringsAsFactors = FALSE)
  poppk_row <- poppk_raw %>%
    filter(parameter == "y", fold == fold_use) %>%
    distinct(parameter, fold, .keep_all = TRUE)
  if (nrow(poppk_row) > 0) {
    poppk_rmse <- as.numeric(poppk_row$rmse_all[1])
    poppk_f20 <- as.numeric(poppk_row$F20_all[1])
    poppk_f20_scaled <- poppk_f20 * scale_f20
  } else {
    poppk_rmse <- NA
    poppk_f20_scaled <- NA
    warning("PopPK fold 3 data not found")
  }
} else {
  poppk_rmse <- NA
  poppk_f20_scaled <- NA
  warning("PopPK metrics file not found: ", poppk_path)
}

theme_fig4 <- theme_classic() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, color = "black", size = 12),
    axis.text.y = element_text(color = "black", size = 12),
    axis.title = element_text(color = "black", size = 12),
    panel.border = element_rect(linetype = "solid", linewidth = 1, fill = NA),
    axis.line.y = element_line(linetype = "solid", linewidth = 0),
    axis.line.x = element_line(linetype = "solid", linewidth = 0),
    legend.position = c(0.98, 0.98),
    legend.justification = c(1, 1),
    legend.title = element_blank(),
    #减少两个legend之间的距离
    legend.spacing.y = unit(0.1, "cm"),
    legend.text = element_text(size = 10),
    plot.margin = margin(0.3, 0.5, 0.3, 0.3, unit = "cm")
  )

cols <- pal_jco()(10)
col_bar <- cols[1]
col_line <- cols[4]

p <- ggplot(dat, aes(x = idx)) +
  geom_col(aes(y = rmse, fill = "RMSE"), width = 0.6, alpha = 0.55) +
  geom_line(aes(y = F20_scaled, color = "F20%"), linewidth = 0.9) +
  geom_point(aes(y = F20_scaled, color = "F20%"), size = 3, shape = 16)

# Add PopPK reference lines (fold 3)
# RMSE line uses bar color, F20% line uses line color
if (!is.na(poppk_rmse)) {
  p <- p + geom_hline(yintercept = poppk_rmse, linetype = "dashed", 
                      color = col_bar, linewidth = 0.8, alpha = 0.7)
}
if (!is.na(poppk_f20_scaled)) {
  p <- p + geom_hline(yintercept = poppk_f20_scaled, linetype = "dashed", 
                      color = col_line, linewidth = 0.8, alpha = 0.7)
}

p <- p +
  scale_fill_manual(values = c("RMSE" = col_bar), guide = guide_legend(order = 1)) +
  scale_color_manual(values = c("F20%" = col_line), guide = guide_legend(order = 2)) +
  scale_x_continuous(
    breaks = seq_along(scenario_order),
    labels = scenario_labels[scenario_order]
  ) +
  scale_y_continuous(
    expand = c(0, 0, 0.1, 0.1),
    name = ("RMSE of Conc."),
    sec.axis = sec_axis(~ . / scale_f20, name = "F20% of Conc.")
  ) +
  labs(x = NULL) +
  theme_fig4

out_dir <- "plot/figure4"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
ggsave(
  file.path(out_dir, "Figure4A.png"),
  plot = p,
  width = 7,
  height = 5,
  dpi = 300
)
message("Saved plot/figure4/Figure4A.png")
