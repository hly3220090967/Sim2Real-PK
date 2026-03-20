# Figure 4B: Ablation – y RMSE & F20% by module update configuration and training set size
# Bar: y RMSE; Line: F20%. Dual y-axis.
# Faceted by module update configuration, grouped by training set size (60/80/100)
# Run from project root.

library(ggplot2)
library(dplyr)
library(ggsci)

# Paths and configuration mapping
base <- "evaluate"
fold_use <- 3L

# Map directories to module configurations
# Order: fewer modules updated first (better pretraining preservation)
config_order <- c(
  "pop_res",           # ["PopulationEncoder","HighDimEncoder","ResidualDecoder"]
  "pop_res_obs",       # ["PopulationEncoder","HighDimEncoder","ResidualDecoder","ObsDecoder"]
  "pop_res_dynamic",   # ["PopulationEncoder","HighDimEncoder","ResidualDecoder","DynamicModel"]
  "pop_res_obs_dyn"    # ["PopulationEncoder","HighDimEncoder","ResidualDecoder","DynamicModel","ObsDecoder"]
)

# Training set sizes (names used in paths; labels for facet strips)
trainset_sizes <- c("100", "80", "60")
trainset_labels <- c(
  "100" = "100% training set",
  "80"  = "80% training set",
  "60"  = "60% training set"
)
# Create path mapping
path_map <- expand.grid(
  config = config_order,
  size = trainset_sizes,
  stringsAsFactors = FALSE
)
path_map$path <- file.path(
  base,
  paste0("ablation_0125_dara_", path_map$config, "_trainset_", path_map$size)
)

# Create formal labels for configurations
config_labels <- c(
  "pop_res"         = "Full Model",
  "pop_res_obs"     = "Thawed Obs",
  "pop_res_dynamic" = "Thawed Dyn",
  "pop_res_obs_dyn" = "Thawed Dyn & Obs"
)

# Read metrics_300.csv, filter y & fold 3, extract rmse_all & F20_all
dat_list <- vector("list", nrow(path_map))
for (i in seq_len(nrow(path_map))) {
  p <- path_map$path[i]
  f <- file.path(p, "metrics_300.csv")
  if (!file.exists(f)) {
    warning("file not found: ", f)
    next
  }
  raw <- read.csv(f, na.strings = "nan", stringsAsFactors = FALSE)
  row <- raw %>%
    filter(parameter == "y", fold == fold_use) %>%
    distinct(parameter, fold, .keep_all = TRUE) %>%
    transmute(
      config = path_map$config[i],
      trainset_size = path_map$size[i],
      rmse = as.numeric(rmse_all),
      F20 = as.numeric(F20_all)
    )
  if (nrow(row) == 0) {
    warning("no y fold ", fold_use, " in ", f)
    next
  }
  dat_list[[i]] <- row
}
dat <- bind_rows(dat_list)

# Check if we have data
if (nrow(dat) == 0) {
  stop("No data found. Please check the evaluation directories.")
}

# Factor ordering
dat$config <- factor(dat$config, levels = config_order)
dat$trainset_size <- factor(dat$trainset_size, levels = trainset_sizes)
dat$config_label <- config_labels[as.character(dat$config)]
# Set config_label as factor with levels in the desired order
dat$config_label <- factor(dat$config_label, levels = config_labels[config_order])

# Scale F20 (0–100) to RMSE axis for overlaying
rmse_max <- max(dat$rmse, na.rm = TRUE)
scale_f20 <- rmse_max / 100
dat$F20_scaled <- dat$F20 * scale_f20

theme_fig4 <- theme_classic() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, color = "black", size = 12),
    axis.text.y = element_text(color = "black", size = 12),
    axis.title.y = element_text(color = "black", size = 12),
    axis.title.y.right = element_text(color = "black", size = 12),
    axis.title.y.left = element_text(color = "black", size = 12),
    axis.line.y = element_line(linetype = "solid", linewidth = 0),
    axis.line.x = element_line(linetype = "solid", linewidth = 0),
    panel.border = element_rect(linetype = "solid", linewidth = 1, fill = NA),
    legend.position = c(0.20, 0.98),
    legend.justification = c(1, 1),
    legend.title = element_blank(),
    #减少两个legend之间的距离
    legend.spacing.y = unit(0.1, "cm"),
    legend.text = element_text(size = 9),
    plot.margin = margin(0.3, 0.5, 0.3, 0.3, unit = "cm"),
      strip.text = element_text(size = 12),
      strip.background = element_rect(fill = "#e5e5e5da",color ="black", linewidth = 0),
      strip.placement = "inside",
  )

cols <- pal_jco()(10)
col_bar <- cols[1]
col_line <- cols[4]

p <- ggplot(dat, aes(x = config_label)) +
  geom_col(aes(y = rmse, fill = "RMSE"), width = 0.6, alpha = 0.55) +
  geom_line(aes(y = F20_scaled, color = "F20%", group = 1), linewidth = 0.9) +
  geom_point(aes(y = F20_scaled, color = "F20%"), size = 3, shape = 16) +
  facet_grid(~ trainset_size, labeller = labeller(trainset_size = trainset_labels)) +
  scale_fill_manual(values = c("RMSE" = col_bar), guide = guide_legend(order = 1)) +
  scale_color_manual(values = c("F20%" = col_line), guide = guide_legend(order = 2)) +
  scale_y_continuous(
    name = ("RMSE of Conc."),
    sec.axis = sec_axis(~ . / scale_f20, name = "F20% of Conc."),
    expand = c(0, 0.1, 0.1, 0.1),
  ) +
  labs(x = NULL) +
  theme_fig4

out_dir <- "plot/figure4"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
ggsave(
  file.path(out_dir, "Figure4B.png"),
  plot = p,
  width = 7,
  height = 5,
  dpi = 300
)
message("Saved plot/figure4/Figure4B.png")
