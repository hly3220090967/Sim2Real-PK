# ============================================================
# Figure 5B: IgA vs Light Chain 模拟队列 — Pretrain vs Fine-tuned
# X: Time, Y: Concentration (predict_ven_p)
# Layer 1: Pretrain 模型 (rollout) — 灰色虚线区域
# Layer 2: AI Fine-tuned Discovery (finetune) — 红色(IgA)/蓝色(Light Chain) 实线
# ============================================================

library(ggplot2)
library(dplyr)
library(cowplot)
library(ggsci)

# ---------------------------------------------------------------------------
# 1. Paths (relative to project root when run from project root)
# ---------------------------------------------------------------------------
path_finetune_rollout  <- "log/rollout/RNN-residue-model_size=M-log_id=0129_rollout_test_dara_pop_simulation/result/predicted.csv"
path_pretrain_rollout  <- "log/rollout/RNN-model_size=M-log_id=0129_rollout_test_dara_pop_simulation_pretrain/result/mode=valid_epoch=0.csv"
out_dir       <- "plot/figure5"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# ---------------------------------------------------------------------------
# 2. Read and label
# ---------------------------------------------------------------------------
df_finetune  <- read.csv(path_finetune_rollout, stringsAsFactors = FALSE)
df_pretrain <- read.csv(path_pretrain_rollout, stringsAsFactors = FALSE)

if (!"group" %in% colnames(df_pretrain) || !"group" %in% colnames(df_finetune)) {
  stop("CSV must contain column 'group' (0=IgA, 1=Light Chain).")
}
if (!"predict_ven_p" %in% colnames(df_pretrain) || !"predict_ven_p" %in% colnames(df_finetune)) {
  stop("CSV must contain column 'predict_ven_p'.")
}

df_pretrain  <- df_pretrain  %>% mutate(layer = "Pretrain (rollout)")
df_finetune <- df_finetune %>% mutate(layer = "AI Fine-tuned Discovery")

# ---------------------------------------------------------------------------
# 3. Aggregate by time (and group for finetune)
# ---------------------------------------------------------------------------
# Pretrain (rollout): 整体一条曲线 + 带状区域，不区分 group
sum_pretrain <- df_pretrain %>%
  group_by(time, layer) %>%
  summarise(
    mean_conc = mean(predict_ven_p, na.rm = TRUE),
    se_conc   = sd(predict_ven_p, na.rm = TRUE) / sqrt(sum(!is.na(predict_ven_p))),
    .groups   = "drop"
  )

# Fine-tuned: 按 group 区分，中位线 + 最小~最大围成的阴影
sum_finetune <- df_finetune %>%
  group_by(time, group, layer) %>%
  summarise(
    median_conc = median(predict_ven_p, na.rm = TRUE),
    min_conc    = min(predict_ven_p, na.rm = TRUE),
    max_conc    = max(predict_ven_p, na.rm = TRUE),
    .groups     = "drop"
  ) %>%
  mutate(
    group_label = ifelse(group == 0, "IgA", "Light Chain")
  )

# prepare full finetune data for individual curves and violin
df_finetune <- df_finetune %>%
  mutate(group_label = ifelse(group == 0, "IgA", "Light Chain"))

# ---------------------------------------------------------------------------
# 5. Plot: Layer 1 gray dashed ribbon, Layer 2 red/blue solid lines
# ---------------------------------------------------------------------------
theme_fig <- theme_classic() +
  theme(
    axis.text.x = element_text(color = "black", face = "bold", size = 12),
    axis.text.y = element_text(color = "black", face = "bold", size = 12),
    axis.title.y = element_text(color = "black", face = "bold", size = 14),
    axis.title.x = element_text(color = "black", face = "bold", size = 14),

    axis.line = element_blank(),
    panel.border = element_rect(linetype = "solid", size = 1.0, fill = NA),
    plot.margin = margin(0.2, 0.2, 0.2, 0.2, unit = "cm")
  )

# ---------------------------------------------------------------------------
# Build four panels
# 1) Pretrain predictions (single black solid line)
# 2) Group 1 individual concentration curves (IgA)
# 3) Group 2 individual concentration curves (Light Chain)
# 4) Violin + jittered points by group (per-ID AUC)
# ---------------------------------------------------------------------------
# Colors
color1 <- pal_jco()(10)[1] # Red
color2 <- pal_jco()(10)[4] # Blue

# Compute common y-axis range for the first three panels (pretrain + both groups)
vals_pretrain <- sum_pretrain$mean_conc
vals_groups <- df_finetune$predict_ven_p
ymin <- min(c(vals_pretrain, vals_groups), na.rm = TRUE)
ymax <- max(c(vals_pretrain, vals_groups), na.rm = TRUE)
if (!is.finite(ymin) || !is.finite(ymax)) {
  ymin <- 0
  ymax <- 1
} else if (ymax == ymin) {
  ymin <- ymin - 0.5
  ymax <- ymax + 0.5
} else {
  pad <- 0.05 * (ymax - ymin)
  ymin <- ymin - pad
  ymax <- ymax + pad
}

# Panel 1: Pretrain mean prediction (black solid line)
p1 <- ggplot(sum_pretrain, aes(x = time, y = mean_conc)) +
  geom_line(color = "black", size = 0.5, linetype = "dashed") +
  labs(x = "Time (days)", y = "Conc. (mg/L)", title = "Simulated by pretrain model") +
  scale_y_continuous(limits = c(ymin, ymax)) +
  theme_fig

# Panel 2: Group 1 (IgA) median (dashed) with min-max ribbon
p2_data <- sum_finetune %>% filter(group == 0)
p2 <- ggplot(p2_data, aes(x = time)) +
  geom_ribbon(aes(ymin = min_conc, ymax = max_conc), fill = color1, alpha = 0.25) +
  geom_line(aes(y = median_conc), color = color1, linetype = "solid", size = 0.5) +
  labs(x = "Time (days)", y = "Conc. (mg/L)", title = "IgA (Fine-tuned model)") +
  scale_y_continuous(limits = c(ymin, ymax)) +
  theme_fig

# Panel 3: Group 2 (Light Chain) median (dashed) with min-max ribbon
p3_data <- sum_finetune %>% filter(group == 1)
p3 <- ggplot(p3_data, aes(x = time)) +
  geom_ribbon(aes(ymin = min_conc, ymax = max_conc), fill = color2, alpha = 0.25) +
  geom_line(aes(y = median_conc), color = color2, linetype = "solid", size = 0.5) +
  labs(x = "Time (days)", y = "Conc. (mg/L)", title = "Light Chain (Fine-tuned model)") +
  scale_y_continuous(limits = c(ymin, ymax)) +
  theme_fig

## Panel 4: compute per-ID pre-dose trough (max concentration at dose_time==0) and plot violin
# Filter rows corresponding to pre-dose measurements. If `dose_time` column exists, use it;
# otherwise fall back to `time == 0`.
if ("dose_time" %in% colnames(df_finetune)) {
  df_pre_dose <- df_finetune %>% filter(dose_time == 0)
} else {
  df_pre_dose <- df_finetune %>% filter(time == 0)
}

# Compute per-ID maximum pre-dose trough concentration
df_trough <- df_pre_dose %>%
  group_by(ID, group_label) %>%
  summarise(
    pre_dose_trough = if (all(is.na(predict_ven_p))) NA_real_ else max(predict_ven_p, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  filter(!is.na(pre_dose_trough))
# Also compute pretrain-side pre-dose troughs and take the maximum across IDs
if ("dose_time" %in% colnames(df_pretrain)) {
  df_pretrain_pre_dose <- df_pretrain %>% filter(dose_time == 0)
} else {
  df_pretrain_pre_dose <- df_pretrain %>% filter(time == 0)
}

df_pretrain_troughs <- df_pretrain_pre_dose %>%
  group_by(ID) %>%
  summarise(
    pretrain_trough = if (all(is.na(predict_ven_p))) NA_real_ else max(predict_ven_p, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  filter(!is.na(pretrain_trough))

pretrain_max_trough <- if (nrow(df_pretrain_troughs) == 0) NA_real_ else max(df_pretrain_troughs$pretrain_trough, na.rm = TRUE)

p4 <- ggplot(df_trough, aes(x = factor(group_label), y = pre_dose_trough, fill = group_label)) +
  geom_violin(trim = FALSE, alpha = 0.45, width = 0.8) +
  geom_jitter(width = 0.12, size = 1.2, alpha = 0.9, aes(color = group_label)) +
  scale_fill_manual(values = c("IgA" = color1, "Light Chain" = color2), guide = "none") +
  scale_color_manual(values = c("IgA" = color1, "Light Chain" = color2), guide = "none") +
  labs(x = "Group", y = "Conc. (mg/L)", title = "Maximum pre-dose trough") +
  theme_fig + theme(axis.title.x = element_blank())
  

# Add black dashed horizontal line for the pretrain maximum trough if available
if (is.finite(pretrain_max_trough)) {
  p4 <- p4 + geom_hline(yintercept = pretrain_max_trough, color = "black", linetype = "dashed", size = 0.8)
}

# Combine horizontally into four panels
combined <- plot_grid(p2, p3, p1, p4, nrow = 2, rel_widths = c(1, 1), align = "hv")

print(combined)

ggsave(
  file.path(out_dir, "Figure5B_threepanel.png"),
  plot = combined,
  width = 8,
  height = 6,
  dpi = 300,
  bg = "white"
)
cat("Saved:", file.path(out_dir, "Figure5B_threepanel.png"), "\n")
