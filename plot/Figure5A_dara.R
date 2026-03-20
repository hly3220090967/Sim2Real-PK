library(ggplot2)
library(dplyr)
library(ggsci)

# ------------------------------
# Figure 5A (Dara) 不同给药策略的时序浓度曲线
# 依赖文件：figure5A_timeseries.csv
# 由 search_figure5a_strategies.py 生成，包含：
#   ID, time, predict_ven_p, dose, duration, dose_time, strategy_idx, label, log_id, ...
# ------------------------------

drug_name <- "dara"
time_unit <- "days"
conc_unit <- "mg/L"
dose_unit <- "mg"

# 与 Figure3C_dara.R 保持一致的绝对路径
abs_path <- "/home/ubuntu/hanluyao/ibrutinib/new_pretrain"

ts_path <- file.path(abs_path, "figure5A_timeseries.csv")

if (!file.exists(ts_path)) {
  stop(paste("时序结果文件不存在：", ts_path))
}

df <- read.csv(ts_path, stringsAsFactors = FALSE)

# 只保留本次需要的列（如果存在）
needed_cols <- c("ID", "time", "predict_ven_p",
                 "dose", "duration", "dose_time",
                 "strategy_idx", "label", "log_id")
cols_in_df <- intersect(needed_cols, colnames(df))
df <- df[, cols_in_df]

if (!("strategy_idx" %in% colnames(df))) {
  stop("缺少列 strategy_idx，无法区分不同策略")
}

df <- df %>%
  filter(strategy_idx <= 12) %>% # 只画前12个策略
  mutate(
    ID = as.numeric(ID),
    strategy_idx = as.factor(strategy_idx)
  )

# 默认只画当前固定的那个 ID（search_figure5a_strategies.py 中唯一的 ID）
unique_ids <- unique(df$ID)
cat("Figure5A 时序数据中 ID 数量：", length(unique_ids), "\n")
cat("ID 列表：", paste(unique_ids, collapse = ", "), "\n")

if (length(unique_ids) > 1) {
  cat("当前脚本只画第一个 ID，对应:", unique_ids[1], "\n")
}

id_to_plot <- unique_ids[1]
df_id <- df %>% filter(ID == id_to_plot) %>% arrange(strategy_idx, time)
df_id$label <- gsub("n7=", "QW=", df_id$label)
df_id$label <- gsub("n14=", "Q2W=", df_id$label)
df_id$label <- gsub("n21=", "Q3W=", df_id$label)
# 用 label 作为 facet 标题（n7=QW 次数, n14=Q2W 次数, n21=Q3W 次数），按 strategy_idx 顺序
# 对 label 文字进行替换，使用QW Q2W Q3W等专业术语 
if ("label" %in% colnames(df_id)) {
  label_order <- unique(df_id$label[match(unique(df_id$strategy_idx), df_id$strategy_idx)])
  df_id$label <- factor(df_id$label, levels = label_order)

} else {
  df_id$label <- factor(df_id$strategy_idx)
}

# 设置主题（参考 Figure3C_dara.R）
theme_set(theme(text = element_text(family = "Arial")))
theme_border <- theme_classic() +
  theme(
    axis.text.x = element_text(color = "black", face = "bold", size = 12),
    axis.text.y = element_text(color = "black", face = "bold", size = 12),
    axis.title.y = element_text(color = "black", face = "bold", size = 14),
    axis.title.x = element_text(color = "black", face = "bold", size = 14),
    axis.line = element_blank(),
    panel.border = element_rect(linetype = "solid", size = 1, fill = NA),
    plot.margin = margin(0.2, 0.2, 0.2, 0.2, unit = "cm")
  )

my_colors <- pal_jco()(10)

# 处理给药信息（矩形条），如果存在 dose 列
have_dose <- all(c("dose", "duration") %in% colnames(df_id))

if (have_dose) {
  dose_df <- df_id %>%
    filter(!is.na(dose), dose > 0, !is.na(duration)) %>%
    distinct(strategy_idx, label, time, dose, duration) %>%
    mutate(
      x_start = time,
      x_end = time + duration,
      y_start = 0,
      y_end = dose
    )
}

# 也可以改成 facet：每个策略一个子图
p_facet <- ggplot() +
  geom_hline(yintercept = 236, linetype = "dashed", color = "grey30") +
  geom_hline(yintercept = 907, linetype = "dashed", color = "grey30") +
  { if (have_dose) geom_rect(
      data = dose_df,
      aes(xmin = x_start, xmax = x_end,
          ymin = 0, ymax = dose),
      inherit.aes = FALSE,
      fill = "steelblue", alpha = 0.4, color = "black", size = 0.2
    ) } +
  geom_line(
    data = df_id,
    aes(x = time, y = predict_ven_p),
    color = my_colors[5],
    linewidth = 0.5
  ) +
  facet_wrap(~ label, scales = "free_x") +
  labs(
    x = paste0("Time (", time_unit, ")"),
    y = paste0("Conc. (", conc_unit, ")"))+
  theme_border +
  theme(
    legend.position = "none",
    plot.title = element_text(hjust = 0.5, face = "bold", size = 14),
    axis.line.x = element_line(linetype = "solid", linewidth = 0),
    axis.line.y = element_line(linetype = "solid", linewidth = 0)
  )

# 输出目录与文件名
output_dir <- file.path(abs_path, "plot/figure5")
if (!dir.exists(output_dir)) {
  dir.create(output_dir, recursive = TRUE)
}

output_file2 <- file.path(output_dir, "Figure5A_dara_facet.png")

ggsave(
  filename = output_file2,
  plot = p_facet,
  width = 8,
  height = 6,
  dpi = 300
)

cat("Figure 5A 分面图已保存至：", output_file2, "\n")

