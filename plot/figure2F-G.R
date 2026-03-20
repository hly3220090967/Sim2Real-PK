library(ggplot2)
library(dplyr)
library(gridExtra)
library(ggsci)

# 连续型渐变色：low = pal_jco()(10)[4], high = pal_jco()(10)[1]
col_low <- pal_jco()(10)[4]
col_high <- pal_jco()(10)[1]

# 设置Arial字体
theme_set(theme(text = element_text(family = "Arial")))

theme_border <- theme_classic() +
  theme(axis.text.x = element_text(color = "black", face = "bold", size = 12),
        axis.text.y = element_text(color = "black", face = "bold", size = 12),
        axis.title.y = element_text(color = "black", face = "bold", size = 14),
        axis.title.x = element_text(color = "black", face = "bold", size = 14),
        axis.line = element_blank(),
        panel.border = element_rect(linetype = 'solid', size = 1.0, fill = NA),
        plot.margin = margin(0, 0.1, 0, 0.1, unit = "cm"),
        legend.position = c(0.98, 0.98),
        legend.justification = c(1, 1),
        legend.background = element_rect(fill = "white", color = "gray80", size = 0.3),
        legend.key = element_rect(fill = "white"),
        legend.title = element_text())

# 读取数据
dara_data <- read.csv("log/rollout/RNN-model_size=M-log_id=0122_rollout_test_dara_cov/result/mode=valid_epoch=0.csv")
ibru_data <- read.csv("log/rollout/RNN-model_size=M-log_id=0122_rollout_test_ibru_cov/result/mode=valid_epoch=0.csv")

# 创建输出目录
output_dir <- "plot/figure2/F-G"
if (!dir.exists(output_dir)) {
  dir.create(output_dir, recursive = TRUE)
}

# ========== Dara: WEIGHT变化图（连续型，渐变色） ==========
dara_weight_data <- dara_data %>% 
  filter(flag == "WEIGHT") %>%
  mutate(WEIGHT = as.numeric(WEIGHT))

p1 <- ggplot(dara_weight_data, aes(x = time, y = predict_ven_p, group = ID, color = WEIGHT)) +
  geom_line(linewidth = 0.4) +
  scale_color_gradient(name = "Weight (kg)", low = col_low, high = col_high) +
  labs(title = "Daratumumab",
       subtitle = "Weight Effect",
       x = "Time (days)",
       y = "Concentration (mg/L)") +
  theme_border

ggsave(filename = file.path(output_dir, "dara_weight_effect.png"),
       plot = p1,
       width = 4,
       height = 4,
       dpi = 300)

# ========== Dara: ALB变化图（连续型，渐变色） ==========
dara_alb_data <- dara_data %>% 
  filter(flag == "ALB") %>%
  mutate(ALB = as.numeric(ALB))

p2 <- ggplot(dara_alb_data, aes(x = time, y = predict_ven_p, group = ID, color = ALB)) +
  geom_line(linewidth = 0.4) +
  scale_color_gradient(name = "Albumin (g/L)", low = col_low, high = col_high) +
  labs(title = "Daratumumab",
       subtitle = "Albumin Effect",
       x = "Time (days)",
       y = "Concentration (mg/L)") +
  theme_border

ggsave(filename = file.path(output_dir, "dara_alb_effect.png"),
       plot = p2,
       width = 4,
       height = 4,
       dpi = 300)

# ========== Dara: 分类型变量变化图（不同颜色） ==========
dara_cat_data <- dara_data %>% 
  filter(flag == "cat") %>%
  mutate(
    TPMM = as.numeric(TPMM),
    SEX = as.numeric(SEX),
    TPMM_label = ifelse(TPMM == 0, "Non-IgG", "IgG"),
    SEX_label = ifelse(SEX == 0, "Female", "Male"),
    group_label = paste0(TPMM_label, ", ", SEX_label)
  )

# 为每种组合分配不同颜色（pal_jco）
# 按照学术规范排序：先按TPMM，再按SEX
dara_cat_data <- dara_cat_data %>%
  arrange(TPMM, SEX)
unique_groups <- unique(dara_cat_data$group_label)
n_cat_dara <- length(unique_groups)
cat_colors_dara <- setNames(pal_jco()(10)[1:n_cat_dara], unique_groups)

p3 <- ggplot(dara_cat_data, aes(x = time, y = predict_ven_p, group = ID, color = group_label)) +
  geom_line(linewidth = 0.4) +
  scale_color_manual(name = NULL, values = cat_colors_dara) +
  labs(title = "Daratumumab",
       subtitle = "Categorical Variables Effect",
       x = "Time (days)",
       y = "Concentration (mg/L)") +
  theme_border

ggsave(filename = file.path(output_dir, "dara_categorical_effect.png"),
       plot = p3,
       width = 4,
       height = 4,
       dpi = 300)

# ========== Ibru: 分类型变量变化图（不同颜色） ==========
ibru_cat_data <- ibru_data %>% 
  filter(flag == "cat") %>%
  mutate(
    meal = as.numeric(meal),
    CYP3Ai = as.numeric(CYP3Ai),
    meal_label = ifelse(meal == 0, "Fasting", "Fed"),
    CYP3Ai_label = case_when(
      CYP3Ai == 0 ~ "No inhibitor",
      CYP3Ai == 1 ~ "Moderate inhibitor",
      CYP3Ai == 2 ~ "Strong inhibitor",
      TRUE ~ as.character(CYP3Ai)
    ),
    group_label = paste0(meal_label, ", ", CYP3Ai_label)
  )

# 为每种组合分配不同颜色（pal_jco）
# 按照学术规范排序：先按meal，再按CYP3Ai
ibru_cat_data <- ibru_cat_data %>%
  arrange(meal, CYP3Ai)
unique_groups_ibru <- unique(ibru_cat_data$group_label)
n_cat_ibru <- length(unique_groups_ibru)
cat_colors_ibru <- setNames(pal_jco()(10)[1:n_cat_ibru], unique_groups_ibru)

p4 <- ggplot(ibru_cat_data, aes(x = time, y = predict_ven_p, group = ID, color = group_label)) +
  geom_line(linewidth = 0.4) +
  scale_color_manual(name = NULL, values = cat_colors_ibru) +
  labs(title = "Ibrutinib",
       subtitle = "Categorical Variables Effect",
       x = "Time (hours)",
       y = "Concentration (ng/mL)") +
  theme_border

ggsave(filename = file.path(output_dir, "ibru_categorical_effect.png"),
       plot = p4,
       width = 4,
       height = 4,
       dpi = 300)

print("所有图表已生成完成！")
print(paste("输出目录:", output_dir))