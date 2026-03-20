# Figure 2C: AUC vs Dose comparison
# Left: Ibrutinib (linear relationship - small molecule)
# Right: Daratumumab (nonlinear TMDD relationship - large molecule)

library(ggplot2)
library(dplyr)
library(gridExtra)
library(ggsci)
theme_set(theme(text = element_text(family = "Arial")))
theme_border <- theme_classic()+
                theme(axis.text.x=element_text(color="black",face="bold",size=12),
                        axis.text.y=element_text(color="black",face="bold",size=12),
                        axis.title.y=element_text(color="black",face="bold",size=14),
                        axis.title.x=element_text(color="black",face="bold",size=14),
                        axis.line = element_blank(),
                        panel.border = element_rect(linetype = 'solid', linewidth = 1.0,fill = NA),
                        plot.margin = margin(0,0.1,0,0.1, unit = "cm"))
# Function to calculate AUC using trapezoidal rule
calculate_auc <- function(time, concentration) {
  # Remove any NA values
  valid_idx <- !is.na(concentration) & !is.na(time) & concentration >= 0
  time <- time[valid_idx]
  concentration <- concentration[valid_idx]
  
  if (length(time) < 2) return(NA)
  
  # Sort by time
  ord <- order(time)
  time <- time[ord]
  concentration <- concentration[ord]
  
  # Calculate AUC using trapezoidal rule
  n <- length(time)
  auc <- 0
  for (i in 2:n) {
    dt <- time[i] - time[i-1]
    avg_conc <- (concentration[i] + concentration[i-1]) / 2
    auc <- auc + avg_conc * dt
  }
  return(auc)
}

# Read Ibrutinib data
ibru_file <- "log/rollout/RNN-model_size=M-log_id=0119_rollout_test_ibru_dose/result/mode=valid_epoch=0.csv"
ibru_data <- read.csv(ibru_file, stringsAsFactors = FALSE)

# Read Daratumumab data
dara_file <- "log/rollout/RNN-model_size=M-log_id=0119_rollout_test_dara_dose/result/mode=valid_epoch=0.csv"
dara_data <- read.csv(dara_file, stringsAsFactors = FALSE)

# Process Ibrutinib data
# Each ID represents a unique dose level
# Calculate AUC only after the first dose administration
# Use the first row's dose value for each ID
ibru_auc_data <- ibru_data %>%
  group_by(ID) %>%
  mutate(
    first_dose_time = min(time[dose > 0], na.rm = TRUE)  # Find the time of first dose
  ) %>%
  filter(time >= first_dose_time) %>%  # Only keep data after first dose
  summarise(
    dose_value = first(dose),  # Get the dose value from the first row
    auc = calculate_auc(time, predict_ven_p),  # Calculate AUC from first dose to max(time)
    .groups = 'drop'
  ) %>%
  filter(!is.na(auc) & !is.infinite(auc) & !is.na(dose_value) & dose_value > 0 & auc > 0) %>%
  arrange(dose_value)  # Sort by dose for selecting first 3 points

# Process Daratumumab data
# Each ID represents a unique dose level
# Calculate AUC only after the first dose administration
# Use dose/WEIGHT as the actual dose
dara_auc_data <- dara_data %>%
  group_by(ID) %>%
  mutate(
    first_dose_time = min(time[dose > 0], na.rm = TRUE),  # Find the time of first dose
    weight = first(WEIGHT)  # Get weight for this ID
  ) %>%
  filter(time >= first_dose_time) %>%  # Only keep data after first dose
  summarise(
    dose_value = first(dose) / first(WEIGHT),  # Get dose/WEIGHT as the actual dose
    auc = calculate_auc(time, predict_ven_p),  # Calculate AUC from first dose to max(time)
    .groups = 'drop'
  ) %>%
  filter(!is.na(auc) & !is.infinite(auc) & !is.na(dose_value) & dose_value > 0 & auc > 0) %>%
  arrange(dose_value)  # Sort by dose for selecting first 3 points

# Prepare data for fitting (first 3 points)
ibru_fit_data <- ibru_auc_data %>% slice_head(n = 3)
dara_fit_data <- dara_auc_data %>% slice_head(n = 3)


# --- 准备工作：定义两个辅助函数用于提取公式 ---

# 1. 线性模型公式生成器 (y = kx + b)
get_linear_label <- function(df) {
  m <- lm(auc ~ dose_value, data = df)
  # 提取系数
  k <- coef(m)[2]
  b <- coef(m)[1]
  r2 <- summary(m)$r.squared
  # 构建 plotmath 表达式字符串
  sprintf("italic(y) == %.2f * italic(x) %s %.2f ~~ (italic(R)^2 == %.3f)", 
          k, ifelse(b >= 0, "+", ""), b, r2)
}

# 2. 幂律模型公式生成器 (y = a * x^b)
get_power_label <- function(df) {
  # 技巧：先用 log-log 线性回归估算初始值，防止 nls 报错
  m_init <- lm(log(auc) ~ log(dose_value), data = df)
  start_a <- exp(coef(m_init)[1])
  start_b <- coef(m_init)[2]
  
  # 运行 nls
  m <- nls(auc ~ a * dose_value^b, data = df, 
           start = list(a = start_a, b = start_b))
  
  # 提取系数
  a <- coef(m)["a"]
  b <- coef(m)["b"]
  
  # 计算伪 R2 (Pseudo-R2 for non-linear)
  RSS <- sum(residuals(m)^2)
  TSS <- sum((df$auc - mean(df$auc))^2)
  r2 <- 1 - (RSS/TSS)
  
  # 构建 plotmath 表达式
  sprintf("italic(y) == %.2f * italic(x)^%.2f ~~ (italic(R)^2 == %.3f)", 
          a, b, r2) # 中间的空字符串是为了占位，方便调整格式
}

# --- 开始绘图 ---

# 1. 左图：Ibrutinib (线性)
# 先计算标签
label_left <- get_linear_label(ibru_auc_data)
color1 <- pal_jco()(10)[1] # 蓝色

p_left <- ggplot(ibru_auc_data, aes(x = dose_value, y = auc)) +
  geom_point(size = 3, color = color1, alpha = 0.7) +
  geom_smooth(method = "lm", color = color1, fill = color1, alpha = 0.15) +
  labs(title = "Ibrutinib (Small Molecule)",
       subtitle = "Linear PK Characteristics",
       x = "Dose (mg)", y = "AUC (ng·h/mL)") +
  # parse = TRUE 是关键，它能把字符串渲染成数学公式
  annotate("text", x = min(ibru_auc_data$dose_value), y = max(ibru_auc_data$auc), 
           label = label_left, parse = TRUE, 
           hjust = 0, vjust = 1, size = 4, family = "serif")+ # serif字体更像公式
  theme_border
# 2. 右图：Daratumumab (非线性)
# 先计算标签
label_right <- get_power_label(dara_auc_data)
color2 <- pal_jco()(10)[4] # 灰色/绿色

p_right <- ggplot(dara_auc_data, aes(x = dose_value, y = auc)) +
  geom_point(size = 3, color = color2, alpha = 0.7) +
  # 这里必须用 nls 画线，以匹配公式
  geom_smooth(method = "nls", formula = y ~ a * x^b, 
              method.args = list(start = list(a = 1, b = 1.5)), # 这里的start值会被自动优化
              color = color2, fill = color2, se = FALSE) + 
  labs(title = "Daratumumab (Large Molecule)",
       subtitle = "Non-linear PK Characteristics(TMDD)",
       x = "Dose (mg/kg)", y = "AUC (mg·h/L)") +
  annotate("text", x = min(dara_auc_data$dose_value), y = max(dara_auc_data$auc), 
           label = label_right, parse = TRUE, 
           hjust = 0, vjust = 1, size = 4, family = "serif")+
  theme_border
# Combine plots side by side
p_combined <- grid.arrange(p_left, p_right, ncol = 2)

# Save plot
ggsave("plot/figure2/C/figure2C.png", p_combined, width = 8, height = 4, dpi = 300)

print("Figure 2C saved to plot/figure2/C/figure2C.png")
print(paste("Ibrutinib: Found", nrow(ibru_auc_data), "dose-AUC pairs"))
print(paste("Daratumumab: Found", nrow(dara_auc_data), "dose-AUC pairs"))
