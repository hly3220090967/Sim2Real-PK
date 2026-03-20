# GOF (Goodness of Fit) Plot for PK Predictions
# Comparing PopPK, RNN epoch 0 (pretrain), and RNN epoch 300 (finetune)

library(ggplot2)
library(dplyr)
library(gridExtra)
library(grid)
library(scales)
library(ggsci)

# Set working directory (adjust as needed)
setwd("/home/ubuntu/hanluyao/ibrutinib/new_pretrain")
# drug_name <- "ibru"
# color_pa <- pal_jco()(10)[1]
# min_val <- 0.01
# max_val <- 3000
# result_dir <- "evaluate/outer_0119_ibru_pop_highdim_256_cmax0.02_lr0.0005"  # Update this path

drug_name <- "dara"
color_pa <- pal_jco()(10)[4]
min_val <- 0.001
max_val <- 1500
result_dir <- "evaluate/outer_0119_dara_pop_highdim_256_cmax0.1_lr0.0005"

poppk_data <- read.csv(paste0(result_dir, "/poppk_plot_data.csv"))
nn_epoch0_data <- read.csv(paste0(result_dir, "/nn_plot_data_epoch_0.csv"))
nn_epoch300_data <- read.csv(paste0(result_dir, "/nn_plot_data_epoch_300.csv"))

# Filter out tmax metrics
poppk_data <- poppk_data %>% filter(!grepl("tmax", metrics, ignore.case = TRUE))
nn_epoch0_data <- nn_epoch0_data %>% filter(!grepl("tmax", metrics, ignore.case = TRUE))
nn_epoch300_data <- nn_epoch300_data %>% filter(!grepl("tmax", metrics, ignore.case = TRUE))
if (drug_name == "dara"){
  poppk_data <- poppk_data %>% filter(!grepl("first", metrics, ignore.case = TRUE))
  nn_epoch0_data <- nn_epoch0_data %>% filter(!grepl("first", metrics, ignore.case = TRUE))
  nn_epoch300_data <- nn_epoch300_data %>% filter(!grepl("first", metrics, ignore.case = TRUE))
}
theme_border <- theme(axis.text.x=element_text(color="black",face="bold",size=12),
                        axis.text.y=element_text(color="black",face="bold",size=12),
                        axis.title.y=element_text(color="black",face="bold",size=14),
                        axis.title.x=element_text(color="black",face="bold",size=14),
                        panel.border = element_rect(linetype = 'solid', linewidth = 1.0,fill = NA),
                        plot.margin = margin(0,0.1,0,0.1, unit = "cm"))

# Function to process AUC metrics (divide by 24)
process_auc_data <- function(data) {
  # Find rows with AUC metrics
  auc_rows <- grepl("auc", data$metrics, ignore.case = TRUE)
  if (sum(auc_rows) > 0) {
    # Divide true and pred by 24 for AUC metrics
    data$true[auc_rows] <- data$true[auc_rows] / 24
    data$pred[auc_rows] <- data$pred[auc_rows] / 24
  }
  return(data)
}

# Process AUC data for all datasets
poppk_data <- process_auc_data(poppk_data)
nn_epoch0_data <- process_auc_data(nn_epoch0_data)
nn_epoch300_data <- process_auc_data(nn_epoch300_data)

# Define shape mapping for different metrics
# Create a function to determine shape based on metric name
get_shape <- function(metric) {
  if (grepl("auc", metric, ignore.case = TRUE)) {
    return(22)  # 方块
  } else if (grepl("cmax", metric, ignore.case = TRUE)) {
    return(23)  # 菱形
  } else if (grepl("cmin", metric, ignore.case = TRUE)) {
    return(24)  # 三角形
  } else {
    return(16)  # filled circle (default)
  }
}

# Define colors for y and y_ss
# y_ss should be more vibrant/bright
color_y <- "#666666"      # 灰色 for y
color_y_ss <- "#000000"   # 黑色 for y_ss (more vibrant)

if (drug_name == "ibru"){
  upper <- 1.5
  lower <- 0.5
  metric <- "F50"} else{
  upper <- 1.2
  lower <- 0.8
  metric <- "F20"
}
# Function to compute F20: proportion of predictions within 80-120% of true
compute_f20 <- function(data) {
  d <- data %>% filter(true > 0 & pred > 0 & is.finite(true) & is.finite(pred))
  if (nrow(d) == 0) return(NA)
  within <- (d$pred >= lower * d$true) & (d$pred <= upper * d$true)
  round(100 * sum(within) / nrow(d), 1)
}

# Function to create GOF plot
create_gof_plot <- function(data, title) {
  # Separate y and y_ss data
  y_data <- data %>% filter(metrics == "y")
  y_ss_data <- data %>% filter(metrics == "y_ss")
  other_data <- data %>% filter(metrics != "y" & metrics != "y_ss")
  
  # Compute F20 for all plotted data (all metrics)
  f20 <- compute_f20(data)
  title_with_f20 <- if (is.na(f20)) title else paste0(title, " (", metric, " = ", f20, "%)")
  
  # Classify metrics: group all AUC metrics into one class
  if (nrow(other_data) > 0) {
    # Create a metric_class column to group AUC metrics
    other_data <- other_data %>%
      mutate(metric_class = case_when(
        grepl("auc", metrics, ignore.case = TRUE) ~ "auc",
        grepl("cmax", metrics, ignore.case = TRUE) ~ "cmax",
        grepl("cmin", metrics, ignore.case = TRUE) ~ "cmin",
        TRUE ~ metrics
      ))
    
    # Get unique metric classes for shape mapping
    unique_classes <- unique(other_data$metric_class)
    shape_mapping <- setNames(sapply(unique_classes, get_shape), unique_classes)
  } else {
    shape_mapping <- c()
  }
  

  # # Data for 80-120% band: polygon between y = 0.8*x and y = 1.2*x
  # x_band <- seq(min_val, max_val*1.5, length.out = 400)
  # band_df <- data.frame(
  #   x = c(x_band, rev(x_band)),
  #   y = c(0.8 * x_band, rev(1.2 * x_band))
  # )
  # #band_df中缺少了一部分x和y在1200-1500内随机组合的数值，应该补上这部分
  # x_band_missing <- sample(1200:1500, 3000, replace = TRUE)
  # y_band_missing <- sample(1200:1500, 3000, replace = TRUE)
  # band_df_missing <- data.frame(
  #   x = x_band_missing,
  #   y = y_band_missing
  # )
  # band_df <- rbind(band_df, band_df_missing)
  
  # 80% and 120% abline params (log vs linear scale)
  use_log <- (drug_name == "ibru")
  if (use_log) {
    abline_lo <- list(slope = 1, intercept = log10(lower))
    abline_hi <- list(slope = 1, intercept = log10(upper))
  } else {
    abline_lo <- list(slope = lower, intercept = 0)
    abline_hi <- list(slope = upper, intercept = 0)
  }
  
  # Create base plot
  p <- ggplot() +
    theme_bw() +
    theme(
      plot.title = element_text(hjust = 0.5, size = 14, face = "bold"),
      panel.grid.minor = element_blank(),
      legend.position = "None",
      legend.title = element_text(size = 9),
      legend.text = element_text(size = 8),
      axis.text = element_text(size = 10),
      axis.title = element_text(size = 11)
    ) +
    labs(
      x = "Observed",
      y = "Predicted",
      title = title_with_f20
    ) +
      # Diagonal reference line (y=x)
      geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "gray50", linewidth = 0.8)
  
  # Add y data points (base layer, less vibrant)
  # Filter out non-positive values for log scale
  if (nrow(y_data) > 0) {
    y_data_filtered <- y_data %>% filter(true > 0 & pred > 0 & is.finite(true) & is.finite(pred))
    if (nrow(y_data_filtered) > 0) {
      p <- p + geom_point(
        data = y_data_filtered,
        aes(x = true, y = pred, color = "y"),
        shape = 16,
        alpha = 0.8,
        size = 1.2
      )
    }
  }
  
  # Add y_ss data points (overlay, more vibrant)
  if (nrow(y_ss_data) > 0) {
    y_ss_data_filtered <- y_ss_data %>% filter(true > 0 & pred > 0 & is.finite(true) & is.finite(pred))
    if (nrow(y_ss_data_filtered) > 0) {
      p <- p + geom_point(
        data = y_ss_data_filtered,
        aes(x = true, y = pred, color = "y_ss"),
        shape = 16,
        alpha = 0.8,
        size = 1.2
      )
    }
  }
  
  # Add color scale for y and y_ss
  # Check if filtered data exists
  y_data_exists <- nrow(y_data) > 0 && nrow(y_data %>% filter(true > 0 & pred > 0 & is.finite(true) & is.finite(pred))) > 0
  y_ss_data_exists <- nrow(y_ss_data) > 0 && nrow(y_ss_data %>% filter(true > 0 & pred > 0 & is.finite(true) & is.finite(pred))) > 0
  
  if (y_data_exists || y_ss_data_exists) {
    color_vals <- c()
    color_labels <- c()
    if (y_data_exists) {
      color_vals <- c(color_vals, "y" = color_y)
      color_labels <- c(color_labels, "y" = "y (concentration)")
    }
    if (y_ss_data_exists) {
      color_vals <- c(color_vals, "y_ss" = color_y_ss)
      color_labels <- c(color_labels, "y_ss" = "y_ss (steady-state)")
    }
    
    if (length(color_vals) > 0) {
      p <- p + scale_color_manual(
        name = "Concentration",
        values = color_vals,
        labels = color_labels,
        guide = guide_legend(override.aes = list(shape = 16, alpha = 0.7, size = 1.5))
      )
    }
  }
  
  # Add other metrics with different shapes
  # Filter out non-positive values for log scale
  if (nrow(other_data) > 0 && length(shape_mapping) > 0) {
    other_data_filtered <- other_data %>% filter(true > 0 & pred > 0 & is.finite(true) & is.finite(pred))
    if (nrow(other_data_filtered) > 0) {
      # Get unique classes from filtered data for labels
      unique_classes_filtered <- unique(other_data_filtered$metric_class)
      
      # Create labels for shape legend
      shape_labels <- setNames(
        sapply(unique_classes_filtered, function(x) {
          if (x == "auc") return("AUC")
          if (x == "cmax") return("Cmax")
          if (x == "cmin") return("Cmin")
          return(x)  # Keep original name for other metrics
        }),
        unique_classes_filtered
      )
      
      p <- p + geom_point(
        data = other_data_filtered,
        aes(x = true, y = pred, shape = metric_class),
        color = color_pa,
        alpha = 0.7,
        size = 1.2
      ) +
      scale_shape_manual(
        name = "PK Metrics",
        values = shape_mapping[names(shape_mapping) %in% unique_classes_filtered],
        labels = shape_labels,
        guide = guide_legend(override.aes = list(color = color_pa, alpha = 0.7, size = 1.2))
      )+

      # 80% and 120% auxiliary lines
      geom_abline(slope = abline_lo$slope, intercept = abline_lo$intercept, linetype = "dotted", color = "gray40", linewidth = 0.6) +
      geom_abline(slope = abline_hi$slope, intercept = abline_hi$intercept, linetype = "dotted", color = "gray40", linewidth = 0.6) 
    }
  }
  
  # Apply log scale to both axes (min_val, max_val already set above)
  if (drug_name == "ibru") {
    p <- p + scale_x_log10(
      limits = c(min_val, max_val),
      labels = scales::trans_format("log10", scales::math_format(10^.x))
    ) +
    scale_y_log10(
      limits = c(min_val, max_val),
      labels = scales::trans_format("log10", scales::math_format(10^.x))
    )
  }
  else{
    p <- p + scale_x_continuous(
      limits = c(min_val, max_val)
    ) +
    scale_y_continuous(
      limits = c(min_val, max_val)
    )
  }
  # Fixed limits for log scale (used for F20 band and axes)

  x_seq <- seq(min_val, max_val*1.5, length.out = 1000)

  # 2. 构建 ribbon 数据框
  # ymin 是 0.8倍 (下界), ymax 是 1.2倍 (上界)
  band_data <- data.frame(
    x = x_seq,
    ymin = 0.8 * x_seq,
    ymax = 1.2 * x_seq
  )
  #对于band_df中x值和y值一旦其中有一个大于max_val就删除那一行
  # band_df_filter <- band_df %>% filter(!(x > max_val | y > max_val))
  
  p <- p + theme_border 
  # Set equal aspect ratio
  p <- p + coord_fixed(ratio = 1)
  # p <- p + geom_ribbon(data = band_data, aes(x = x, ymin = ymin, ymax = ymax), fill = "gray95", alpha = 1, color = NA)
  #如果title是finetune的画就把图例放在右边
  # if (title == "Finetune") {
  #   p <- p + theme(legend.position = "right")
  # }
  return(p)
}

# Create plots for each model
plot_poppk <- create_gof_plot(poppk_data, "PopPK")
plot_epoch0 <- create_gof_plot(nn_epoch0_data, "Pretrain")
plot_epoch300 <- create_gof_plot(nn_epoch300_data, "Finetune")

# Combine plots horizontally
combined_plot <- grid.arrange(
  plot_poppk,
  plot_epoch0,
  plot_epoch300,
  ncol = 3,
  widths = c(1, 1, 1)
)

# Save the plot
output_dir <- "plot/figure3/A"
ggsave(
  filename = paste0(output_dir, "/Figure3A_GOF", drug_name ,".png"),
  plot = combined_plot,
  width = 12,
  height = 4,
  dpi = 300,
  bg = "white"
)

print("GOF plot saved successfully!")

# ============================================================================
# CWRES vs Concentration Plot
# ============================================================================

# Function to calculate CWRES (Conditional Weighted Residuals)
# CWRES = (Observed - Predicted) / Predicted
calculate_cwres <- function(data) {
  data <- data %>%
    mutate(
      cwres = (true - pred) / pred,
      concentration = true  # Use observed concentration as x-axis
    ) %>%
    filter(is.finite(cwres) & is.finite(concentration) & concentration > 0)
  return(data)
}

# Calculate CWRES for all datasets
poppk_cwres <- calculate_cwres(poppk_data)
nn_epoch0_cwres <- calculate_cwres(nn_epoch0_data)
nn_epoch300_cwres <- calculate_cwres(nn_epoch300_data)

# Function to create CWRES plot
create_cwres_plot <- function(data, title) {
  # Filter data: only use y metric (concentration points)
  y_data <- data %>% filter(metrics == "y")
  
  if (nrow(y_data) == 0) {
    return(NULL)
  }
  
  # Filter valid data points
  y_data_filtered <- y_data %>% filter(concentration > 0 & is.finite(cwres))
  
  if (nrow(y_data_filtered) == 0) {
    return(NULL)
  }
  
  # Create base plot
  p <- ggplot() +
    theme_bw() +
    theme_border +
    theme(
      plot.title = element_text(hjust = 0.5, size = 12, face = "bold"),
      panel.grid.minor = element_blank(),
      legend.position = "None"
    ) +
    labs(
      x = "Concentration",
      y = "CWRES",
      title = title
    ) +
    # Add horizontal reference lines at -2, 0, and 2
    geom_hline(yintercept = 0, linetype = "solid", color = "black", linewidth = 0.8) +
    geom_hline(yintercept = -2, linetype = "dashed", color = "gray50", linewidth = 0.6) +
    geom_hline(yintercept = 2, linetype = "dashed", color = "gray50", linewidth = 0.6)
  
  # Add y data points
  p <- p + geom_point(
    data = y_data_filtered,
    aes(x = concentration, y = cwres),
    color = color_y,
    shape = 16,
    alpha = 0.6,
    size = 1.5
  )
  
  # Set y-axis limits to show [-3, 3] range for better visualization
  p <- p + ylim(-6, 6)
  
  # Use log scale for x-axis (concentration)
  conc_values <- y_data_filtered$concentration
  if (length(conc_values) > 0) {
    min_conc <- min(conc_values, na.rm = TRUE)
    max_conc <- max(conc_values, na.rm = TRUE)
    min_conc <- max(0.001, min_conc * 0.7)
    max_conc <- max_conc * 1.3
    
    p <- p + scale_x_log10(
      limits = c(min_conc, max_conc),
      labels = scales::trans_format("log10", scales::math_format(10^.x))
    )
    p <- p + theme_border
  }
  
  return(p)
}

# Create CWRES plots for each model
cwres_plot_poppk <- create_cwres_plot(poppk_cwres, "PopPK")
cwres_plot_epoch0 <- create_cwres_plot(nn_epoch0_cwres, "Pretrain")
cwres_plot_epoch300 <- create_cwres_plot(nn_epoch300_cwres, "Finetune")

# Combine CWRES plots horizontally
if (!is.null(cwres_plot_poppk) && !is.null(cwres_plot_epoch0) && !is.null(cwres_plot_epoch300)) {
  combined_cwres_plot <- grid.arrange(
    cwres_plot_poppk,
    cwres_plot_epoch0,
    cwres_plot_epoch300,
    ncol = 3,
    widths = c(1, 1, 1)
  )
  
  # Save the CWRES plot
  ggsave(
    filename = paste0(output_dir, "/Figure3A_CWRES", drug_name ,".png"),
    plot = combined_cwres_plot,
    width = 12,
    height = 4,
    dpi = 300,
    bg = "white"
  )
  
  print("CWRES plot saved successfully!")
} else {
  print("Warning: Some CWRES plots are NULL, skipping combined plot.")
}
