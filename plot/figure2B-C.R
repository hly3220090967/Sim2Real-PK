# Figure 2B-C: Training progress comparison for Ibrutinib and Daratumumab
# Plot validation and training rollout_loss vs epoch for schedule and two-stage-adaptive modes

library(ggplot2)
library(dplyr)
library(ggsci)
library(grid)
library(gridExtra)

# Get colors from ggsci palette
colors <- pal_jco()(10)
color_ibru <- colors[1]  # Blue
color_dara <- colors[4]  # Green/Gray

theme_set(theme(text = element_text(family = "Arial")))
theme_border <- theme_classic() +
  theme(axis.text.x = element_text(color = "black", face = "bold", size = 12),
        axis.text.y = element_text(color = "black", face = "bold", size = 12),
        axis.title.y = element_text(color = "black", face = "bold", size = 14),
        axis.title.x = element_text(color = "black", face = "bold", size = 14),
        axis.line = element_blank(),
        panel.border = element_rect(linetype = 'solid', linewidth = 1.0, fill = NA),
        plot.margin = margin(0, 0.1, 0, 0.1, unit = "cm"),
        legend.position = c(0.98, 0.98),
        legend.justification = c(1, 1),
        legend.title = element_blank(),
        legend.text = element_text(size = 12, face = "bold"))

# Function to create plot for a drug
create_plot <- function(schedule_file, new_mode_file, color, drug_name) {
  # Read CSV files
  schedule_data <- read.csv(schedule_file, stringsAsFactors = FALSE)
  new_mode_data <- read.csv(new_mode_file, stringsAsFactors = FALSE)
  
  # Extract epoch, validation rollout_loss, and training rollout_loss
  schedule_valid <- schedule_data %>%
    select(epoch, rollout_loss) %>%
    mutate(mode = "schedule", dataset = "validation") %>%
    rename(loss = rollout_loss)
  
  schedule_train <- schedule_data %>%
    select(epoch, `train.obs_loss`) %>%
    mutate(mode = "schedule", dataset = "training") %>%
    rename(loss = `train.obs_loss`)
  
  new_mode_valid <- new_mode_data %>%
    select(epoch, rollout_loss) %>%
    mutate(mode = "two-stage-adaptive", dataset = "validation") %>%
    rename(loss = rollout_loss)
  
  new_mode_train <- new_mode_data %>%
    select(epoch, `train.obs_loss`) %>%
    mutate(mode = "two-stage-adaptive", dataset = "training") %>%
    rename(loss = `train.obs_loss`)
  
  # Combine all data
  combined_data <- rbind(schedule_valid, schedule_train, new_mode_valid, new_mode_train)
  
  # Remove any rows with NA values and filter epoch >= 1
  combined_data <- combined_data %>%
    filter(!is.na(epoch) & !is.na(loss)) %>%
    filter(epoch >= 1)
  
  # Set factor levels for mode and dataset
  combined_data$mode <- factor(combined_data$mode, 
                               levels = c("schedule", "two-stage-adaptive"))
  combined_data$dataset <- factor(combined_data$dataset,
                                 levels = c("validation", "training"))
  
  # Prepare data for inset plot (only two-stage-adaptive)
  outset_data <- combined_data %>%
    filter(mode == "two-stage-adaptive")
  inset_data <- combined_data %>%
    filter(mode == "schedule")
  
  # Create inset plot (subplot for schedule only)
  theme_inset <- theme_classic() +
    theme(axis.text.x = element_text(color = "black", size = 10),
          axis.text.y = element_text(color = "black", size = 10),
          axis.title.y = element_text(color = "black", size = 12),
          axis.title.x = element_text(color = "black", size = 12),
          axis.line = element_blank(),
          panel.border = element_rect(linetype = 'solid', linewidth = 0.8, fill = NA),
          plot.margin = margin(0, 0.2, 0, 0.2, unit = "cm"),
          legend.position = "none",
          plot.background = element_rect(fill = "white", color = "black", linewidth = 0))
  
  p_inset <- ggplot(inset_data, aes(x = epoch, y = loss, linetype = dataset)) +
    geom_line(linewidth = 0.8, alpha = 0.8, color = color) +
    scale_linetype_manual(values = c("validation" = "solid", "training" = "dotdash")) +
    labs(title = "Training by schedule", x = "Epoch", y = "Rollout Loss") +
    theme_inset 
  
  # Calculate ranges for positioning inset
  x_range <- range(outset_data$epoch, na.rm = TRUE)
  y_range <- range(outset_data$loss, na.rm = TRUE)
  x_span <- diff(x_range)
  y_span <- diff(y_range)
  
  # Create the main plot
  p_main <- ggplot(outset_data, aes(x = epoch, y = loss, color = mode, linetype = dataset)) +
    geom_line(linewidth = 1.2, alpha = 0.8, color = color) +
    scale_linetype_manual(values = c("validation" = "solid", "training" = "dotdash"),
                         labels = c("validation" = "validation",
                                   "training" = "training")) +
    labs(title = paste0(drug_name, " - Training by two-stage adaptive"),
         x = "Epoch",
         y = "Rollout Loss",
         color = "Mode",
         linetype = "Dataset") +
    theme_border +
    theme(legend.key.width = unit(1, "cm"))
  
  # Add inset plot to main plot
  p <- p_main +
    annotation_custom(
      grob = ggplotGrob(p_inset),
      xmin = x_range[2] - x_span * 0.75,
      xmax = x_range[2] - x_span * 0.2,
      ymin = y_range[2] - y_span * 0.8,
      ymax = y_range[2] + y_span * 0.02
    )
  
  return(p)
}

# Create plot for Ibrutinib
ibru_schedule_file <- "log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_ibru_schedule/record/model_training_progress.csv"
ibru_new_mode_file <- "log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_ibru_new_mode/record/model_training_progress.csv"
p_ibru <- create_plot(ibru_schedule_file, ibru_new_mode_file, color_ibru, "Ibrutinib")

# Create plot for Daratumumab
dara_schedule_file <- "log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_dara_schedule/record/model_training_progress.csv"
dara_new_mode_file <- "log/pretrain/RNN-model_size=M-log_id=0115_pretrain_M_dara_new_mode/record/model_training_progress.csv"
p_dara <- create_plot(dara_schedule_file, dara_new_mode_file, color_dara, "Daratumumab")

# Combine plots vertically
p_combined <- grid.arrange(p_ibru, p_dara, ncol = 1, heights = c(1, 1))

# Save combined plot
ggsave("plot/figure2/B-C/figure2B-C.png", p_combined, width = 8, height = 7, dpi = 300)

print("Figure 2B-C saved to plot/figure2/B-C/figure2B-C.png")
