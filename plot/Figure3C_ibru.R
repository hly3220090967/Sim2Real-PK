library(ggplot2)
library(dplyr)
library(gridExtra)
library(tidyr)
library(patchwork)
library(ggsci)

drug_name <- "ibru"
time_unit <- "hours"
conc_unit <- "ng/mL"
dose_unit <- "mg"
abs_path <- paste0("/home/ubuntu/hanluyao/ibrutinib/new_pretrain")

# Read popPK data
pop_data_path <- paste0(abs_path, "/evaluate/outer_0119_", drug_name,"_pop_highdim_256_cmax0.02_lr0.0005/ind_curve_pop.csv")
pop_data <- read.csv(pop_data_path) %>%
  mutate(ID = as.numeric(ID))

# Read finetune (NN) data - only keep metrics == "y" for time series
nn_data_path <- paste0(abs_path, "/evaluate/outer_0119_", drug_name,"_pop_highdim_256_cmax0.02_lr0.0005/ind_curve_nn_epoch_300.csv")
nn_data <- read.csv(nn_data_path) %>%
  mutate(ID = as.numeric(ID)) %>%
  select(ID, time, predict_ven_p, Cp) %>%
  rename(pred_nn = predict_ven_p, true_nn = Cp)

# Filter pop data for validation set (fold == 0)
pop_data <- pop_data %>%
  select(ID, time, predict_ven_p, Cp) %>%
  rename(pred_pop = predict_ven_p, true_pop = Cp)

# Merge data by ID and time
merged_data <- pop_data %>%
  full_join(nn_data, by = c("ID", "time")) %>%
  # Use true_pop as the true value (they should be the same)
  mutate(true_value = true_nn) %>%
  arrange(ID, time)

# Read dose data from all_data.csv
dose_data_path <- paste0(abs_path, "/data/",drug_name,"/finetune_data/all_data.csv")
dose_data_raw <- read.csv(dose_data_path) %>%
  mutate(ID = as.numeric(ID)) %>%
  select(ID, time, dose_time, dose) %>%
  filter(!is.na(dose_time), !is.na(dose)) %>%
  distinct()

# Merge dose data with merged_data by ID
merged_data <- merged_data %>%
  left_join(dose_data_raw, by = c("ID", "time"))

write.csv(merged_data,"plot/figure3/C/plot_dara.csv")
# Get all unique IDs in validation set
unique_ids <- unique(merged_data$ID)
print(paste("Total unique IDs:", length(unique_ids)))

# Set Arial font for all text
theme_set(theme(text = element_text(family = "Arial")))
theme_border <- theme_classic()+
                theme(axis.text.x=element_text(color="black",face="bold",size=12),
                        axis.text.y=element_text(color="black",face="bold",size=12),
                        axis.title.y=element_text(color="black",face="bold",size=14),
                        axis.title.x=element_text(color="black",face="bold",size=14),
                        axis.line = element_blank(),
                        panel.border = element_rect(linetype = 'solid', size = 1.0,fill = NA),
                        plot.margin = margin(0,0.1,0,0.1, unit = "cm"))

my_colors <- c(pal_jco()(10)[3], pal_jco()(10)[1], "black")

# Create plots for each ID
for (id in unique_ids) {
  # Filter data for current ID
  id_data <- merged_data %>% 
    filter(ID == id) %>% 
    arrange(time)
  
  if (nrow(id_data) == 0) {
    next
  }
  
  # Prepare dosing data (only records with dose > 0)
  id_data["duration"] <- 0.05
  dose_data <- id_data %>% 
    filter(dose > 0) %>%
    select(time, dose, duration, dose_time) %>%
    distinct()
  
  # Prepare data for plotting
  # True values (points)
  true_data <- id_data %>%
    select(time, true_value) %>%
    filter(!is.na(true_value))
  
  # PopPK predictions (line)
  pop_data_plot <- id_data %>%
    select(time, pred_pop) %>%
    filter(!is.na(pred_pop)) %>%
    arrange(time)
  
  # NN predictions (line)
  nn_data_plot <- id_data %>%
    select(time, pred_nn) %>%
    filter(!is.na(pred_nn)) %>%
    arrange(time)
  
  # Calculate time range to align x-axis of both plots
  if (nrow(dose_data) > 0) {
    time_range <- range(c(id_data$time, dose_data$time, dose_data$time + dose_data$duration), na.rm = TRUE)
  } else {
    time_range <- range(id_data$time, na.rm = TRUE)
  }
  
  # Create dosing plot
  if (nrow(dose_data) > 0) {
    # Calculate start and end positions for each bar
    dose_data <- dose_data %>%
      mutate(
        x_start = time,
        x_end = time + duration,
        y_start = 0,
        y_end = dose
      )
    
    p1 <- ggplot() +
      geom_rect(data = dose_data, 
                aes(xmin = x_start, xmax = x_end, 
                    ymin = y_start, ymax = y_end),
                fill = "steelblue", alpha = 0.7, color = "black", size = 0.3) +
      labs(x = "",
           y = paste0("Dose (", dose_unit, ")")) +
      xlim(time_range) +
      theme_border +
      scale_y_continuous(expand = c(0, 0),
                         labels = function(x) ifelse(x == 0, "", x)) +
      theme(plot.title = element_text(hjust = 0.5, size = 12),
            axis.text.x = element_blank(),
            axis.title.x = element_blank(),
            axis.ticks.x = element_blank(),
            axis.line.y = element_line(linetype = 'solid',linewidth=0.7),    
            axis.line.x = element_blank(),
            panel.border = element_blank())
  } else {
    # If no dosing data, create empty plot
    p1 <- ggplot() +
      labs(x = "",
           y = paste0("Dose (", dose_unit, ")")) +
      xlim(time_range) +
      theme_border +
      scale_y_continuous(expand = c(0, 0),
                         labels = function(x) ifelse(x == 0, "", x)) +
      theme(plot.title = element_text(hjust = 0.5, size = 12),
            axis.text.x = element_blank(),
            axis.title.x = element_blank(),
            axis.ticks.x = element_blank(),
            axis.line.y = element_line(linetype = 'solid',linewidth=0.7),    
            axis.line.x = element_blank(),
            panel.border = element_blank())
  }
  
  # Create concentration comparison plot
  p2 <- ggplot() +
    # True values as points
    geom_point(data = true_data, 
               aes(x = time, y = true_value), 
               color = "black", 
               size = 1.5, 
               alpha = 0.7) +
    # PopPK predictions as line
    geom_line(data = pop_data_plot, 
              aes(x = time, y = pred_pop, color = "PopPK"), 
              linewidth = 0.7, 
              linetype = "dashed") +
    # NN predictions as line
    geom_line(data = nn_data_plot, 
              aes(x = time, y = pred_nn, color = "Fine-tune"), 
              linewidth = 0.7, 
              linetype = "solid") +
    labs(x = paste0("Time (", time_unit, ")"),
         y = paste0("Concentration (", conc_unit, ")"),
         color = "Method") +
    xlim(time_range) +
    scale_color_manual(values = c("PopPK" = my_colors[1], "Fine-tune" = my_colors[2], "True" = "black"),
                       breaks = c("PopPK", "Fine-tune")) +
    theme_border +
    theme(legend.position = "None",
          axis.line.y = element_line(linetype = 'solid', linewidth = 0.7),
          legend.text = element_text(size = 12, face = "bold"),
          legend.title = element_text(size = 12, face = "bold"))
  
  # Combine two plots (stacked vertically)
  combined_plot <- p1 + p2 + plot_layout(heights = c(0.5, 1.2))
  
  # Save plot
  output_dir <- "plot/figure3/C"
  if (!dir.exists(output_dir)) {
    dir.create(output_dir, recursive = TRUE)
  }
  
  ggsave(filename = file.path(output_dir, paste0(drug_name, "_ID_", id, "_plot.png")),
         plot = combined_plot,
         width = 6,
         height = 4,
         dpi = 300)
  
  print(paste("Saved plot for ID", id))
}

print("All plots generated successfully!")
