library(ggplot2)
library(dplyr)
library(gridExtra)
library(tidyr)
library(patchwork)
library(ggsci)
scale_color_lancet() 
scale_fill_lancet()
drug_name <- "ibru"
time_unit <- "hours"
conc_unit <- "ng/mL"
dose_unit <- "mg"
abs_path <- paste0("/home/ubuntu/hanluyao/ibrutinib/new_pretrain")
# Read data (first 10000 rows)
data_path <- paste0(abs_path, "/log/rollout/RNN-model_size=M-log_id=0119_rollout_test_", drug_name, "/result/mode=valid_epoch=0.csv")
data <- read.csv(data_path, nrows = 30000)
my_colors <- c(pal_jco()(10)[1], pal_jco()(10)[3])
# Get all unique IDs
unique_ids <- unique(data$ID)
print(paste("Total unique IDs:", length(unique_ids)))

# Select 10 typical IDs (first 10 IDs)
#random select
set.seed(2024)  # For reproducibility; you can change or remove as needed
selected_ids <- sample(unique_ids, size=min(20, length(unique_ids)))
print(paste("Selected IDs:", paste(selected_ids, collapse = ", ")))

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
# Create plots for each ID
for (id in selected_ids) {
  # Filter data for current ID
  id_data <- data %>% filter(ID == id)
  id_data["duration"] <- 0.05
  # Prepare dosing data (only records with dose > 0)
  dose_data <- id_data %>% 
    filter(dose > 0) %>%
    select(time, dose, duration, dose_time) %>%
    distinct()
  
  # Prepare concentration data
  conc_data <- id_data %>%
    select(time, Cp, predict_ven_p) %>%
    arrange(time)
  
  # Calculate time range to align x-axis of both plots
  time_range <- range(c(conc_data$time, id_data$dose_time, id_data$dose_time + id_data$duration), na.rm = TRUE)
  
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
      scale_y_continuous(expand = c(0, 0)) +
      theme(plot.title = element_text(hjust = 0.5, size = 12),
            axis.text.x = element_blank(),
            axis.title.x = element_blank(),
            axis.ticks.x = element_blank(),
            axis.line.y = element_line(linetype = 'solid',linewidth=0.7),    
            # axis.ticks.y = element_blank(),       
            # axis.title.y = element_blank(),
            # axis.text.y = element_blank(),
            # axis.line.y = element_blank(),
            axis.line.x = element_blank(),
            #只保留左侧边框
            panel.border = element_blank())
  } else {
    stop(paste("No dosing data for ID:", id))
  }
  
  # Create concentration comparison plot
  # Convert data to long format for plotting multiple lines
  conc_long <- conc_data %>%
    pivot_longer(cols = c(Cp, predict_ven_p),
                 names_to = "Method",
                 values_to = "Concentration") %>%
    mutate(Method = ifelse(Method == "Cp", "PopPK", "Neural Network"))
  
  p2 <- ggplot(conc_long, aes(x = time, y = Concentration, color = Method, linetype = Method)) +
    geom_line(linewidth = 0.7) +
    labs(x = paste0("Time (", time_unit, ")"),
         y = paste0("Concentration (", conc_unit, ")"),
         color = "Method",
         linetype = "Method") +
    xlim(time_range) +
    # scale_color_jco() +
    scale_color_manual(values = my_colors) +
    scale_linetype_manual(values = c("Neural Network" = "solid","PopPK" = "dashed")) +
    theme_border+
    theme(legend.position = "None",
            axis.line.y = element_line(linetype = 'solid',linewidth=0.7)) 
  
  # Combine two plots (stacked vertically)
  combined_plot <- p1 + p2 + plot_layout(heights = c(0.5, 1.2))
  # Save plot
  output_dir <- "plot/figure2/H-K"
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
