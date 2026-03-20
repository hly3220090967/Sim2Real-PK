# Merge Figure4A and Figure4B horizontally with aligned x-axes.
# Does not modify Figure4A.R or Figure4B.R; sources them and combines their plots.
# Run from project root.

library(patchwork)

# Run from project root (parent of plot/)
if (basename(getwd()) == "plot") setwd("..")

# Build and save Figure4A (also writes plot/figure4/Figure4A.png)
source("plot/Figure4A.R")
pA <- p

# Build and save Figure4B (also writes plot/figure4/Figure4B.png)
source("plot/Figure4B.R")
pB <- p

# Horizontal layout with x-axes aligned
p_combined <- pA + pB +
  plot_layout(ncol = 2, widths = c(1, 1))

out_dir <- "plot/figure4"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
ggsave(
  file.path(out_dir, "Figure4AB.png"),
  plot = p_combined,
  width = 14,
  height = 5,
  dpi = 300
)
message("Saved plot/figure4/Figure4AB.png")
