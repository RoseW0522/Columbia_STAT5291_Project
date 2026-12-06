#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
})

root <- normalizePath(dirname(commandArgs(trailingOnly = FALSE)[grep("--file=", commandArgs(trailingOnly = FALSE))] |> sub("--file=", "", x = _)))
clean_path <- file.path(root, "data/clean/nyc311_2026_ytd_closed_clean.csv")
fig_dir <- file.path(root, "figures")
table_dir <- file.path(root, "tables")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(table_dir, recursive = TRUE, showWarnings = FALSE)

d <- fread(clean_path, select = c("borough", "closure_time_days"))
d[, borough := factor(borough, levels = c("Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"))]
borough_cols <- c("Bronx"="#8C564B", "Brooklyn"="#4C78A8", "Manhattan"="#F58518", "Queens"="#54A24B", "Staten Island"="#B279A2")
theme_set(theme_minimal(base_size = 12))

ecdf_grid <- seq(0, 7, by = 0.025)
ccdf_grid <- exp(seq(log(1 / 24), log(310), length.out = 240))

curve_parts <- lapply(levels(d$borough), function(b) {
  x <- sort(d[borough == b, closure_time_days])
  data.table(
    borough = b,
    time_days = ecdf_grid,
    cumulative_probability = findInterval(ecdf_grid, x) / length(x)
  )
})
ecdf_df <- rbindlist(curve_parts)

tail_parts <- lapply(levels(d$borough), function(b) {
  x <- sort(d[borough == b, closure_time_days])
  z <- data.table(
    borough = b,
    time_days = ccdf_grid,
    survival_probability = 1 - findInterval(ccdf_grid, x) / length(x)
  )
  z[survival_probability > 0]
})
ccdf_df <- rbindlist(tail_parts)

p_ecdf <- ggplot(ecdf_df, aes(time_days, cumulative_probability, color = borough)) +
  geom_line(linewidth = 1.05) +
  geom_vline(xintercept = c(1, 3, 7), linetype = "dashed", color = "grey65", linewidth = .45) +
  scale_color_manual(values = borough_cols) +
  scale_x_continuous(breaks = 0:7, expand = expansion(mult = c(0, .01))) +
  scale_y_continuous(labels = function(x) paste0(round(100 * x), "%"), limits = c(0, 1)) +
  labs(
    title = "Cumulative Closure-Time Distribution in the First Seven Days",
    subtitle = "All closed records retained; curves show the share closed within each time threshold",
    x = "Closure time threshold (days)", y = "Cumulative share closed", color = "Borough"
  ) +
  theme(legend.position = "bottom", panel.grid.minor = element_blank())
ggsave(file.path(fig_dir, "closure_ecdf_0_7_days.png"), p_ecdf, width = 9, height = 5.4, dpi = 240)

p_ccdf <- ggplot(ccdf_df, aes(time_days, survival_probability, color = borough)) +
  geom_line(linewidth = 1.05) +
  scale_color_manual(values = borough_cols) +
  scale_x_log10(
    breaks = c(1/24, .25, 1, 3, 7, 14, 30, 60, 90, 180, 300),
    labels = c("1h", "6h", "1", "3", "7", "14", "30", "60", "90", "180", "300")
  ) +
  scale_y_log10(
    breaks = c(.5, .2, .1, .05, .02, .01, .005, .002, .001, .0005, .0002, .0001),
    labels = function(x) paste0(format(100 * x, trim = TRUE, scientific = FALSE), "%")
  ) +
  labs(
    title = "Upper-Tail Closure-Time Profile",
    subtitle = "Complementary cumulative distribution; both axes use logarithmic display scales",
    x = "Closure time threshold (days; log scale)", y = "Share taking longer than threshold (log scale)", color = "Borough"
  ) +
  theme(legend.position = "bottom", panel.grid.minor = element_blank())
ggsave(file.path(fig_dir, "closure_ccdf_long_tail.png"), p_ccdf, width = 9, height = 5.4, dpi = 240)

probs <- c(.25, .50, .75, .90, .95, .99)
quantile_df <- d[, as.list(quantile(closure_time_days, probs = probs, names = FALSE)), by = borough]
setnames(quantile_df, c("borough", paste0("q", probs * 100)))
quantile_long <- melt(quantile_df, id.vars = "borough", variable.name = "quantile", value.name = "days")
quantile_long[, percentile := as.numeric(sub("q", "", quantile))]
quantile_long[, panel := ifelse(percentile <= 75, "Central distribution", "Upper tail")]
write.csv(quantile_long, file.path(table_dir, "borough_quantile_profile.csv"), row.names = FALSE)

p_quantile <- ggplot(quantile_long, aes(percentile, days, color = borough, group = borough)) +
  geom_line(linewidth = .8) + geom_point(size = 2.4) +
  facet_wrap(~panel, scales = "free", nrow = 1) +
  scale_color_manual(values = borough_cols) +
  scale_x_continuous(breaks = probs * 100, labels = paste0("P", probs * 100)) +
  labs(
    title = "Borough Closure-Time Quantile Profiles",
    subtitle = "Separate panels prevent the upper tail from compressing the central distribution",
    x = "Distribution percentile", y = "Closure time (days)", color = "Borough"
  ) +
  theme(legend.position = "bottom", panel.grid.minor = element_blank())
ggsave(file.path(fig_dir, "closure_quantile_profiles.png"), p_quantile, width = 9, height = 5.4, dpi = 240)

threshold_defs <- data.table(
  threshold = c("Within 1 day", "Within 3 days", "Within 7 days", "Within 14 days", "Within 30 days", "Longer than 60 days"),
  order = 1:6
)
threshold_parts <- lapply(levels(d$borough), function(b) {
  x <- d[borough == b, closure_time_days]
  data.table(
    borough = b,
    threshold = threshold_defs$threshold,
    threshold_order = threshold_defs$order,
    proportion = c(mean(x <= 1), mean(x <= 3), mean(x <= 7), mean(x <= 14), mean(x <= 30), mean(x > 60))
  )
})
threshold_df <- rbindlist(threshold_parts)
threshold_df[, threshold := factor(threshold, levels = threshold_defs$threshold)]
write.csv(threshold_df, file.path(table_dir, "borough_threshold_proportions.csv"), row.names = FALSE)

p_heat <- ggplot(threshold_df, aes(threshold, borough, fill = proportion)) +
  geom_tile(color = "white", linewidth = 1) +
  geom_text(aes(label = sprintf("%.1f%%", 100 * proportion)), size = 3.6, fontface = "bold") +
  scale_fill_gradient(low = "#F1F6FA", high = "#2A628F", labels = function(x) paste0(round(100 * x), "%")) +
  labs(
    title = "Closure-Time Threshold Profile by Borough",
    subtitle = "Percentages use all closed analysis records",
    x = NULL, y = NULL, fill = "Share"
  ) +
  theme(
    panel.grid = element_blank(), axis.text.x = element_text(angle = 20, hjust = 1),
    legend.position = "right"
  )
ggsave(file.path(fig_dir, "closure_threshold_heatmap.png"), p_heat, width = 9, height = 4.8, dpi = 240)

d[, log1p_closure := log1p(closure_time_days)]
fit_log <- aov(log1p_closure ~ borough, data = d)
log_tab <- summary(fit_log)[[1]]
eta_log <- log_tab["borough", "Sum Sq"] / sum(log_tab[, "Sum Sq"])
welch_log <- oneway.test(log1p_closure ~ borough, data = d, var.equal = FALSE)
log_results <- data.frame(
  outcome = "log1p_closure_time_days",
  welch_F = as.numeric(welch_log$statistic),
  df1 = as.numeric(welch_log$parameter[1]),
  df2 = as.numeric(welch_log$parameter[2]),
  p_value = welch_log$p.value,
  eta_squared = eta_log
)
write.csv(log_results, file.path(table_dir, "log1p_sensitivity_analysis.csv"), row.names = FALSE)

cat(sprintf("Created four distribution views from %s complete records.\n", format(nrow(d), big.mark = ",")))
