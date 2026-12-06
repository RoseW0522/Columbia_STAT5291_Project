#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
})

root <- normalizePath(dirname(commandArgs(trailingOnly = FALSE)[grep("--file=", commandArgs(trailingOnly = FALSE))] |> sub("--file=", "", x = _)))
raw_path <- file.path(root, "data/raw/nyc311_2026_ytd_raw.csv")
clean_path <- file.path(root, "data/clean/nyc311_2026_ytd_closed_clean.csv")
dir.create(file.path(root, "tables", "rq1"), recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(root, "figures", "rq1"), recursive = TRUE, showWarnings = FALSE)

valid_boroughs <- c("BRONX", "BROOKLYN", "MANHATTAN", "QUEENS", "STATEN ISLAND")
borough_labels <- c("Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island")

dat <- read.csv(raw_path, stringsAsFactors = FALSE, na.strings = c("", "NA"), check.names = FALSE)
# Treat API wall-clock timestamps as timezone-neutral by parsing both in UTC.
# This makes the requested arithmetic exactly (closed_date - created_date) / 86400
# and avoids introducing daylight-saving transitions absent from the source strings.
dat$created_dt <- as.POSIXct(dat$created_date, format = "%Y-%m-%dT%H:%M:%S", tz = "UTC")
dat$closed_dt <- as.POSIXct(dat$closed_date, format = "%Y-%m-%dT%H:%M:%S", tz = "UTC")
dat$borough_std <- toupper(trimws(dat$borough))
dat$closure_time_days <- as.numeric(difftime(dat$closed_dt, dat$created_dt, units = "days"))

dup_key <- duplicated(dat$unique_key) | duplicated(dat$unique_key, fromLast = TRUE)
missing_created <- is.na(dat$created_dt)
missing_closed <- is.na(dat$closed_dt)
invalid_borough <- is.na(dat$borough_std) | !(dat$borough_std %in% valid_boroughs)
negative_time <- !is.na(dat$closure_time_days) & dat$closure_time_days < 0
eligible_predup <- !missing_created & !missing_closed & !invalid_borough & !negative_time

quality_flags <- data.frame(
  flag = c("Missing or unparsable created_date", "Missing or unparsable closed_date", "Invalid or missing borough", "Negative closure time", "Rows belonging to duplicated unique_key values"),
  n_flagged = c(sum(missing_created), sum(missing_closed), sum(invalid_borough), sum(negative_time), sum(dup_key)),
  percent_raw = 100 * c(sum(missing_created), sum(missing_closed), sum(invalid_borough), sum(negative_time), sum(dup_key)) / nrow(dat)
)
write.csv(quality_flags, file.path(root, "tables/quality_flags.csv"), row.names = FALSE)

# Sequential sample flow; exclusions are applied in this exact order.
keep1 <- !missing_created
keep2 <- keep1 & !missing_closed
keep3 <- keep2 & !invalid_borough
keep4 <- keep3 & !negative_time
audit <- data.frame(
  step = c("Raw fixed-window records", "After removing missing/unparsable created_date", "After restricting to closed requests", "After removing invalid/missing borough", "After removing negative closure time", "After removing duplicated unique_key values"),
  rows_removed_at_step = c(0, sum(!keep1), sum(keep1 & missing_closed), sum(keep2 & invalid_borough), sum(keep3 & negative_time), sum(keep4) - sum(keep4 & !duplicated(dat$unique_key))),
  n_remaining = c(nrow(dat), sum(keep1), sum(keep2), sum(keep3), sum(keep4), sum(keep4 & !duplicated(dat$unique_key)))
)

clean <- dat[eligible_predup, ]
clean <- clean[!duplicated(clean$unique_key), ]
clean$borough <- factor(clean$borough_std, levels = valid_boroughs, labels = borough_labels)
q1 <- quantile(clean$closure_time_days, 0.25, na.rm = TRUE)
q3 <- quantile(clean$closure_time_days, 0.75, na.rm = TRUE)
iqr <- q3 - q1
upper_fence <- q3 + 1.5 * iqr
extreme_iqr <- clean$closure_time_days > upper_fence
q995 <- quantile(clean$closure_time_days, 0.995, na.rm = TRUE)

write.csv(audit, file.path(root, "tables/sample_flow.csv"), row.names = FALSE)

keep_cols <- c("unique_key", "created_date", "closed_date", "agency", "agency_name", "complaint_type",
               "descriptor", "location_type", "incident_zip", "status", "due_date",
               "resolution_action_updated_date", "borough", "community_board", "council_district",
               "open_data_channel_type", "closure_time_days")
write.csv(clean[, keep_cols], clean_path, row.names = FALSE, na = "")

desc <- clean |>
  group_by(borough) |>
  summarise(
    n = n(), mean = mean(closure_time_days), sd = sd(closure_time_days),
    min = min(closure_time_days), p25 = quantile(closure_time_days, .25),
    median = median(closure_time_days), p75 = quantile(closure_time_days, .75),
    p90 = quantile(closure_time_days, .90), p95 = quantile(closure_time_days, .95),
    p99 = quantile(closure_time_days, .99), max = max(closure_time_days),
    .groups = "drop"
  )
write.csv(desc, file.path(root, "tables/borough_descriptive_statistics.csv"), row.names = FALSE)

# Classical ANOVA and diagnostics.
fit <- aov(closure_time_days ~ borough, data = clean)
anova_tab <- summary(fit)[[1]]
ss_between <- anova_tab["borough", "Sum Sq"]
ss_total <- sum(anova_tab[, "Sum Sq"])
eta_sq <- ss_between / ss_total
omega_sq <- (ss_between - (nlevels(clean$borough) - 1) * anova_tab["Residuals", "Mean Sq"]) /
  (ss_total + anova_tab["Residuals", "Mean Sq"])

# Brown-Forsythe: one-way ANOVA on absolute deviations from group medians.
bf_dat <- clean |>
  group_by(borough) |>
  mutate(abs_dev_median = abs(closure_time_days - median(closure_time_days))) |>
  ungroup()
bf_fit <- aov(abs_dev_median ~ borough, data = bf_dat)
bf_tab <- summary(bf_fit)[[1]]

# Levene (mean-centered) for completeness.
lev_dat <- clean |>
  group_by(borough) |>
  mutate(abs_dev_mean = abs(closure_time_days - mean(closure_time_days))) |>
  ungroup()
lev_fit <- aov(abs_dev_mean ~ borough, data = lev_dat)
lev_tab <- summary(lev_fit)[[1]]

welch <- oneway.test(closure_time_days ~ borough, data = clean, var.equal = FALSE)
kw <- kruskal.test(closure_time_days ~ borough, data = clean)
k <- nlevels(clean$borough)
n <- nrow(clean)
epsilon_sq <- max(0, (as.numeric(kw$statistic) - k + 1) / (n - k))

test_summary <- data.frame(
  test = c("Classical one-way ANOVA", "Levene mean-centered", "Brown-Forsythe median-centered", "Welch ANOVA", "Kruskal-Wallis"),
  statistic = c(anova_tab["borough", "F value"], lev_tab["borough", "F value"], bf_tab["borough", "F value"], as.numeric(welch$statistic), as.numeric(kw$statistic)),
  df1 = c(anova_tab["borough", "Df"], lev_tab["borough", "Df"], bf_tab["borough", "Df"], as.numeric(welch$parameter[1]), as.numeric(kw$parameter)),
  df2 = c(anova_tab["Residuals", "Df"], lev_tab["Residuals", "Df"], bf_tab["Residuals", "Df"], as.numeric(welch$parameter[2]), NA),
  p_value = c(anova_tab["borough", "Pr(>F)"], lev_tab["borough", "Pr(>F)"], bf_tab["borough", "Pr(>F)"], welch$p.value, kw$p.value),
  effect_size = c(eta_sq, NA, NA, NA, epsilon_sq),
  effect_size_name = c("eta_squared", NA, NA, NA, "epsilon_squared")
)
write.csv(test_summary, file.path(root, "tables/omnibus_tests.csv"), row.names = FALSE)

effect_summary <- data.frame(metric = c("eta_squared", "omega_squared", "kruskal_epsilon_squared", "overall_q1", "overall_q3", "iqr_upper_fence", "overall_q99_5"),
                             value = c(eta_sq, omega_sq, epsilon_sq, q1, q3, upper_fence, q995))
write.csv(effect_summary, file.path(root, "tables/effect_sizes_and_extremes.csv"), row.names = FALSE)

# Tukey HSD and Holm-adjusted pairwise Wilcoxon tests as Dunn-style rank comparisons.
tuk <- as.data.frame(TukeyHSD(fit, "borough")$borough)
tuk$comparison <- rownames(tuk)
rownames(tuk) <- NULL
write.csv(tuk[, c("comparison", "diff", "lwr", "upr", "p adj")], file.path(root, "tables/tukey_hsd.csv"), row.names = FALSE)

pw <- pairwise.wilcox.test(clean$closure_time_days, clean$borough, p.adjust.method = "holm", exact = FALSE)
pw_rows <- list()
for (i in seq_len(nrow(pw$p.value))) {
  for (j in seq_len(ncol(pw$p.value))) {
    if (!is.na(pw$p.value[i, j])) {
      pw_rows[[length(pw_rows) + 1]] <- data.frame(group1 = rownames(pw$p.value)[i], group2 = colnames(pw$p.value)[j], p_holm = pw$p.value[i, j])
    }
  }
}
pw_df <- do.call(rbind, pw_rows)
write.csv(pw_df, file.path(root, "tables/pairwise_wilcoxon_holm.csv"), row.names = FALSE)

# Pairwise practical differences in medians and means.
pair_diff <- list()
levs <- levels(clean$borough)
for (i in 2:length(levs)) for (j in 1:(i - 1)) {
  x <- clean$closure_time_days[clean$borough == levs[i]]
  y <- clean$closure_time_days[clean$borough == levs[j]]
  pair_diff[[length(pair_diff) + 1]] <- data.frame(
    group1 = levs[i], group2 = levs[j], mean_diff_days = mean(x) - mean(y),
    median_diff_days = median(x) - median(y)
  )
}
write.csv(do.call(rbind, pair_diff), file.path(root, "tables/pairwise_practical_differences.csv"), row.names = FALSE)

# Normality assessment: residual Q-Q correlation plus skewness and kurtosis.
res <- residuals(fit)
skew <- mean((res - mean(res))^3) / sd(res)^3
excess_kurt <- mean((res - mean(res))^4) / sd(res)^4 - 3
qq_cor <- cor(sort(res), qnorm(ppoints(length(res))))
normality <- data.frame(metric = c("residual_skewness", "residual_excess_kurtosis", "qq_plot_correlation"), value = c(skew, excess_kurt, qq_cor))
write.csv(normality, file.path(root, "tables/normality_diagnostics.csv"), row.names = FALSE)

theme_set(theme_minimal(base_size = 12))
borough_cols <- c("Bronx"="#8C564B", "Brooklyn"="#4C78A8", "Manhattan"="#F58518", "Queens"="#54A24B", "Staten Island"="#B279A2")

p1 <- ggplot(clean, aes(x = closure_time_days, color = borough, fill = borough)) +
  geom_density(alpha = .12, linewidth = .8) +
  coord_cartesian(xlim = c(0, q995)) +
  scale_color_manual(values = borough_cols) + scale_fill_manual(values = borough_cols) +
  labs(title = "NYC 311 Closure-Time Distribution by Borough", subtitle = "Closed requests created from Jan 1 to Nov 4, 2026; x-axis truncated at overall 99.5th percentile", x = "Closure time (days)", y = "Density", color = "Borough", fill = "Borough") +
  theme(legend.position = "bottom")
ggsave(file.path(root, "figures/closure_density_by_borough.png"), p1, width = 9, height = 5.5, dpi = 220)

p2 <- ggplot(clean, aes(x = borough, y = closure_time_days, fill = borough)) +
  geom_violin(scale = "width", trim = TRUE, alpha = .8) +
  geom_boxplot(width = .14, outlier.shape = NA, fill = "white", linewidth = .4) +
  coord_cartesian(ylim = c(0, q995)) + scale_fill_manual(values = borough_cols) +
  labs(title = "Closure-Time Violin and Box Plots", subtitle = "Display truncated at overall 99.5th percentile; all values retained in tests", x = NULL, y = "Closure time (days)") +
  theme(legend.position = "none", axis.text.x = element_text(angle = 15, hjust = 1))
ggsave(file.path(root, "figures/closure_violin_box.png"), p2, width = 9, height = 5.5, dpi = 220)

qq_df <- data.frame(theoretical = qnorm(ppoints(length(res))), residual = sort(res))
p3 <- ggplot(qq_df, aes(theoretical, residual)) + geom_point(alpha = .18, size = .5, color = "#2C3E50") +
  geom_abline(intercept = 0, slope = sd(res), color = "#C0392B", linewidth = .8) +
  labs(title = "ANOVA Residual Q-Q Plot", x = "Theoretical normal quantiles", y = "Ordered residuals")
ggsave(file.path(root, "figures/anova_residual_qq.png"), p3, width = 7, height = 5.5, dpi = 220)

p4 <- ggplot(desc, aes(x = borough, y = n, fill = borough)) + geom_col(width = .7) +
  geom_text(aes(label = format(n, big.mark = ",")), vjust = -0.4, size = 3.5) +
  scale_fill_manual(values = borough_cols) +
  labs(title = "Closed Analysis Sample Size by Borough", x = NULL, y = "Number of requests") +
  theme(legend.position = "none", axis.text.x = element_text(angle = 15, hjust = 1))
ggsave(file.path(root, "figures/sample_size_by_borough.png"), p4, width = 8, height = 5, dpi = 220)

writeLines(capture.output(sessionInfo()), file.path(root, "sessionInfo.txt"))
cat(sprintf("Raw rows: %d\nClean rows: %d\n", nrow(dat), nrow(clean)))
