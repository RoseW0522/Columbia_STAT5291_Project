# RQ3a: Gamma GLM interaction: borough x complaint type
# RQ3b: Logistic GLM: duration <= 1, 3, 7 days AMONG RECORDED CLOSURES
# This script NEVER requires the master/open-complaints CSV.

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
  library(sandwich)
})

# ====================== SETTINGS ======================
root <- path.expand("~/Desktop/STAT5291_RQ1_NYC311_All_Analysis_Code")
input_file <- file.path(root, "data", "clean", "nyc311_2026_ytd_closed_clean.csv")
table_dir <- file.path(root, "tables", "rq3")
figure_dir <- file.path(root, "figures", "rq3")
dir.create(table_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)
if (!file.exists(input_file)) stop("Missing file: ", input_file)

# Use the identical historical extraction cutoff from RQ1/RQ2.
# Timestamps were processed as local wall-clock differences by RQ1.
cutoff <- as.POSIXct("2026-11-04 17:27:41", tz = "UTC")
borough_levels <- c("Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island")
candidates <- c("Noise - Residential", "HEAT/HOT WATER", "Illegal Parking",
                "Rodent", "Dirty Conditions")
min_positive_per_cell <- 100L
thresholds <- c(1L, 3L, 7L)

# Agencies are not included independently in primary RQ3 models because RQ2
# documented structural aliasing between complaint_type and agency. The
# estimand is adjusted for complaint type, channel, month and weekday.
# Do NOT interpret the results as separately adjusted for agency.

save_csv <- function(D, name) fwrite(as.data.table(D), file.path(table_dir, name))
############################################################
# Robust Date Parsing
############################################################

parse_wall <- function(z) {

  # Already parsed datetime
  if (inherits(z, "POSIXt")) {
    return(as.POSIXct(z, tz = "UTC"))
  }

  # Convert to character
  z <- trimws(as.character(z))

  # Convert blank strings to NA
  z[z == ""] <- NA_character_

  # Replace T separator with space
  z <- gsub("T", " ", z, fixed = TRUE)

  # Parse full datetime
  result <- as.POSIXct(
    z,
    format = "%Y-%m-%d %H:%M:%S",
    tz = "UTC"
  )

  # Parse date-only observations
  missing_idx <- which(
    is.na(result) & !is.na(z)
  )

  if (length(missing_idx) > 0) {

    result[missing_idx] <- as.POSIXct(
      z[missing_idx],
      format = "%Y-%m-%d",
      tz = "UTC"
    )
  }
  return(result)
}

# Creation-date cluster robust inference (consistent with RQ2).
cluster_vcov <- function(fit, creation_day) {
  stopifnot(length(creation_day) == nobs(fit), !anyNA(creation_day))
  if (uniqueN(creation_day) < 30L) stop("Insufficient creation-day clusters")
  V <- sandwich::vcovCL(fit, cluster = as.factor(creation_day), type = "HC1")
  if (anyNA(V) || any(!is.finite(V))) stop("Invalid clustered covariance")
  V
}

wald_joint <- function(fit, V, coef_names, clusters, label) {
  b <- coef(fit)
  if (!length(coef_names) || anyNA(b[coef_names])) stop("Nonestimable Wald coefficients")
  M <- V[coef_names, coef_names, drop = FALSE]
  if (qr(M)$rank < length(coef_names)) stop("Singular covariance in joint test")
  w <- drop(crossprod(b[coef_names], solve(M, b[coef_names])))
  df1 <- length(coef_names)
  data.table(test = label, df1 = df1, df2 = clusters - 1L,
             F = w / df1, p = pf(w / df1, df1, clusters - 1L, lower.tail = FALSE))
}

# Build a linear predictor contrast between two levels, which is valid for
# an interaction and does not require averaging predicted outcomes.
lin_contrast <- function(fit, V, row0, row1, G) {
  trm <- delete.response(terms(fit))
  mm <- model.matrix(trm, data = rbind(row0, row1),
                     contrasts.arg = fit$contrasts, xlev = fit$xlevels)
  d <- mm[2L, ] - mm[1L, ]
  beta <- coef(fit)
  if (anyNA(beta)) stop("Model has aliased terms; inspect selected categories")
  d <- d[names(beta)]
  est <- sum(d * beta)
  se <- sqrt(drop(t(d) %*% V %*% d))
  crit <- qt(0.975, df = G - 1L)
  data.table(log_est = est, se = se,
             lower = est - crit * se, upper = est + crit * se,
             p = 2 * pt(-abs(est / se), df = G - 1L))
}

# ====================== 1. LOAD & AUDIT ======================
need <- c("unique_key", "created_date", "closed_date", "borough",
          "complaint_type", "open_data_channel_type", "closure_time_days")
D <- fread(input_file, select = need, colClasses = list(character = "unique_key"))
if (!all(need %in% names(D))) stop("Missing required columns in CSV")
if (anyDuplicated(D$unique_key)) stop("Found duplicated unique_key")

D[, borough := trimws(as.character(borough))]
D[, borough := borough_levels[match(toupper(borough), toupper(borough_levels))]]
D[, complaint_type := trimws(as.character(complaint_type))]
D[, created_dt := parse_wall(created_date)]
D[, closed_dt := parse_wall(closed_date)]
D[, closure_time_days := as.numeric(closure_time_days)]

raw_n <- nrow(D)
audit <- data.table(
  measure = c("source_closed_rows", "missing_borough", "bad_created_date",
              "bad_closed_date", "negative_or_nonfinite_duration",
              "future_closed_date", "zero_duration"),
  n = c(raw_n, sum(is.na(D$borough)), sum(is.na(D$created_dt)),
        sum(is.na(D$closed_dt)),
        sum(!is.finite(D$closure_time_days) | D$closure_time_days < 0),
        sum(!is.na(D$closed_dt) & D$closed_dt > cutoff),
        sum(D$closure_time_days == 0, na.rm = TRUE))
)
save_csv(audit, "data_quality_audit.csv")

# Preserve RQ2's exclusion of the anomalous future-closure record.
D <- D[!is.na(borough) & !is.na(created_dt) & !is.na(closed_dt) &
       closed_dt <= cutoff & is.finite(closure_time_days) & closure_time_days >= 0]
D[, borough := factor(borough, levels = borough_levels)]
D[, creation_day := as.Date(created_dt, tz = "UTC")]
D[, channel := fifelse(is.na(open_data_channel_type) |
                        !nzchar(trimws(open_data_channel_type)),
                       "Missing", trimws(open_data_channel_type))]
D[, month := format(created_dt, "%Y-%m")]
D[, weekday := factor(as.POSIXlt(created_dt, tz = "UTC")$wday,
                       levels = 0:6, labels = c("Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"))]

save_csv(D[, .(n = .N, zero_n = sum(closure_time_days == 0),
                zero_percent = 100 * mean(closure_time_days == 0)), by = borough],
         "zero_duration_by_borough.csv")

# ====================== 2. SELECT COMPLAINT TYPES ======================
# Category selection is based on prespecified topic + support, NOT p-values.
S <- D[complaint_type %in% candidates & closure_time_days > 0,
       .N, by = .(complaint_type, borough)]
skeleton <- CJ(complaint_type = candidates, borough = borough_levels)
skeleton[, borough := factor(borough, levels = borough_levels)]
support <- merge(skeleton, S, by = c("complaint_type", "borough"), all.x = TRUE)
support[is.na(N), N := 0L]
save_csv(support, "candidate_type_borough_counts.csv")
selected <- support[, .(minimum = min(N)), by = complaint_type][
  minimum >= min_positive_per_cell, complaint_type]
selected <- candidates[candidates %in% selected]
if (length(selected) < 2L) {
  stop("Too few candidate types have >= ", min_positive_per_cell,
       " positive closures in every borough. Inspect candidate_type_borough_counts.csv")
}
save_csv(data.table(complaint_type = selected), "selected_complaint_types.csv")
cat("Selected complaint types:", paste(selected, collapse = ", "), "\n")

# Primary comparison deliberately uses SAME selected types in RQ3a and RQ3b.
X <- copy(D[complaint_type %in% selected])
X[, complaint_type := factor(complaint_type, levels = selected)]
X[, channel := factor(channel)]
X[, month := factor(month)]
# Drop unused factor levels after filtering for the same analysis population.
X[, weekday := droplevels(weekday)]

# ====================== 3. RQ3a: GAMMA INTERACTION ======================
Gdat <- X[closure_time_days > 0]
form_add <- closure_time_days ~ borough + complaint_type + channel + month + weekday
form_int <- closure_time_days ~ borough * complaint_type + channel + month + weekday
cat("\nFitting Gamma additive model...\n")
gamma_add <- glm(form_add, data = Gdat, family = Gamma(link = "log"),
                 control = glm.control(maxit = 100))
cat("Fitting Gamma interaction model...\n")
gamma_int <- glm(form_int, data = Gdat, family = Gamma(link = "log"),
                 control = glm.control(maxit = 100))
if (!gamma_add$converged || !gamma_int$converged) stop("Gamma GLM not converged")
if (anyNA(coef(gamma_int))) stop("Aliased Gamma coefficients: inspect support")

save_csv(data.table(model = c("Additive Gamma", "Interaction Gamma"),
                    n = c(nobs(gamma_add), nobs(gamma_int)),
                    AIC = c(AIC(gamma_add), AIC(gamma_int)),
                    deviance = c(deviance(gamma_add), deviance(gamma_int)),
                    df_residual = c(df.residual(gamma_add), df.residual(gamma_int))),
         "gamma_model_comparison.csv")
VG <- cluster_vcov(gamma_int, Gdat$creation_day)
GG <- uniqueN(Gdat$creation_day)
interaction_names <- grep(":", names(coef(gamma_int)), value = TRUE)
interaction_test <- wald_joint(gamma_int, VG, interaction_names, GG,
                               "Joint borough x complaint type interaction")
save_csv(interaction_test, "gamma_interaction_joint_test.csv")
print(interaction_test)

# Effect ratios for each type relative to Bronx, with same covariate values.
ref <- as.data.frame(Gdat[1L, .(borough, complaint_type, channel, month, weekday)])
ratios <- rbindlist(lapply(selected, function(ty) {
  rbindlist(lapply(borough_levels[-1], function(b) {
    a <- ref; z <- ref
    a$borough <- factor("Bronx", levels = borough_levels)
    z$borough <- factor(b, levels = borough_levels)
    a$complaint_type <- factor(ty, levels = selected)
    z$complaint_type <- factor(ty, levels = selected)
    est <- lin_contrast(gamma_int, VG, a, z, GG)
    data.table(complaint_type = ty, borough = b, est)
  }))
}))
ratios[, `:=`(mean_ratio = exp(log_est), CI_low = exp(lower), CI_high = exp(upper))]
ratios[, p_holm := p.adjust(p, method = "holm")]
save_csv(ratios, "gamma_type_specific_mean_ratios.csv")

p1 <- ggplot(ratios, aes(x = mean_ratio, y = complaint_type, color = borough)) +
  geom_vline(xintercept = 1, linetype = "dashed", color = "gray55") +
  geom_errorbar(aes(xmin = CI_low, xmax = CI_high), orientation = "y",
                position = position_dodge(width = 0.6), width = 0.2) +
  geom_point(position = position_dodge(width = 0.6), size = 2) +
  labs(title = "RQ3a: Borough disparities vary by complaint type",
       subtitle = "Gamma mean-time ratios vs Bronx; pointwise clustered 95% CIs",
       x = "Adjusted mean-time ratio", y = NULL, color = "Borough") +
  theme_minimal(base_size = 12) + theme(legend.position = "bottom")
ggsave(file.path(figure_dir, "gamma_interaction_ratios.png"), p1,
       width = 11, height = 6, dpi = 200)

# ====================== 4. RQ3b: CLOSED-ONLY LOGISTIC ======================
# IMPORTANT: Outcomes are conditional on having a recorded closure time.
# Restrict to complaints created >=7 days before the extraction cutoff, so
# every included request had at least 7 calendar days for closure to occur.
# This DOES NOT remove closed-only selection bias; it improves comparability.
L <- copy(X[created_dt <= cutoff - 7 * 86400])
if (!nrow(L)) stop("No complaints in mature closed-only logistic cohort")
for (t in thresholds) {
  yname <- paste0("closed_", t, "d")
  L[, (yname) := as.integer(closure_time_days <= t)]
}
stopifnot(all(L$closed_1d <= L$closed_3d), all(L$closed_3d <= L$closed_7d))

cohort <- L[, .(n = .N,
                one_day = mean(closed_1d),
                three_day = mean(closed_3d),
                seven_day = mean(closed_7d)), by = borough]
save_csv(cohort, "closed_only_threshold_rates.csv")

# To standardize probabilities, retain ONLY covariate profiles observed in
# every borough. This avoids unsupported borough x covariate predictions.
profile_cols <- c("complaint_type", "channel", "month", "weekday")
profile_borough <- L[, .N, by = c("borough", profile_cols)]
profile_support <- profile_borough[, .(n_boroughs = uniqueN(borough)), by = profile_cols]
common_profiles <- profile_support[n_boroughs == length(borough_levels), ..profile_cols]
if (!nrow(common_profiles)) stop("No common-support covariate profiles for standardization")
std_source <- merge(L, common_profiles, by = profile_cols, all = FALSE)
std_profiles <- std_source[, .N, by = profile_cols]
common_fraction <- nrow(std_source) / nrow(L)
save_csv(data.table(n_total = nrow(L), n_common_support = nrow(std_source),
                    common_fraction = common_fraction), "logistic_common_support_audit.csv")

or_list <- vector("list", length(thresholds))
joint_list <- vector("list", length(thresholds))
prob_list <- vector("list", length(thresholds))
for (i in seq_along(thresholds)) {
  t <- thresholds[i]
  y <- paste0("closed_", t, "d")
  cat("Fitting closed-only logistic model for ", t, " days...\n", sep = "")
  f <- as.formula(paste(y, "~ borough + complaint_type + channel + month + weekday"))
  fit <- glm(f, data = L, family = binomial(link = "logit"),
             control = glm.control(maxit = 100))
  if (!fit$converged || anyNA(coef(fit))) {
    stop("Logistic model failed or has aliased coefficients at threshold ", t)
  }
  VL <- cluster_vcov(fit, L$creation_day)
  GL <- uniqueN(L$creation_day)
  borough_coefs <- paste0("borough", borough_levels[-1])
  joint <- wald_joint(fit, VL, borough_coefs, GL,
                      paste0("Borough joint test, ", t, " days"))
  joint[, `:=`(threshold_days = t, n = nobs(fit), clusters = GL)]
  joint_list[[i]] <- joint

  ctab <- rbindlist(lapply(borough_levels[-1], function(b) {
    nm <- paste0("borough", b)
    beta <- coef(fit)[nm]; se <- sqrt(VL[nm, nm]); crit <- qt(0.975, df = GL - 1)
    data.table(threshold_days = t, borough = b,
               odds_ratio = exp(beta), low = exp(beta - crit * se),
               high = exp(beta + crit * se),
               p = 2 * pt(-abs(beta / se), df = GL - 1))
  }))
  ctab[, p_holm_within_threshold := p.adjust(p, method = "holm")]
  or_list[[i]] <- ctab

  # Weighted standardization over profiles with observed support in all boroughs.
  # This avoids building a 3M-row prediction copy for every borough.
  probs <- rbindlist(lapply(borough_levels, function(b) {
    nd <- as.data.frame(copy(std_profiles))
    nd$borough <- factor(b, levels = borough_levels)
    nd$complaint_type <- factor(as.character(nd$complaint_type), levels = levels(L$complaint_type))
    nd$channel <- factor(as.character(nd$channel), levels = levels(L$channel))
    nd$month <- factor(as.character(nd$month), levels = levels(L$month))
    nd$weekday <- factor(as.character(nd$weekday), levels = levels(L$weekday))
    p <- predict(fit, newdata = nd, type = "response")
    data.table(threshold_days = t, borough = b,
               adjusted_probability = weighted.mean(p, nd$N))
  }))
  prob_list[[i]] <- probs
  rm(fit, VL); gc(verbose = FALSE)
}

OR <- rbindlist(or_list)
OR[, p_holm_all_12 := p.adjust(p, method = "holm")]
PR <- rbindlist(prob_list)
JOINT <- rbindlist(joint_list)
save_csv(OR, "logistic_odds_ratios_1_3_7days.csv")
save_csv(PR, "logistic_adjusted_probabilities.csv")
save_csv(JOINT, "logistic_borough_joint_tests.csv")

p2 <- ggplot(PR, aes(x = threshold_days, y = adjusted_probability,
                     color = borough, group = borough)) +
  geom_line(linewidth = 0.8) + geom_point(size = 2.5) +
  scale_x_continuous(breaks = thresholds) +
  scale_y_continuous(labels = function(v) paste0(round(100 * v, 1), "%")) +
  labs(title = "RQ3b: Timely closure among requests with recorded closure dates",
       subtitle = "Closed-only cohort; standardized over common-support profiles",
       x = "Closure-time threshold (days)", y = "Adjusted conditional probability", color = "Borough") +
  theme_minimal(base_size = 12) + theme(legend.position = "bottom")
ggsave(file.path(figure_dir, "logistic_adjusted_probabilities.png"), p2,
       width = 9, height = 5.5, dpi = 200)

p3 <- ggplot(OR, aes(x = odds_ratio, y = borough)) +
  geom_vline(xintercept = 1, linetype = "dashed", color = "gray55") +
  geom_errorbar(aes(xmin = low, xmax = high), orientation = "y", width = 0.2) +
  geom_point(size = 2) +
  facet_wrap(~threshold_days, labeller = labeller(threshold_days =
             function(v) paste0(v, "-day"))) +
  labs(title = "RQ3b: Adjusted odds ratios relative to Bronx",
       subtitle = "Pointwise 95% creation-day clustered CIs; Holm-adjusted p-values in CSV",
       x = "Adjusted odds ratio", y = NULL) + theme_minimal(base_size = 12)
ggsave(file.path(figure_dir, "logistic_adjusted_odds_ratios.png"), p3,
       width = 11, height = 5, dpi = 200)

save_csv(data.table(
  metric = c("source_closed_rows", "valid_after_audit", "selected_types",
             "gamma_n", "logistic_n", "gamma_day_clusters", "common_support_fraction"),
  value = c(raw_n, nrow(D), paste(selected, collapse = " | "),
            nrow(Gdat), nrow(L), GG, common_fraction)), "run_metadata.csv")
writeLines(capture.output(sessionInfo()), file.path(table_dir, "sessionInfo.txt"))
cat("\nRQ3 CLOSED-ONLY COMPLETE.\nTables: ", table_dir,
    "\nFigures: ", figure_dir,
    "\nCAUTION: Logistic probabilities are conditional on recorded closure dates,",
    " not unconditional 311 service timeliness.\n", sep = "")