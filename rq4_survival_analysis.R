suppressPackageStartupMessages({
  library(data.table)
  library(survival)
})


PROJECT <- '/Users/rosewong/Desktop/STAT5291_Project'
INPUT <- file.path(PROJECT, 'data','clean', 'nyc311_2026_survival_clean.csv')
TABLES <- file.path(PROJECT, 'tables', 'rq4')
FIGURES <- file.path(PROJECT, 'figures', 'rq4')
for (p in c(TABLES, FIGURES)) dir.create(p, recursive = TRUE, showWarnings = FALSE)

RUN_COX_PH_DIAGNOSTICS <- TRUE
RUN_PIECEWISE_COX <- TRUE
RUN_PIECEWISE_PH_CHECK <- FALSE
CUTS <- c(1, 3, 7)
DAYS <- c(1, 3, 7, 14, 30)
BOROUGHS <- c('BRONX', 'BROOKLYN', 'MANHATTAN', 'QUEENS', 'STATEN ISLAND')
TYPES <- c('Noise - Residential', 'HEAT/HOT WATER', 'Illegal Parking', 'Rodent')
PERIOD_LABELS <- c('0_to_1d', '1_to_3d', '3_to_7d', 'over_7d')
setDTthreads(4L)

log_message <- function(...) cat(format(Sys.time(), '%H:%M:%S'), '|', ..., '\n')
write_csv <- function(dt, name) fwrite(as.data.table(dt), file.path(TABLES, name))

#### Load & Validate
if (!file.exists(INPUT)) stop('Missing cleaned ALL-request file: ', INPUT)
header <- names(fread(INPUT, nrows = 0L, showProgress = FALSE))
required <- c('unique_key','borough','complaint_type','open_data_channel_type',
              'time_days','event')
if (!all(required %in% header)) stop('Missing required columns: ',
                                    paste(setdiff(required, header), collapse = ', '))
# Use timestamps ONLY to derive local month/weekday. Do not re-interpret POSIXct timezone here.
date_col <- if ('created_date' %in% header) 'created_date' else if ('created_dt' %in% header) 'created_dt' else NA_character_
if (is.na(date_col)) stop('Expected created_date or created_dt for calendar controls.')
cols <- unique(c(required, date_col))
D <- fread(INPUT, select = cols, colClasses = list(character = 'unique_key'),
           showProgress = TRUE)

if (anyDuplicated(D$unique_key)) stop('Duplicate unique_key values found. Audit before modeling.')
if (anyNA(D$event) || !all(D$event %in% c(0, 1))) stop('event must contain only 0 and 1.')
if (anyNA(D$time_days) || any(!is.finite(D$time_days)) || any(D$time_days < 0)) {
  stop('time_days must be finite, nonnegative, and complete.')
}
if (!all(D$borough %in% BOROUGHS)) stop('Unexpected borough labels found.')

D[, borough := factor(borough, levels = BOROUGHS)]
log_message('Loaded', format(nrow(D), big.mark = ','), 'survival records.')
audit <- D[, .(n = .N, events = sum(event == 1L), censored = sum(event == 0L),
               censored_pct = 100 * mean(event == 0L)), by = borough]
write_csv(audit, 'cohort_by_borough.csv')
print(audit)


#### Kaplan-Meier Model & Log-Rank
log_message('Fitting all-borough Kaplan-Meier model...')
km <- survfit(Surv(time_days, event) ~ borough, data = D, conf.type = 'log-log')
km_table <- as.data.table(summary(km)$table, keep.rownames = 'stratum')
setnames(km_table, 'stratum', 'borough')
km_table[, borough := sub('^borough=', '', borough)]
write_csv(km_table, 'km_medians_and_counts.csv')

k <- summary(km, times = DAYS, extend = FALSE)
km_probs <- data.table(
  borough = sub('^borough=', '', as.character(k$strata)),
  day = k$time,
  n_risk = k$n.risk,
  prob_remaining_unclosed = k$surv,
  closure_probability = 1 - k$surv,
  closure_ci_lower = 1 - k$upper,  # Invert the CI on S(t)
  closure_ci_upper = 1 - k$lower
)
write_csv(km_probs, 'km_closure_probabilities.csv')
print(km_probs[, .(borough, day, closure_probability)])

png(file.path(FIGURES, 'kaplan_meier_remaining_unclosed.png'),
    width = 1800, height = 1100, res = 160)
par(mar = c(5, 5, 4, 2))
plot(km, xlim = c(0, 30), lwd = 2, col = 1:5, mark.time = FALSE,
     xlab = 'Days Since Complaint Creation',
     ylab = 'Probability of Remaining Unclosed',
     main = 'Kaplan-Meier Curves by Borough')
legend('topright', legend = BOROUGHS, col = 1:5, lwd = 2, bty = 'n', cex = .83)
dev.off()

png(file.path(FIGURES, 'kaplan_meier_cumulative_closure.png'),
    width = 1800, height = 1100, res = 160)
par(mar = c(5, 5, 4, 2))
plot(km, fun = 'event', xlim = c(0, 30), lwd = 2, col = 1:5, mark.time = FALSE,
     xlab = 'Days Since Complaint Creation',
     ylab = 'Estimated Cumulative Probability of Recorded Closure',
     main = 'Kaplan-Meier Cumulative Closure by Borough')
legend('bottomright', legend = BOROUGHS, col = 1:5, lwd = 2, bty = 'n', cex = .83)
dev.off()

log_message('Running overall five-borough log-rank test...')
logrank <- survdiff(Surv(time_days, event) ~ borough, data = D)
logrank_out <- data.table(chisq = unname(logrank$chisq),
                          df = length(logrank$n) - 1L,
                          p_value = pchisq(logrank$chisq, length(logrank$n) - 1L,
                                           lower.tail = FALSE))
write_csv(logrank_out, 'logrank_overall.csv')
print(logrank_out)


#### Four-Category Cox Cohort
log_message('Preparing Cox cohort (same four complaint types as RQ3)...')
C <- D[as.character(complaint_type) %chin% TYPES,
       .(borough, complaint_type, open_data_channel_type,
         time_days, event, created_text = as.character(get(date_col)))]
rm(D, km, k, logrank)
gc(verbose = FALSE)
C[, complaint_type := factor(complaint_type, levels = TYPES)]
C[, borough := factor(borough, levels = BOROUGHS)]
C[, channel := trimws(as.character(open_data_channel_type))]
C[is.na(channel) | channel == '', channel := 'UNKNOWN']
C[, channel := factor(channel)]

# Derive creation calendar from the date part of saved timestamps; avoids timezone conversion.
C[, creation_day := as.Date(substr(created_text, 1, 10), format = '%Y-%m-%d')]
C[, creation_month := factor(format(creation_day, '%m'))]
C[, creation_weekday := factor(as.POSIXlt(creation_day, tz = 'UTC')$wday,
                               levels = 0:6)]  # 0 = Sunday, ... 6 = Saturday
C <- C[complete.cases(C[, .(borough, complaint_type, channel,
                              creation_month, creation_weekday)])]
C[, c('created_text', 'creation_day', 'open_data_channel_type') := NULL]
if (nrow(C) < 100 || uniqueN(C$borough) != 5L || uniqueN(C$complaint_type) != 4L) {
  stop('Four-category Cox cohort has unexpected categories or insufficient data.')
}
write_csv(C[, .(n = .N, events = sum(event), censored = sum(event == 0L)),
            by = .(borough, complaint_type)], 'cox_cohort_by_type_and_borough.csv')
log_message('Cox n =', format(nrow(C), big.mark = ','),
            ', events =', format(sum(C$event), big.mark = ','))


#### Standard Cox
# Breslow handling of ties matches previous successful Cox run; a sensitivity
# analysis with ties='efron' is reasonable if computationally feasible.
control_terms <- 'complaint_type + channel + creation_month + creation_weekday'
f_cox <- as.formula(paste('Surv(time_days, event) ~ borough +', control_terms))
f_reduced <- as.formula(paste('Surv(time_days, event) ~', control_terms))
log_message('Fitting adjusted standard Cox PH model...')
cox <- coxph(f_cox, data = C, ties = 'breslow', x = FALSE, model = FALSE)
log_message('Fitting adjusted model without borough for joint LRT...')
cox_reduced <- coxph(f_reduced, data = C, ties = 'breslow', x = FALSE, model = FALSE)

export_cox <- function(fit, path) {
  s <- summary(fit)
  z <- data.table(term = rownames(s$coefficients),
                  beta = s$coefficients[, 'coef'],
                  hazard_ratio = s$coefficients[, 'exp(coef)'],
                  se = s$coefficients[, 'se(coef)'],
                  p_value = s$coefficients[, 'Pr(>|z|)'],
                  ci_lower = s$conf.int[, 'lower .95'],
                  ci_upper = s$conf.int[, 'upper .95'])
  write_csv(z, path)
  z
}
cox_coef <- export_cox(cox, 'cox_standard_all_coefficients.csv')
write_csv(cox_coef[grepl('^borough', term)], 'cox_standard_borough_HR.csv')

lrt <- function(small, large, df, label) {
  LR <- 2 * (as.numeric(logLik(large)) - as.numeric(logLik(small)))
  if (LR < -1e-4) warning('Unexpected negative LRT statistic for ', label)
  data.table(test = label, chisq = LR, df = df,
             p_value = pchisq(max(0, LR), df = df, lower.tail = FALSE))
}
borough_lrt <- lrt(cox_reduced, cox, 4L,
                    'Borough joint LRT, standard adjusted Cox')
write_csv(borough_lrt, 'cox_borough_joint_LRT.csv')
print(borough_lrt)
write_csv(data.table(n = nrow(C), events = sum(C$event),
                     censored = sum(C$event == 0L),
                     concordance = unname(summary(cox)$concordance[1])),
          'cox_standard_model_summary.csv')


#### PH Assumption Test
if (RUN_COX_PH_DIAGNOSTICS) {
  log_message('Computing Schoenfeld residual PH tests (may be costly)...')
  ph <- cox.zph(cox, terms = TRUE, global = TRUE)
  write_csv(as.data.table(ph$table, keep.rownames = 'term'),
            'cox_PH_tests.csv')
  print(ph)
  # Plot each borough indicator rather than a multi-df term in one panel.
  # cox.zph with terms=FALSE exposes coefficient-specific curves.
  ph_by_coef <- cox.zph(cox, terms = FALSE, global = FALSE)
  for (b in BOROUGHS[-1L]) {
    coef_name <- paste0('borough', b)
    if (!(coef_name %in% rownames(ph_by_coef$table))) next
    png(file.path(FIGURES, paste0('PH_', gsub(' ', '_', b), '.png')),
        width = 1200, height = 850, res = 140)
    try(plot(ph_by_coef, var = coef_name, resid = FALSE,
             main = paste('Scaled Schoenfeld Trend:', b)), silent = TRUE)
    dev.off()
  }
  rm(ph, ph_by_coef)
  gc(verbose = FALSE)
}

#### Piecewise-Time Cox
# Baseline hazards stratified by period; each of four borough contrasts can
# differ across (0,1], (1,3], (3,7], (7,+inf) days.
# Remaining covariates retain fixed effects. Their PH assumptions also failed
# previously, so residual model misspecification remains possible.
if (RUN_PIECEWISE_COX) {
  log_message('Creating start-stop data; keep sufficient free RAM...')
  # For zero-duration *events*, use a minimal positive time in Cox start-stop
  # data to avoid zero-length (tstart,tstop] intervals. KM above uses exact data.
  C[, cox_time := fifelse(time_days == 0 & event == 1L,
                          1 / 86400, time_days)]  # +1 second only when event at 0
  split_cols <- c('cox_time', 'event', 'borough', 'complaint_type',
                  'channel', 'creation_month', 'creation_weekday')
  S <- as.data.table(survSplit(Surv(cox_time, event) ~ .,
                               data = C[, ..split_cols],
                               cut = CUTS,
                               start = 'tstart', end = 'tstop',
                               episode = 'period_id'))
  S[, period := factor(period_id, levels = 1:4, labels = PERIOD_LABELS)]
  S[, period_id := NULL]
  if (any(S$tstop <= S$tstart)) stop('Unexpected zero-length intervals in split Cox data.')
  period_summary <- S[, .(interval_rows = .N, closures = sum(event)), by = period]
  write_csv(period_summary, 'piecewise_interval_events.csv')
  print(period_summary)
  log_message('Split interval rows =', format(nrow(S), big.mark = ','))

  # Three non-baseline periods x four non-reference boroughs = 12 changes.
  # Each added covariate is a borough indicator active ONLY in its time interval.
  new_terms <- character()
  for (j in 2:4) {
    for (b in BOROUGHS[-1L]) {
      nm <- paste0('tv_', gsub(' ', '_', b), '_', PERIOD_LABELS[j])
      S[, (nm) := as.integer(borough == b & period == PERIOD_LABELS[j])]
      new_terms <- c(new_terms, nm)
    }
  }

  # Fit nested models to THE SAME start-stop cohort and strata.
  base_formula <- as.formula(paste(
    'Surv(tstart, tstop, event) ~ strata(period) + borough +', control_terms))
  flex_formula <- as.formula(paste(
    'Surv(tstart, tstop, event) ~ strata(period) + borough +',
    control_terms, '+', paste(new_terms, collapse = ' + ')))

  log_message('Fitting fixed-borough split-data Cox model...')
  split_fixed <- coxph(base_formula, data = S, ties = 'breslow',
                       x = FALSE, model = FALSE)
  log_message('Fitting time-varying-borough piecewise Cox model...')
  split_flex <- coxph(flex_formula, data = S, ties = 'breslow',
                      x = FALSE, model = FALSE)
  tv_test <- lrt(split_fixed, split_flex, length(new_terms),
                 'Does allowing borough HR to vary across four periods improve fit?')
  write_csv(tv_test, 'piecewise_borough_time_variation_LRT.csv')
  print(tv_test)

  # Calculate HR and 95% CI for borough vs Bronx in EACH period;
  # log-HR = borough main beta + period-specific modifier (if j > 1).
  B <- coef(split_flex)
  V <- vcov(split_flex)
  rows <- list()
  for (j in 1:4) {
    for (b in BOROUGHS[-1L]) {
      v <- setNames(rep(0, length(B)), names(B))
      b_nm <- paste0('borough', b)
      if (!(b_nm %in% names(B))) stop('Missing borough coefficient: ', b_nm)
      v[b_nm] <- 1
      if (j > 1) {
        t_nm <- paste0('tv_', gsub(' ', '_', b), '_', PERIOD_LABELS[j])
        if (!(t_nm %in% names(B))) stop('Missing time interaction: ', t_nm)
        v[t_nm] <- 1
      }
      est <- sum(v * B)
      se <- sqrt(as.numeric(t(v) %*% V %*% v))
      rows[[length(rows) + 1L]] <- data.table(
        period = PERIOD_LABELS[j], borough = b, beta = est,
        HR = exp(est), lower_95 = exp(est - 1.96 * se),
        upper_95 = exp(est + 1.96 * se),
        p_value = 2 * pnorm(-abs(est / se))
      )
    }
  }
  piece_hr <- rbindlist(rows)
  piece_hr[, p_holm_within_period := p.adjust(p_value, method = 'holm'), by = period]
  write_csv(piece_hr, 'piecewise_borough_HR_by_period.csv')
  print(piece_hr)
  write_csv(data.table(model = c('split_fixed', 'split_flexible'),
                       loglik = c(as.numeric(logLik(split_fixed)),
                                  as.numeric(logLik(split_flex))),
                       n_parameters = c(length(coef(split_fixed)),
                                        length(coef(split_flex)))),
            'piecewise_model_fit.csv')

  # Forest plot: no additional packages necessary.
  png(file.path(FIGURES, 'piecewise_borough_HR_forest.png'),
      width = 1700, height = 1100, res = 160)
  par(mar = c(5, 10, 4, 2))
  y <- rev(seq_len(nrow(piece_hr)))
  x_rng <- range(c(piece_hr$lower_95, piece_hr$upper_95), finite = TRUE)
  plot(piece_hr$HR, y, log = 'x', xlim = x_rng, ylim = c(.5, nrow(piece_hr) + .5),
       pch = 19, yaxt = 'n', xlab = 'Adjusted Closure Hazard Ratio (log scale)',
       ylab = '', main = 'Time-Varying Borough Hazard Ratios vs Bronx')
  segments(piece_hr$lower_95, y, piece_hr$upper_95, y)
  abline(v = 1, lty = 2, col = 'gray50')
  axis(2, at = y, las = 2, cex.axis = .67,
       labels = paste(piece_hr$period, piece_hr$borough, sep = ' | '))
  dev.off()

  if (RUN_PIECEWISE_PH_CHECK) {
    log_message('Computing residual PH tests on piecewise model...')
    ph_piece <- cox.zph(split_flex, terms = TRUE)
    write_csv(as.data.table(ph_piece$table, keep.rownames = 'term'),
              'piecewise_PH_tests.csv')
  }
}