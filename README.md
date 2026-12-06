# Geographic Disparities in NYC 311 Complaint Closure Times

**STAT5291 Final Project | Columbia University | Fall 2026**

## Project Overview

This project investigates whether the time required to close NYC 311 service requests differs across the five New York City boroughs—Bronx, Brooklyn, Manhattan, Queens, and Staten Island—and how those differences change after accounting for complaint characteristics, administrative factors, and the time since a request was created.

The project combines exploratory analysis, analysis of variance, generalized linear models, logistic regression, and survival analysis. The first three research questions focus on requests with recorded closure dates; the fourth incorporates right-censored requests to study time to recorded closure more comprehensively.

## Data Source

- **Dataset:** NYC Open Data, *311 Service Requests from 2020 to Present*
- **Dataset identifier:** `erm2-nwe9`
- **Source:** https://data.cityofnewyork.us/resource/erm2-nwe9
- **Study cohort:** Requests created during 2026, with the historical observation cutoff set to **November 4, 2026, 17:27:41 (New York local time)**.
- **Unit of analysis:** One service request, identified by `unique_key`.
- **Primary outcome:** Time between request creation and recorded administrative closure, measured in days.

**Data version note:** NYC Open Data is updated over time. The survival-analysis cohort was retrieved after the original RQ1–RQ3 snapshot. Consequently, its record counts and status fields are not guaranteed to match the earlier download exactly. A recorded closure does not necessarily mean the underlying service problem was resolved.

## Research Questions and Methods

| Research question | Focus | Methods |
| --- | --- | --- |
| **RQ1** | Do closure times differ across NYC boroughs? | Exploratory data analysis, ANOVA, Welch ANOVA, Kruskal–Wallis test |
| **RQ2** | Do borough differences persist after adjustment for complaint and administrative characteristics? | Sequential OLS regression and Gamma GLM |
| **RQ3** | Do disparities vary across complaint types and closure-time thresholds? | Gamma GLM with borough-by-complaint-type interactions; logistic regression for closure within 1, 3, and 7 days |
| **RQ4** | How do borough differences change when unresolved requests and time-varying closure hazards are considered? | Kaplan–Meier estimation, log-rank test, Cox regression, proportional-hazards diagnostics, and piecewise time-varying Cox regression |

### RQ1 — Unadjusted Borough Differences

Compare recorded closure-time distributions across the five boroughs and examine both statistical significance and effect size. The analysis emphasizes the strongly right-skewed distribution of closure times.

### RQ2 — Adjusted Geographic Associations

Fit sequential OLS and Gamma GLM specifications adjusting for complaint type, agency, submission channel, and calendar factors. Compare borough estimates across specifications and interpret additive differences separately from multiplicative mean-time ratios.

### RQ3 — Complaint-Type and Threshold Heterogeneity

Study four complaint categories—**Noise - Residential, HEAT/HOT WATER, Illegal Parking, and Rodent**—using a Gamma interaction model. Fit separate logistic models for recorded closure within **1, 3, and 7 days**. Logistic results are conditional on the selected closed-only cohort.

### RQ4 — Survival Analysis

Treat recorded closure as the event and requests without an observed closure by the historical cutoff as right-censored, subject to timestamp and status validation. Estimate Kaplan–Meier curves by borough, compare distributions using the log-rank test, and model adjusted closure hazards. Because proportional-hazards diagnostics indicated nonconstant effects, also estimate interval-specific borough hazard ratios for **0–1, 1–3, 3–7, and >7 days**.

## Summary of Findings

- **RQ1:** Closure-time distributions differ significantly across boroughs, although the overall borough effect size is small.
- **RQ2:** Borough associations persist after adjustment, but complaint composition and model choice materially affect some borough comparisons.
- **RQ3:** Geographic comparisons differ by complaint type; odds-ratio contrasts and absolute probability differences can suggest different practical magnitudes.
- **RQ4:** Kaplan–Meier distributions differ by borough. Cox diagnostics reject the constant proportional-hazards assumption, and a piecewise Cox model supports time-varying borough associations.

These are **observational associations**, not causal estimates of public-service quality.

## Reproducibility

### Software

Analyses were conducted primarily in **R**, including the `data.table`, `survival`, and `ggplot2` packages. Some data acquisition and reporting workflows use Python. Install any additional dependencies required by the individual scripts before running them.

### Data and analysis workflow

1. Obtain the NYC 311 dataset, including requests without recorded closure dates. Preserve the extraction date and source metadata.
2. Clean and validate request identifiers, boroughs, timestamps, closure durations, and missing values.
3. Run RQ1–RQ3 on their documented closed-only analysis cohorts.
4. Prepare the RQ4 survival cohort with `time_days` and `event` (`1` = recorded closure by cutoff; `0` = right-censored).
5. Run the research-question scripts, save output tables and figures, and assemble the final report.

Example RQ4 execution (from the project directory, after updating the `PROJECT` and `INPUT` paths inside the script as needed):

```r
source("rq4_survival_analysis.R")
```

The RQ4 script expects a cleaned all-request survival dataset with fields including `unique_key`, `borough`, `complaint_type`, `open_data_channel_type`, `time_days`, `event`, and a creation timestamp. **Do not substitute the RQ1–RQ3 closed-only file for the survival cohort.**

> **Paths:** Folder layouts may differ between collaborators' machines. Verify the input/output paths declared in each script before running; the illustrative command above is not an assertion that every file is located at the repository root.

## Limitations

- The closed-only analyses exclude unresolved requests; survival analyses rely on assumptions about censoring and historical event reconstruction.
- The original and retrospectively retrieved snapshots may differ because NYC Open Data is dynamic.
- Complaint severity, neighborhood context, reporting behavior, and other potential confounders may be incompletely observed.
- Model estimates depend on functional-form and proportional-hazards assumptions; allowing time-varying **borough** effects does not automatically resolve nonproportionality for all covariates.
- Administrative closure is not a direct measure of substantive problem resolution or service quality.

## Contributions

| Contributor(s) | Contribution |
| --- | --- |
| **Daize Li** and **Spencer Sun** | Project objectives and **Research Question 1** |
| **Peiyuan Lu** and **Shuai Huang** | Project objectives and **Research Question 2** |
| **Junyu Yang** and **Ruisi Wang** | **Research Question 3** |
| **Ruisi Wang** | **Research Question 4** and **Conclusion** |

The contributions above reflect the team's stated division of work. Research Question 3 and Research Question 4 are listed separately to distinguish shared and individual contributions.

## Citation and Acknowledgment

Data are provided by **NYC Open Data** through the *311 Service Requests from 2020 to Present* dataset (`erm2-nwe9`). Cite the dataset and any external references or software packages used in the final report or presentation, as appropriate.