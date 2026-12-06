library(data.table)

file <- "/Users/rosewong/Desktop/STAT5291_Project/data/raw/nyc311_2026_ytd_raw.csv"

raw <- fread(
  file,
  colClasses = list(character = "unique_key")
)

cutoff <- as.POSIXct(
  "2026-11-04 17:27:41",
  tz = "America/New_York"
)

# Dates are already POSIXct after fread()
raw[, created_dt := created_date]
raw[, closed_dt := closed_date]


valid_boroughs <- c(
  "BRONX",
  "BROOKLYN",
  "MANHATTAN",
  "QUEENS",
  "STATEN ISLAND"
)

survival_data <- raw[
  borough %in% valid_boroughs &
  !is.na(created_dt) &
  created_dt <= cutoff
]

# Exclude invalid negative closure times
survival_data <- survival_data[
  is.na(closed_dt) |
  closed_dt >= created_dt
]

survival_data[, event := as.integer(
  !is.na(closed_dt) &
  closed_dt <= cutoff
)]

survival_data[, time_days := fifelse(
  event == 1L,
  as.numeric(
    difftime(closed_dt, created_dt, units = "days")
  ),
  as.numeric(
    difftime(cutoff, created_dt, units = "days")
  )
)]


cat("Cleaned observations:", nrow(survival_data), "\n")

cat("Event distribution:\n")
print(table(survival_data$event))

cat("Borough distribution:\n")
print(table(survival_data$borough))

cat("Negative follow-up times:",
    sum(survival_data$time_days < 0), "\n")

cat("Missing follow-up times:",
    sum(is.na(survival_data$time_days)), "\n")

survival_data[, borough := factor(
  borough,
  levels = c(
    "BRONX",
    "BROOKLYN",
    "MANHATTAN",
    "QUEENS",
    "STATEN ISLAND"
  )
)]

survival_data[, complaint_type := factor(complaint_type)]

survival_data[, agency := factor(agency)]

survival_data[, open_data_channel_type :=
                factor(open_data_channel_type)]

output <- "/Users/rosewong/Desktop/STAT5291_Project/data/clean/nyc311_2026_survival_clean.csv"

fwrite(survival_data, output)

cat("Saved cleaned survival dataset:\n", output, "\n")