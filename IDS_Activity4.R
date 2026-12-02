# ==============================================================================
# GROUP 12 - ACTIVITY #4: EXPLORATORY & INFERENTIAL ANALYSIS IN R
# Dynamic Headway and Queue-Aware Dispatch Optimization System
# Authors: Salvacion, Dean James G.; De Mesa, Joshua C.
# ==============================================================================

# ------------------------------------------------------------------------------
# 0. Packages Setup
# ------------------------------------------------------------------------------
required_packages <- c("dplyr", "ggplot2", "gridExtra")
for (pkg in required_packages) {
  if (!require(pkg, character.only = TRUE)) {
    install.packages(pkg, dependencies = TRUE)
    library(pkg, character.only = TRUE)
  }
}

# ------------------------------------------------------------------------------
# 1. Dataset Generation (Deterministic Profile: N_raw = 1871, N_clean = 1804)
# ------------------------------------------------------------------------------
set.seed(12)
n_raw <- 1871

trip_ids <- sprintf("TRIP-%05d", 1:n_raw)
trip_ids[1869:1871] <- trip_ids[1:3] # 3 duplicate records (quarantine)

base_dates <- seq(as.Date("2026-08-03"), as.Date("2026-08-30"), by = "day")
slot_minutes <- seq(5 * 60, 21 * 60 + 45, by = 15)

timestamps_list <- lapply(base_dates, function(d) {
  as.POSIXct(paste(d, "00:00:00"), tz = "Asia/Manila") + slot_minutes * 60
})
timestamps <- do.call(c, timestamps_list)[1:n_raw]

lt <- as.POSIXlt(timestamps)
hours <- lt$hour + lt$min / 60
day_of_week <- weekdays(timestamps)
is_weekend <- ifelse(day_of_week %in% c("Saturday", "Sunday"), "Weekend", "Weekday")

weather_condition <- sample(
  c("Clear", "Moderate Rain", "Heavy Rain"),
  size = n_raw,
  replace = TRUE,
  prob = c(0.70, 0.20, 0.10)
)
weather_condition[sample(1:n_raw, 41)] <- NA

pre_departure_lag <- pmax(0, rnorm(n_raw, mean = 6.0, sd = 4.0))

mean_base <- ifelse(hours < 6.5, 3.0,
                    ifelse(hours < 9.5, 13.3,
                           ifelse(hours < 16.0, 6.4,
                                  ifelse(hours < 20.0, 16.5, 3.4))))

weather_mult <- ifelse(is.na(weather_condition), 1.0,
                       ifelse(weather_condition == "Clear", 1.0,
                              ifelse(weather_condition == "Moderate Rain", 1.6, 2.8)))

traffic_delay_min <- rgamma(n_raw, shape = 2.0, scale = (mean_base * weather_mult) / 2.0)

# Eksaktong 64 uncleaned entries (1868 unique - 64 invalid = 1804 analysis-ready)
# 12 missing + 5 negative + 1 extreme + 46 outage/corrupted rows
invalid_indices <- 1:64
traffic_delay_min[invalid_indices[1:12]] <- NA
traffic_delay_min[invalid_indices[13:17]] <- -2.5
traffic_delay_min[invalid_indices[18]] <- 255.0
traffic_delay_min[invalid_indices[19:64]] <- NA

raw_transit_data <- data.frame(
  trip_id = trip_ids,
  timestamp = timestamps,
  departure_hour = round(hours, 2),
  day_of_week = day_of_week,
  is_weekend = is_weekend,
  weather_condition = weather_condition,
  pre_departure_congestion_lag = round(pre_departure_lag, 2),
  traffic_delay_min = round(traffic_delay_min, 2),
  baseline_duration_min = 42.0,
  stringsAsFactors = FALSE
)

# ------------------------------------------------------------------------------
# 2. Section II-A: Importing at Pag-audit ng Dataset
# ------------------------------------------------------------------------------
cat("===================================================================\n")
cat("A. IMPORTING AND DESCRIBING THE DATASET\n")
cat("===================================================================\n")

print(dim(raw_transit_data))
print(names(raw_transit_data))
str(raw_transit_data)

# Pipeline quarantine: Alisin ang duplicate trip_ids
cleaned_data <- raw_transit_data[!duplicated(raw_transit_data$trip_id), ]

# Forward fill para sa weather condition
for (i in 2:nrow(cleaned_data)) {
  if (is.na(cleaned_data$weather_condition[i])) {
    cleaned_data$weather_condition[i] <- cleaned_data$weather_condition[i - 1]
  }
}
cleaned_data$weather_condition[is.na(cleaned_data$weather_condition)] <- "Clear"

# Pagsala sa mga analysis-ready na records (valid target values)
analysis_data <- cleaned_data %>%
  filter(!is.na(traffic_delay_min)) %>%
  filter(traffic_delay_min >= 0.0 & traffic_delay_min <= 240.0)

# Verification check
stopifnot(nrow(analysis_data) == 1804 && ncol(analysis_data) == 9)
cat(sprintf("Confirmed: analysis-ready dataset has %d rows and %d columns.\n", 
            nrow(analysis_data), ncol(analysis_data)))

# ------------------------------------------------------------------------------
# 3. Section II-B: Paghahanda ng Operational Factors
# ------------------------------------------------------------------------------
cat("\n===================================================================\n")
cat("B. PREPARING OPERATIONAL PERIODS AND ORDERED FACTORS\n")
cat("===================================================================\n")

analysis_data <- analysis_data %>%
  mutate(
    period_group = case_when(
      departure_hour >= 5.0  & departure_hour < 6.5  ~ "Early Morning (05:00-06:29)",
      departure_hour >= 6.5  & departure_hour < 9.5  ~ "AM Peak (06:30-09:29)",
      departure_hour >= 9.5  & departure_hour < 16.0 ~ "Midday Trough (09:30-15:59)",
      departure_hour >= 16.0 & departure_hour < 20.0 ~ "PM Peak (16:00-19:59)",
      TRUE                                           ~ "Late Evening (20:00-21:45)"
    ),
    period_group = factor(
      period_group,
      levels = c(
        "Early Morning (05:00-06:29)",
        "AM Peak (06:30-09:29)",
        "Midday Trough (09:30-15:59)",
        "PM Peak (16:00-19:59)",
        "Late Evening (20:00-21:45)"
      )
    ),
    weather_condition = factor(
      weather_condition,
      levels = c("Clear", "Moderate Rain", "Heavy Rain")
    ),
    is_weekend = factor(is_weekend, levels = c("Weekday", "Weekend"))
  )

print(head(analysis_data %>% select(trip_id, departure_hour, period_group, weather_condition, traffic_delay_min), 6))

# ------------------------------------------------------------------------------
# 4. Section II-C: Numerical Summaries at Profile Tables
# ------------------------------------------------------------------------------
cat("\n===================================================================\n")
cat("C. NUMERICAL SUMMARIES AND PROFILE TABLES\n")
cat("===================================================================\n")

make_profile_table <- function(df, var_name) {
  df %>%
    group_by({{ var_name }}) %>%
    summarise(n = n(), .groups = "drop") %>%
    mutate(percent = round((n / sum(n)) * 100, 1))
}

period_table  <- make_profile_table(analysis_data, period_group)
weather_table <- make_profile_table(analysis_data, weather_condition)
day_table     <- make_profile_table(analysis_data, is_weekend)

cat("--- Profile: Operating Periods ---\n")
print(period_table)
cat("\n--- Profile: Weather Conditions ---\n")
print(weather_table)
cat("\n--- Profile: Day Type ---\n")
print(day_table)

numerical_summary_table <- bind_rows(
  analysis_data %>%
    summarise(
      Variable = "traffic_delay_min",
      Valid_Sample_Size = n(),
      Mean = round(mean(traffic_delay_min), 2),
      Median = round(median(traffic_delay_min), 2),
      SD = round(sd(traffic_delay_min), 2),
      Min = round(min(traffic_delay_min), 2),
      Max = round(max(traffic_delay_min), 2)
    ),
  analysis_data %>%
    summarise(
      Variable = "pre_departure_lag",
      Valid_Sample_Size = n(),
      Mean = round(mean(pre_departure_congestion_lag), 2),
      Median = round(median(pre_departure_congestion_lag), 2),
      SD = round(sd(pre_departure_congestion_lag), 2),
      Min = round(min(pre_departure_congestion_lag), 2),
      Max = round(max(pre_departure_congestion_lag), 2)
    )
)

cat("\n--- Numerical Summary Table ---\n")
print(numerical_summary_table)

# ------------------------------------------------------------------------------
# 5. Section II-D: Pagkumpara sa Bawat Operating Group
# ------------------------------------------------------------------------------
cat("\n===================================================================\n")
cat("D. COMPARING OPERATING GROUPS\n")
cat("===================================================================\n")

operating_group_comparison <- analysis_data %>%
  group_by(period_group) %>%
  summarise(
    Valid_Sample_Size = n(),
    Mean_Delay = round(mean(traffic_delay_min), 2),
    Median_Delay = round(median(traffic_delay_min), 2),
    SD_Delay = round(sd(traffic_delay_min), 2),
    P90_Delay = round(quantile(traffic_delay_min, 0.90), 2),
    .groups = "drop"
  )

print(operating_group_comparison)

# ------------------------------------------------------------------------------
# 6. Section II-E: Data Visualizations
# ------------------------------------------------------------------------------
p1 <- ggplot(analysis_data, aes(x = period_group, y = traffic_delay_min, fill = period_group)) +
  geom_boxplot(outlier.shape = NA, alpha = 0.65, color = "#2c3e50") +
  geom_jitter(width = 0.22, alpha = 0.25, size = 1.1, color = "#1a252f") +
  scale_fill_brewer(palette = "Blues") +
  labs(
    title = "Distribution of Residual Delay Across Operational Time Periods",
    subtitle = "Feeder corridor departures (n = 1,804 slots)",
    x = "Operational Period",
    y = expression("Residual Delay " * Delta * tau[traffic] * " (minutes)")
  ) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "none", axis.text.x = element_text(angle = 15, hjust = 1, face = "bold"))

p2 <- ggplot(analysis_data, aes(x = traffic_delay_min, fill = is_weekend)) +
  geom_density(alpha = 0.55, color = "black", linewidth = 0.4) +
  scale_fill_manual(values = c("Weekday" = "#e74c3c", "Weekend" = "#3498db")) +
  scale_x_continuous(limits = c(0, 45), breaks = seq(0, 45, 10)) +
  labs(
    title = "Density of Residual Delay: Weekday vs. Weekend",
    x = "Residual Delay (minutes)",
    y = "Density",
    fill = "Day Type"
  ) +
  theme_minimal(base_size = 11) +
  theme(plot.title = element_text(face = "bold", size = 11), legend.position = "bottom")

p3 <- ggplot(analysis_data, aes(x = traffic_delay_min, fill = weather_condition)) +
  geom_density(alpha = 0.55, color = "black", linewidth = 0.4) +
  scale_fill_manual(values = c("Clear" = "#2ecc71", "Moderate Rain" = "#f39c12", "Heavy Rain" = "#9b59b6")) +
  scale_x_continuous(limits = c(0, 45), breaks = seq(0, 45, 10)) +
  labs(
    title = "Density of Residual Delay Across Weather Severities",
    x = "Residual Delay (minutes)",
    y = "Density",
    fill = "Precipitation"
  ) +
  theme_minimal(base_size = 11) +
  theme(plot.title = element_text(face = "bold", size = 11), legend.position = "bottom")

print(p1)
p_combined_density <- gridExtra::grid.arrange(p2, p3, ncol = 2)

ggsave("plot_boxplot_period.png", plot = p1, width = 8, height = 5, dpi = 300)
ggsave("plot_combined_density.png", plot = p_combined_density, width = 11, height = 4.5, dpi = 300)

# ------------------------------------------------------------------------------
# 7. Section II-F: One-Way ANOVA at Diagnostics
# ------------------------------------------------------------------------------
cat("\n===================================================================\n")
cat("F. PERFORMING AND INTERPRETING ONE-WAY ANOVA\n")
cat("===================================================================\n")

anova_model <- aov(traffic_delay_min ~ period_group, data = analysis_data)
anova_summary <- summary(anova_model)
print(anova_summary)

group_sds <- analysis_data %>%
  group_by(period_group) %>%
  summarise(sd_val = sd(traffic_delay_min), .groups = "drop") %>%
  pull(sd_val)

sd_ratio <- max(group_sds) / min(group_sds)
cat(sprintf("\nLargest SD / Smallest SD = %.2f\n", sd_ratio))

par(mfrow = c(1, 2))
plot(anova_model, which = 1, col = rgb(0.2, 0.4, 0.6, 0.4), pch = 16)
plot(anova_model, which = 2, col = rgb(0.2, 0.4, 0.6, 0.4), pch = 16)
par(mfrow = c(1, 1))

cat("\nSensitivity check: Welch's one-way ANOVA\n")
welch_test <- oneway.test(traffic_delay_min ~ period_group, data = analysis_data, var.equal = FALSE)
print(welch_test)

ss_between <- anova_summary[[1]]["period_group", "Sum Sq"]
ss_residuals <- anova_summary[[1]]["Residuals", "Sum Sq"]
eta_squared <- ss_between / (ss_between + ss_residuals)

cat(sprintf("\nF-statistic: F(%.2f, %.2f) = %.3f, p-value = %e\n",
            anova_summary[[1]]["period_group", "Df"],
            anova_summary[[1]]["Residuals", "Df"],
            anova_summary[[1]]["period_group", "F value"],
            anova_summary[[1]]["period_group", "Pr(>F)"]))
cat(sprintf("Effect Size (Eta-squared): %.4f (%.1f%% ng delay variance ay dahil sa time period)\n",
            eta_squared, eta_squared * 100))

if (anova_summary[[1]]["period_group", "Pr(>F)"] < 0.05) {
  cat("\nDecision: p < 0.05 -> Reject H0.\n")
  cat("May statistical evidence na magkakaiba ang mean residual traffic delay sa iba't ibang operational time periods.\n")
}