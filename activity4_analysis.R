# =====================================================================
# Group 12 - Activity 4 analysis (fresh script)
# Reads route_trips.csv, cleans it, summarises it, and runs ANOVA + Welch.
# HOW TO RUN IN RSTUDIO:
#   1. Put this file and route_trips.csv in the same folder.
#   2. Session > Set Working Directory > To Source File Location
#   3. Click "Source" (top right of this panel), or press Ctrl+Shift+S.
# Plots are saved as PNG files in the same folder.
# =====================================================================

# ---- 0. Packages (installed once if missing) -------------------------
for (p in c("dplyr", "ggplot2")) {
  if (!requireNamespace(p, quietly = TRUE)) install.packages(p)
}
library(dplyr)
library(ggplot2)

# ---- 1. Import and audit ---------------------------------------------
raw <- read.csv("route_trips.csv", stringsAsFactors = FALSE)
cat("\n=== 1. IMPORT ===\n")
cat("Raw dimensions (rows, columns):", dim(raw), "\n")   # expect 1871 and 9
print(names(raw))
str(raw)

raw$timestamp <- as.POSIXct(raw$timestamp, format = "%Y-%m-%d %H:%M:%S",
                            tz = "Asia/Manila")
if (any(is.na(raw$timestamp))) {
  # some rows may have no time part; try the date-only format
  raw$timestamp <- as.POSIXct(read.csv("route_trips.csv")$timestamp,
                              tz = "Asia/Manila")
}

# ---- 2. Clean --------------------------------------------------------
n_raw       <- nrow(raw)
dup_rows    <- sum(duplicated(raw$trip_id))
data        <- raw[!duplicated(raw$trip_id), ]
n_missing   <- sum(is.na(data$traffic_delay_min))
data        <- data[!is.na(data$traffic_delay_min), ]
n_out_range <- sum(data$traffic_delay_min < 0 | data$traffic_delay_min > 240)
data        <- data[data$traffic_delay_min >= 0 & data$traffic_delay_min <= 240, ]

cat("\n=== 2. CLEANING ===\n")
cat("Raw rows:", n_raw, "\n")
cat("Duplicate trip_id removed:", dup_rows, "\n")
cat("Missing delay removed:", n_missing, "\n")
cat("Delay outside 0-240 removed:", n_out_range, "\n")
cat("Analysis-ready rows:", nrow(data), "\n")           # expect 1804

# ---- 3. Operating-period groups --------------------------------------
hour_dec <- as.numeric(format(data$timestamp, "%H")) +
            as.numeric(format(data$timestamp, "%M")) / 60

data <- data %>%
  mutate(period_group = case_when(
    hour_dec >= 5    & hour_dec < 6.5 ~ "Early Morning",
    hour_dec >= 6.5  & hour_dec < 9.5 ~ "AM Peak",
    hour_dec >= 9.5  & hour_dec < 16  ~ "Midday Trough",
    hour_dec >= 16   & hour_dec < 20  ~ "PM Peak",
    TRUE                              ~ "Late Evening"),
    period_group = factor(period_group,
      levels = c("Early Morning", "AM Peak", "Midday Trough",
                 "PM Peak", "Late Evening")),
    weather_condition = factor(weather_condition,
      levels = c("Clear", "Moderate Rain", "Heavy Rain")),
    day_type = ifelse(is_weekend == 1, "Weekend", "Weekday"))

cat("\nFinal dimensions:", dim(data), "\n")             # expect 1804 and 10

# ---- 4. Numerical summaries ------------------------------------------
cat("\n=== 3. FREQUENCIES ===\n")
period_tab <- table(data$period_group)
print(period_tab)
print(round(100 * prop.table(period_tab), 1))
weather_tab <- table(data$weather_condition)
print(weather_tab)
print(round(100 * prop.table(weather_tab), 1))
print(table(data$day_type))

cat("\n=== 4. DELAY SUMMARY (overall) ===\n")
print(summary(data$traffic_delay_min))
cat("SD:", round(sd(data$traffic_delay_min), 2), "\n")
cat("\nLag index summary:\n")
print(summary(data$pre_departure_congestion_lag))
cat("SD:", round(sd(data$pre_departure_congestion_lag), 2), "\n")

cat("\n=== 5. DELAY BY PERIOD ===\n")
by_period <- data %>%
  group_by(period_group) %>%
  summarise(n = n(),
            mean   = round(mean(traffic_delay_min), 2),
            median = round(median(traffic_delay_min), 2),
            sd     = round(sd(traffic_delay_min), 2),
            p90    = round(quantile(traffic_delay_min, 0.90), 2),
            .groups = "drop")
print(as.data.frame(by_period))
cat("Largest SD / smallest SD:",
    round(max(by_period$sd) / min(by_period$sd), 2), "\n")   # Activity 4: 4.95

# ---- 5. Graphs --------------------------------------------------------
p1 <- ggplot(data, aes(period_group, traffic_delay_min)) +
  geom_boxplot(outlier.shape = NA) +
  geom_jitter(width = 0.2, alpha = 0.25, size = 0.8) +
  labs(title = "Traffic delay by operating period",
       x = "Operating period", y = "Traffic delay (min)") +
  theme_minimal()
ggsave("fig1_boxplot_by_period.png", p1, width = 8, height = 5, dpi = 150)

p2 <- ggplot(data, aes(traffic_delay_min, fill = day_type)) +
  geom_density(alpha = 0.4) + xlim(0, 80) +
  labs(title = "Delay density: weekday vs weekend",
       x = "Traffic delay (min)", y = "Density", fill = "Day type") +
  theme_minimal()
ggsave("fig2_density_daytype.png", p2, width = 7, height = 4.5, dpi = 150)

p3 <- ggplot(data, aes(traffic_delay_min, fill = weather_condition)) +
  geom_density(alpha = 0.4) + xlim(0, 80) +
  labs(title = "Delay density by weather",
       x = "Traffic delay (min)", y = "Density", fill = "Weather") +
  theme_minimal()
ggsave("fig3_density_weather.png", p3, width = 7, height = 4.5, dpi = 150)

# ---- 6. One-way ANOVA -------------------------------------------------
cat("\n=== 6. ONE-WAY ANOVA ===\n")
fit <- aov(traffic_delay_min ~ period_group, data = data)
print(summary(fit))

tab <- summary(fit)[[1]]
ss_between <- tab[["Sum Sq"]][1]
ss_within  <- tab[["Sum Sq"]][2]
eta2 <- ss_between / (ss_between + ss_within)
cat("Eta-squared:", round(eta2, 3), "\n")                # Activity 4: 0.226

cat("\n=== 7. WELCH'S ANOVA (unequal variances) ===\n")
print(oneway.test(traffic_delay_min ~ period_group, data = data, var.equal = FALSE))

# ---- 7. Diagnostics ---------------------------------------------------
png("fig4_residuals_vs_fitted.png", width = 900, height = 600, res = 120)
plot(fit, which = 1)
dev.off()
png("fig5_qq_plot.png", width = 900, height = 600, res = 120)
plot(fit, which = 2)
dev.off()

# ---- 8. Optional: which pairs differ? (Holm-adjusted, unequal variances)
cat("\n=== 8. PAIRWISE COMPARISONS (Welch t-tests, Holm adjustment) ===\n")
print(pairwise.t.test(data$traffic_delay_min, data$period_group,
                      pool.sd = FALSE, p.adjust.method = "holm"))

cat("\nDone. Copy the numbers above into Section 4 of the paper.\n")
