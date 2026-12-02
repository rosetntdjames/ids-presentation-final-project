# =====================================================================
# Group 12 - Hands-on statistical tools in RStudio (picture version)
# Every statistical block saves its result as a PNG picture of the R
# output (shot_01 ... shot_10) and some blocks also save a graph (fig_*).
# HOW TO RUN:
#   1. Put this file, route_trips.csv and the four results_by_seed_*.csv
#      files (main, hmax10, n5, n8) in ONE folder.
#   2. Session > Set Working Directory > To Source File Location
#   3. Click Source. PNG files appear in the same folder.
# =====================================================================

for (p in c("dplyr", "ggplot2")) {
  if (!requireNamespace(p, quietly = TRUE)) install.packages(p)
}
library(dplyr)
library(ggplot2)

# ---- helper: run code, print it, and save the printed output as a picture
shot <- function(file, title, code) {
  lines <- capture.output({ force(code); invisible(NULL) })
  cat("\n=====", title, "=====\n")
  cat(lines, sep = "\n")
  n   <- length(lines)
  cx  <- min(0.85, 0.85 * 120 / max(nchar(lines), 120))
  h   <- 60 + (n + 2) * 24
  png(file, width = 1400, height = h, res = 110)
  par(mar = c(0, 0, 0, 0), bg = "white", family = "mono")
  plot.new()
  plot.window(xlim = c(0, 1), ylim = c(n + 2, 0))
  rect(0, 0, 1, 1.5, col = "#1B2A41", border = NA)
  text(0.01, 0.75, title, adj = c(0, 0.5), col = "white", cex = 1.0, font = 2)
  text(0.01, (1:n) + 1.8, lines, adj = c(0, 0.5), cex = cx)
  dev.off()
  invisible(lines)
}

# ---- 0. Import and clean ----------------------------------------------
raw  <- read.csv("route_trips.csv", stringsAsFactors = FALSE)
raw$timestamp <- as.POSIXct(raw$timestamp, tz = "Asia/Manila")
data <- raw[!duplicated(raw$trip_id), ]
data <- data[!is.na(data$traffic_delay_min), ]
data <- data[data$traffic_delay_min >= 0 & data$traffic_delay_min <= 240, ]
hour_dec <- as.numeric(format(data$timestamp, "%H")) +
            as.numeric(format(data$timestamp, "%M")) / 60
data <- data %>%
  mutate(period_group = factor(case_when(
           hour_dec >= 5   & hour_dec < 6.5 ~ "Early Morning",
           hour_dec >= 6.5 & hour_dec < 9.5 ~ "AM Peak",
           hour_dec >= 9.5 & hour_dec < 16  ~ "Midday Trough",
           hour_dec >= 16  & hour_dec < 20  ~ "PM Peak",
           TRUE                             ~ "Late Evening"),
         levels = c("Early Morning", "AM Peak", "Midday Trough",
                    "PM Peak", "Late Evening")),
         weather_condition = factor(weather_condition,
           levels = c("Clear", "Moderate Rain", "Heavy Rain")))
data$day_type <- factor(ifelse(data$is_weekend == 1, "Weekend", "Weekday"),
                        levels = c("Weekday", "Weekend"))
x <- data$traffic_delay_min
cat("Data ready. Rows =", nrow(data), "(expected 1804)\n")

# ---- 1. Descriptive statistics ----------------------------------------
shot("shot_01_descriptive.png", "1. Descriptive statistics of traffic delay", {
  print(summary(x))
  cat("SD:", round(sd(x), 2), "\n")
  cat("Skewness:", round(mean((x - mean(x))^3) / sd(x)^3, 2), "\n\n")
  print(as.data.frame(data %>% group_by(period_group) %>%
    summarise(n = n(), mean = round(mean(traffic_delay_min), 2),
              median = round(median(traffic_delay_min), 2),
              sd = round(sd(traffic_delay_min), 2), .groups = "drop")))
})
png("fig_hist_delay.png", width = 1400, height = 600, res = 130)
par(mfrow = c(1, 2))
hist(x, breaks = 40, col = "#2F6DB5", border = "white",
     main = "Traffic delay (minutes)", xlab = "Delay (min)")
hist(log(x), breaks = 40, col = "#E07A1F", border = "white",
     main = "Log of traffic delay", xlab = "log(delay)")
dev.off()

# ---- 2. Shapiro-Wilk normality test -----------------------------------
shot("shot_02_shapiro.png", "2. Shapiro-Wilk normality test", {
  print(shapiro.test(x))
  print(shapiro.test(log(x)))
})

# ---- 3. Correlation test ----------------------------------------------
shot("shot_03_correlation.png", "3. Correlation: delay vs pre-departure congestion", {
  print(cor.test(data$traffic_delay_min, data$pre_departure_congestion_lag,
                 method = "pearson"))
  print(cor.test(data$traffic_delay_min, data$pre_departure_congestion_lag,
                 method = "spearman", exact = FALSE))
})
g <- ggplot(data, aes(pre_departure_congestion_lag, traffic_delay_min)) +
  geom_point(alpha = 0.3) + geom_smooth(method = "lm", color = "#E07A1F") +
  labs(title = "Delay against congestion reading 15 minutes earlier",
       x = "Pre-departure congestion lag", y = "Traffic delay (min)") +
  theme_minimal()
ggsave("fig_scatter_lag_delay.png", g, width = 7, height = 5, dpi = 150)

# ---- 4. Welch two-sample t-test ---------------------------------------
shot("shot_04_ttest.png", "4. Welch t-test: weekday vs weekend delay", {
  print(t.test(traffic_delay_min ~ day_type, data = data))
})

# ---- 5. Equal-variance tests ------------------------------------------
shot("shot_05_variance.png", "5. Homogeneity of variance across periods", {
  print(bartlett.test(traffic_delay_min ~ period_group, data = data))
  print(fligner.test(traffic_delay_min ~ period_group, data = data))
})

# ---- 6. ANOVA and Welch's ANOVA ---------------------------------------
shot("shot_06_anova.png", "6. One-way ANOVA and Welch's ANOVA", {
  fit <- aov(traffic_delay_min ~ period_group, data = data)
  print(summary(fit))
  tab <- summary(fit)[[1]]
  cat("Eta-squared:", round(tab[["Sum Sq"]][1] / sum(tab[["Sum Sq"]]), 3), "\n\n")
  print(oneway.test(traffic_delay_min ~ period_group, data = data, var.equal = FALSE))
})

# ---- 7. Non-parametric alternative ------------------------------------
shot("shot_07_kruskal.png", "7. Kruskal-Wallis and pairwise Wilcoxon (Holm)", {
  print(kruskal.test(traffic_delay_min ~ period_group, data = data))
  print(pairwise.wilcox.test(data$traffic_delay_min, data$period_group,
                             p.adjust.method = "holm", exact = FALSE))
})

# ---- 8. Chi-square test of independence -------------------------------
shot("shot_08_chisq.png", "8. Chi-square: weather mix vs operating period", {
  ct <- table(data$period_group, data$weather_condition)
  print(ct)
  print(chisq.test(ct))
})

# ---- 9. Multiple linear regression ------------------------------------
lmfit <- lm(traffic_delay_min ~ period_group + weather_condition +
              pre_departure_congestion_lag + day_type, data = data)
shot("shot_09_regression.png", "9. Multiple linear regression of traffic delay", {
  print(summary(lmfit))
  print(round(confint(lmfit), 2))
})
png("fig_regression_diagnostics.png", width = 1400, height = 1100, res = 130)
par(mfrow = c(2, 2)); plot(lmfit); dev.off()

# ---- 10. Simulation results: paired tests -----------------------------
files <- c(main = "results_by_seed_main.csv", hmax10 = "results_by_seed_hmax10.csv",
           n5 = "results_by_seed_n5.csv", n8 = "results_by_seed_n8.csv")
measures <- c("mean_wait", "starve_min", "headway_sd", "max_queue", "p95_queue")
out <- data.frame()
for (nm in names(files)) {
  if (!file.exists(files[[nm]])) { cat("Missing file:", files[[nm]], "\n"); next }
  s <- read.csv(files[[nm]])
  f <- s[s$policy == "fifo", ];  f <- f[order(f$seed), ]
  p <- s[s$policy == "paced", ]; p <- p[order(p$seed), ]
  for (m in measures) {
    d  <- p[[m]] - f[[m]]
    tt <- t.test(p[[m]], f[[m]], paired = TRUE)
    wt <- wilcox.test(p[[m]], f[[m]], paired = TRUE, exact = FALSE)
    out <- rbind(out, data.frame(
      setting = nm, measure = m,
      mean_diff = round(mean(d, na.rm = TRUE), 2),
      ci_low = round(tt$conf.int[1], 2), ci_high = round(tt$conf.int[2], 2),
      p_ttest = signif(tt$p.value, 3), p_wilcoxon = signif(wt$p.value, 3),
      cohens_dz = round(mean(d, na.rm = TRUE) / sd(d, na.rm = TRUE), 2)))
  }
}
shot("shot_10_simulation_paired.png",
     "10. Paced minus FIFO over 30 seeds: paired t-test and Wilcoxon", {
  print(out, row.names = FALSE)
})
if (nrow(out) > 0) {
  g <- ggplot(out, aes(setting, mean_diff, ymin = ci_low, ymax = ci_high)) +
    geom_pointrange(color = "#2F6DB5") +
    geom_hline(yintercept = 0, linetype = "dashed") +
    facet_wrap(~measure, scales = "free_y") +
    labs(title = "Paced minus FIFO: mean difference with 95% CI",
         x = "Setting", y = "Difference (minutes or passengers)") +
    theme_minimal()
  ggsave("fig_paired_differences.png", g, width = 10, height = 6, dpi = 150)
}
if (file.exists(files[["main"]])) {
  s <- read.csv(files[["main"]])
  g <- ggplot(s, aes(policy, mean_wait, fill = policy)) +
    geom_boxplot(alpha = 0.7) + geom_jitter(width = 0.1, alpha = 0.5) +
    labs(title = "Mean passenger wait over 30 seeds (main setting)",
         x = "Policy", y = "Mean wait (min)") +
    theme_minimal() + theme(legend.position = "none")
  ggsave("fig_wait_by_policy.png", g, width = 6, height = 4.5, dpi = 150)
}

cat("\nDone. Look in this folder for shot_01 to shot_10 and the fig_ PNG files.\n")
