"""
Group 12 - Synthetic data generator (seed 12).
Creates: route_trips.csv, terminal_tally.csv, fleet_params.csv
Run:  python generate_data.py
All delay data are SYNTHETIC. Targets follow the Activity 4 console numbers.
"""
import numpy as np, pandas as pd

SEED = 12
rng = np.random.default_rng(SEED)

# ---------- 1. schedule: 28 days x 68 slots (05:00-21:45, every 15 min) ----------
days = pd.date_range("2026-08-03", "2026-08-30", freq="D")
slots = [pd.Timedelta(hours=5) + pd.Timedelta(minutes=15 * k) for k in range(68)]
df = pd.DataFrame([(d + s) for d in days for s in slots], columns=["timestamp"])
df["departure_hour"] = df.timestamp.dt.hour
df["day_of_week"] = df.timestamp.dt.day_name().str[:3]
dow = df.timestamp.dt.dayofweek
df["is_weekend"] = (dow >= 5).astype(int)
df["is_holiday"] = (df.timestamp.dt.date == pd.Timestamp("2026-08-21").date()).astype(int)  # Ninoy Aquino Day
hm = df.timestamp.dt.hour + df.timestamp.dt.minute / 60
period = pd.cut(hm, [0, 6.5, 9.5, 16, 20, 24], right=False,
                labels=["Early Morning", "AM Peak", "Midday Trough", "PM Peak", "Late Evening"])
df["period_group"] = period.astype(str)

# ---------- 2. weather: persistent hourly episodes (about 72/18/9 %) ----------
n_hours = len(days) * 17
w = np.zeros(n_hours, dtype=int)
for i in range(1, n_hours):
    r = rng.random()
    if w[i-1] == 0:   w[i] = 0 if r < 0.935 else (1 if r < 0.98 else 2)
    elif w[i-1] == 1: w[i] = 1 if r < 0.60 else (0 if r < 0.85 else 2)
    else:             w[i] = 2 if r < 0.50 else (1 if r < 0.80 else 0)
df["weather_code"] = np.repeat(w, 4)[:len(df)]

# ---------- 3. traffic delay: autocorrelated congestion x period x weather ----------
z = np.zeros(len(df)); z[0] = rng.normal()
for i in range(1, len(df)):
    z[i] = 0.85 * z[i-1] + np.sqrt(1 - 0.85**2) * rng.normal()
base_scale = df.period_group.map({"Early Morning": 3.5, "AM Peak": 15, "Midday Trough": 9.3,
                                  "PM Peak": 21.5, "Late Evening": 4.0}).values
wx = df.weather_code.map({0: 0.75, 1: 1.25, 2: 2.2}).values
dayf = np.where(dow == 4, 1.15, 1.0) * np.where(df.is_weekend == 1, 0.8, 1.0) * np.where(df.is_holiday == 1, 0.8, 1.0)
delay = base_scale * wx * dayf * np.exp(0.75 * z + 0.35 * rng.normal(size=len(df)))
# rare incidents (bottlenecks)
inc = rng.random(len(df)) < 0.012
delay = delay + inc * rng.gamma(3, 10, len(df))
# calibrate each period to target mean / SD (Activity 4: SD ratio 4.95, overall mean 12.0)
TARGET = {"Early Morning": (3.5, 3.9), "AM Peak": (15.0, 8.5), "Midday Trough": (9.3, 8.5),
          "PM Peak": (21.5, 19.3), "Late Evening": (4.0, 4.5)}
for p, (m, s) in TARGET.items():
    idx = (df.period_group == p).values
    x = delay[idx]; delay[idx] = m + (x - x.mean()) / x.std() * s
delay = np.clip(delay, 0.2, None)
# one big AM incident (Activity 4 maximum 200.39 min)
am = np.where((df.period_group == "AM Peak").values)[0]
big = am[len(am) // 2]; delay[big] = 200.39

# lag feature: congestion index seen 15 min before departure (mean ~6.3, SD ~3.8)
prev = np.roll(delay, 1); prev[0] = delay[0]
lag = np.log1p(prev) + 0.25 * rng.normal(size=len(df))
lag = 6.28 + (lag - lag.mean()) / lag.std() * 3.80
df["pre_departure_congestion_lag"] = np.clip(lag, 0, 21.35).round(2)
df["traffic_delay_min"] = delay.round(2)
df["weather_condition"] = df.weather_code.map({0: "Clear", 1: "Moderate Rain", 2: "Heavy Rain"})

# ---------- 4. inject the data-quality problems from Activity 3 ----------
# 4a. three outage windows -> 36 missing slots (no rows at all)
drop = set()
mid = df[(df.period_group == "Midday Trough") & (df.timestamp.dt.day == 11)].index[2:14]
pm  = df[(df.period_group == "PM Peak") & (df.timestamp.dt.day == 19)].index[0:12]
amw = df[(df.period_group == "AM Peak") & (df.timestamp.dt.day == 25)].index[0:12]
drop = set(mid) | set(pm) | set(amw)
# 4b. 64 invalid targets, placed so the cleaned period counts match Activity 4
need = {"Early Morning": 6, "Midday Trough": 26, "PM Peak": 20, "Late Evening": 12}
bad = []
for p, k in need.items():
    pool = df[(df.period_group == p) & (~df.index.isin(drop))].index.values
    bad += list(rng.choice(pool, k, replace=False))
bad = np.array(bad); rng.shuffle(bad)
df.loc[bad[:50], "traffic_delay_min"] = np.nan          # missing
df.loc[bad[50:59], "traffic_delay_min"] = -rng.uniform(0.5, 6, 9).round(2)   # negative
df.loc[bad[59:], "traffic_delay_min"] = rng.uniform(250, 400, 5).round(2)    # impossible (>240)
df = df.drop(index=list(drop)).reset_index(drop=True)
# 4c. three duplicate trip records
df["trip_id"] = [f"T{i+1:05d}" for i in range(len(df))]
dups = df.sample(3, random_state=SEED)
df = pd.concat([df, dups]).sort_values("timestamp", kind="stable").reset_index(drop=True)

out = df[["trip_id", "timestamp", "departure_hour", "day_of_week", "is_weekend", "is_holiday",
          "weather_condition", "pre_departure_congestion_lag", "traffic_delay_min"]]
out.to_csv("route_trips.csv", index=False)

# ---------- 5. terminal passenger tally (336 intervals, Negative Binomial) ----------
spec = [("Weekday AM Peak", 56, 12.9, 3.20), ("Weekday Midday", 104, 7.2, 2.56),
        ("Weekday PM Peak", 64, 17.8, 4.19), ("Weekend", 112, 9.7, 1.65)]
rows = []
for name, n, m, r in spec:
    cnt = rng.negative_binomial(m / (r - 1), 1 / r, n)
    rows += [(name, i + 1, c) for i, c in enumerate(cnt)]
pd.DataFrame(rows, columns=["period", "interval_no", "passengers_per_15min"]).to_csv("terminal_tally.csv", index=False)
pd.DataFrame([dict(parameter="N_fleet", value=6), dict(parameter="capacity_C", value=14),
              dict(parameter="baseline_round_trip_min", value=42.0),
              dict(parameter="H_max_min", value=6)]).to_csv("fleet_params.csv", index=False)

# ---------- 6. self-check against Activity 4 ----------
c = out.drop_duplicates("trip_id").dropna(subset=["traffic_delay_min"])
c = c[(c.traffic_delay_min >= 0) & (c.traffic_delay_min <= 240)].copy()
c["period"] = pd.cut(c.timestamp.dt.hour + c.timestamp.dt.minute / 60, [0, 6.5, 9.5, 16, 20, 24], right=False,
                     labels=["Early Morning", "AM Peak", "Midday Trough", "PM Peak", "Late Evening"])
print(f"raw rows {len(out)}, distinct ids {out.trip_id.nunique()}, analysis-ready {len(c)}  (target 1871 / 1868 / 1804)")
print("delay mean/median/SD/min/max:", c.traffic_delay_min.mean().round(2), c.traffic_delay_min.median().round(2),
      c.traffic_delay_min.std().round(2), c.traffic_delay_min.min(), c.traffic_delay_min.max(), " (target 12.00/7.52/13.82/0.20/200.39)")
print("lag mean/median/SD/max:", c.pre_departure_congestion_lag.mean().round(2), c.pre_departure_congestion_lag.median().round(2),
      c.pre_departure_congestion_lag.std().round(2), c.pre_departure_congestion_lag.max(), " (target 6.28/6.12/3.80/21.35)")
g = c.groupby("period", observed=True).traffic_delay_min.agg(["count", "mean", "median", "std"]).round(2); print(g)
print("weather %:", (c.weather_condition.value_counts(normalize=True) * 100).round(1).to_dict(), " (target 72.2/18.4/9.4)")
gm = c.groupby("period", observed=True).traffic_delay_min
ssb = sum(len(x) * (x.mean() - c.traffic_delay_min.mean()) ** 2 for _, x in gm)
sst = ((c.traffic_delay_min - c.traffic_delay_min.mean()) ** 2).sum()
print("eta^2:", round(ssb / sst, 3), " SD ratio:", round(g["std"].max() / g["std"].min(), 2), " (target 0.226 / 4.95)")
