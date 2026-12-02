"""
Group 12 - Delay model (for Joshua).  Predicts traffic_delay_min from pre-departure info.
Run:  python train_model.py route_trips.csv
Input columns (Activity 3): timestamp, departure_hour, day_of_week, is_weekend, is_holiday,
                            weather_condition, pre_departure_congestion_lag, traffic_delay_min
Outputs: model_results.csv (MAE/RMSE table), predictions_week4.csv (feed to the simulator)
"""
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
try:
    from lightgbm import LGBMRegressor
    make_gbm = lambda: LGBMRegressor(n_estimators=300, learning_rate=0.05, max_depth=5,
                                     num_leaves=15, min_child_samples=20, random_state=12, verbose=-1)
except ImportError:                                   # fallback so the script still runs
    from sklearn.ensemble import HistGradientBoostingRegressor
    make_gbm = lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=5, random_state=12)

df = pd.read_csv(sys.argv[1], parse_dates=["timestamp"])
df = df.drop_duplicates("trip_id").dropna(subset=["traffic_delay_min"])
df = df[(df.traffic_delay_min >= 0) & (df.traffic_delay_min <= 240)].sort_values("timestamp")
# make every feature numeric (day names -> 0..6, weather words -> 0/1/2)
df["day_of_week"] = df["timestamp"].dt.dayofweek
if not pd.api.types.is_numeric_dtype(df["weather_condition"]):
    df["weather_condition"] = df["weather_condition"].map({"Clear": 0, "Moderate Rain": 1, "Heavy Rain": 2})
df["weather_condition"] = df["weather_condition"].ffill().fillna(0)
df["pre_departure_congestion_lag"] = df["pre_departure_congestion_lag"].fillna(df["pre_departure_congestion_lag"].median())
FEATS = ["departure_hour", "day_of_week", "is_weekend", "is_holiday",
         "weather_condition", "pre_departure_congestion_lag"]
EXOG = FEATS[:-1]                                     # same but without the lagged congestion

# chronological split: first 3 weeks train, last week test  (NO random split)
cut = df.timestamp.min().normalize() + pd.Timedelta(days=21)
train, test = df[df.timestamp < cut], df[df.timestamp >= cut]
y_tr, y_te = train.traffic_delay_min, test.traffic_delay_min

rows, preds = [], {}
def report(name, p):
    rows.append(dict(model=name, MAE=mean_absolute_error(y_te, p),
                     RMSE=np.sqrt(mean_squared_error(y_te, p)))); preds[name] = p

# A. calendar baseline: average delay for each (day_of_week, hour) in training data
cal = train.groupby(["day_of_week", "departure_hour"]).traffic_delay_min.mean()
report("A. Calendar average",
       [cal.get((d, h), y_tr.mean()) for d, h in zip(test.day_of_week, test.departure_hour)])
# B. linear regression
lr = LinearRegression().fit(train[FEATS], y_tr); report("B. Linear regression", np.clip(lr.predict(test[FEATS]), 0, None))
# C. gradient boosting without lagged congestion
g1 = make_gbm().fit(train[EXOG], y_tr); report("C. LightGBM (calendar+weather)", np.clip(g1.predict(test[EXOG]), 0, None))
# D. gradient boosting with lagged congestion  (the selected model)
g2 = make_gbm().fit(train[FEATS], y_tr); report("D. LightGBM (+ lagged congestion)", np.clip(g2.predict(test[FEATS]), 0, None))

res = pd.DataFrame(rows).round(2); print(res.to_string(index=False)); res.to_csv("model_results.csv", index=False)
out = test[["timestamp"]].copy(); out["actual_delay"] = y_te.values
out["predicted_delay"] = preds["D. LightGBM (+ lagged congestion)"]; out.to_csv("predictions_week4.csv", index=False)
if hasattr(g2, "feature_importances_"):
    print("\nFeature importance:"); print(pd.Series(g2.feature_importances_, FEATS).sort_values(ascending=False))
