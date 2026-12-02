"""
Group 12 - Terminal dispatch simulation: FIFO (Fill-and-Go) vs Paced Headway.
Run:  python terminal_sim.py
Needs: pip install simpy numpy pandas
"""
import numpy as np
import pandas as pd
import simpy

# ---------------- 1. SETTINGS (agree on these with your teammate) ----------------
P = dict(
    N=6,              # vehicles in the fleet
    C=14,             # seats per vehicle
    BASE=42.0,        # uncongested ROUND-TRIP minutes
    HMIN=0.0,         # minimum hold target (min)
    HMAX=6.0,         # maximum hold target (min)
    SIM_MIN=300,      # total simulated minutes
    WARMUP=60,        # ignore the first 60 min (fleet starts all at terminal)
    LAM15=17.8,       # mean passengers per 15 min (PM peak, Activity 3)
    VMR=4.19,         # variance/mean ratio of arrivals (PM peak, Activity 3)
    DELAY_MEAN=21.6,  # mean traffic delay in PM peak (Activity 3)
    DELAY_CV=0.89,    # delay std / mean  (12.4 / 16.5 in Activity 3)
    PRED_SD=8.6,      # PLACEHOLDER model error (~MAE 4.4). Replace with real predictions.
    BUNCH_H=8.0,      # departures closer than this (min) count as "bunched"
    BUNCH_PEN=0.0,    # extra trip minutes per minute of shortfall. 0 = bunching costs nothing
                      # (ASSUMPTION - the benefit of pacing only appears if this is > 0)
)

# ---------------- 2. RANDOM INPUTS (same seed => same inputs for both policies) ----
def make_delays(rng, n, mean, cv, rho=0.8):
    """Traffic delay (min) for each 15-min slot; positive, right-skewed, autocorrelated."""
    s2 = np.log(1 + cv**2); mu = np.log(mean) - s2 / 2
    z = np.zeros(n); z[0] = rng.normal()
    for i in range(1, n):
        z[i] = rho * z[i-1] + np.sqrt(1 - rho**2) * rng.normal()
    return np.exp(mu + np.sqrt(s2) * z)

def make_arrivals(rng, T, lam15, vmr):
    """Negative Binomial passenger counts per 15 min, spread randomly inside each slot."""
    p = 1.0 / vmr; n = lam15 / (vmr - 1.0)
    times = []
    for k in range(int(np.ceil(T / 15))):
        cnt = rng.negative_binomial(n, p)
        times.extend(k * 15 + rng.uniform(0, 15, cnt))
    return np.sort(np.array([a for a in times if a < T]))

# ---------------- 3. ONE SIMULATION RUN ------------------------------------------
def run_once(policy, seed, P=P):
    assert policy in ("fifo", "paced")
    rng = np.random.default_rng(seed)
    T, C, N = P["SIM_MIN"], P["C"], P["N"]
    delays = make_delays(rng, T // 15 + 20, P["DELAY_MEAN"], P["DELAY_CV"])
    arrivals = make_arrivals(rng, T, P["LAM15"], P["VMR"])
    noise = rng.normal(0, P["PRED_SD"], T + 2)          # model prediction errors

    def true_delay(t): return delays[int(t // 15)]
    def predict_delay(t):                                # <-- swap in Joshua's predictions here
        return max(0.0, true_delay(t) + noise[int(t)])

    env = simpy.Environment()
    st = dict(line=list(range(N)), queue=[], onboard=[], last_dep=-999.0,
              release_at=None, idx=0, waits=[], deps=[], starve=0, qlen=[])

    def trip(veh, duration):
        yield env.timeout(duration)
        st["line"].append(veh)                           # vehicle is back at the terminal

    def terminal():
        while env.now < T:
            t = env.now
            while st["idx"] < len(arrivals) and arrivals[st["idx"]] <= t:
                st["queue"].append(arrivals[st["idx"]]); st["idx"] += 1
            if st["line"]:                               # a vehicle is at the bay: board
                take = min(C - len(st["onboard"]), len(st["queue"]))
                st["onboard"] += st["queue"][:take]; del st["queue"][:take]
                if len(st["onboard"]) == C:              # vehicle is full
                    if st["release_at"] is None:
                        if policy == "fifo":
                            st["release_at"] = t
                        else:
                            tau_hat = P["BASE"] + predict_delay(t)
                            h = min(max(tau_hat / N, P["HMIN"]), P["HMAX"])
                            st["release_at"] = max(t, st["last_dep"] + h)
                    if t >= st["release_at"]:            # depart
                        veh = st["line"].pop(0)
                        gap = t - st["last_dep"]
                        extra = P["BUNCH_PEN"] * max(0.0, P["BUNCH_H"] - gap)
                        st["waits"] += [t - a for a in st["onboard"] if a >= P["WARMUP"]]
                        st["deps"].append(t)
                        st["onboard"] = []; st["last_dep"] = t; st["release_at"] = None
                        env.process(trip(veh, P["BASE"] + true_delay(t) + extra))
            if t >= P["WARMUP"]:
                st["qlen"].append(len(st["queue"]))
                if not st["line"] and len(st["queue"]) > 0:
                    st["starve"] += 1
            yield env.timeout(1)

    env.process(terminal())
    env.run(until=T)

    # passengers still waiting at the end are counted with their wait so far
    left = [T - a for a in list(st["queue"]) + list(st["onboard"]) if a >= P["WARMUP"]]
    allw = st["waits"] + left
    deps = [d for d in st["deps"] if d >= P["WARMUP"]]
    return dict(policy=policy, seed=seed,
                mean_wait=np.mean(allw) if allw else np.nan,
                max_queue=max(st["qlen"]), p95_queue=np.percentile(st["qlen"], 95),
                starve_min=st["starve"],
                headway_sd=np.std(np.diff(deps)) if len(deps) > 2 else np.nan,
                n_departures=len(deps))

# ---------------- 4. RUN MANY SEEDS, COMPARE -------------------------------------
def compare(n_seeds=30, P=P):
    rows = [run_once(pol, s, P) for s in range(n_seeds) for pol in ("fifo", "paced")]
    df = pd.DataFrame(rows)
    summary = df.groupby("policy").agg(["mean", "std"]).drop(columns="seed", level=0)
    return df, summary

if __name__ == "__main__":
    import sys
    from scipy import stats
    tag = sys.argv[1] if len(sys.argv) > 1 else "main"      # e.g. python terminal_sim.py hmax10
    df, summary = compare(30)
    pd.set_option("display.width", 200)
    print(summary.round(2).T)
    df.to_csv(f"results_by_seed_{tag}.csv", index=False)     # one CSV per run, nothing overwritten
    f = df[df.policy == "fifo"].set_index("seed"); p = df[df.policy == "paced"].set_index("seed")
    print("\nPaired change (paced - fifo) over seeds: mean, 95% CI, p-value (paired t-test)")
    for c in ["mean_wait", "max_queue", "p95_queue", "starve_min", "headway_sd"]:
        d = (p[c] - f[c]).dropna(); m = d.mean(); se = d.std(ddof=1) / np.sqrt(len(d))
        h = stats.t.ppf(0.975, len(d) - 1) * se; pv = stats.ttest_1samp(d, 0).pvalue
        print(f"{c:12s} {m:7.2f}  [{m-h:6.2f}, {m+h:6.2f}]  p={pv:.4f}")
