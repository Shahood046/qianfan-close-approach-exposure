"""Sensitivity of the headline statistics to the event threshold T (the paper uses T = 10 km).

Primary population: on-grid, slowly drifting, standard-angle pair-windows (as in 14_locked_claims.py).
For each T: events (SGP4-screen minimum distance d_obs <= T), the share of events in the smallest 1% and 5% of pair-windows by
nominal margin, the attributable share (events whose centre-epoch nominal margin is >= T), the observed rate ratio from before to
from 2026-04-01, and the counterfactual rate ratio (pair-windows with nominal margin < T). The screen records distances only up to its
20 km search radius, so T <= 20 km.
Also prints the change in the event count for a threshold shifted by +-0.4 km (the 95th percentile prediction residual at 24-48 h).
Writes out/threshold_sensitivity.csv.   Usage: py 38_threshold_sensitivity.py
"""
import numpy as np
import pandas as pd

P = pd.read_pickle("data/pair_windows_daily.pkl.gz")
G = P[P["good"] & P["std_angle"]].copy()
G["t0"] = pd.to_datetime(G["t0"])
cut = pd.Timestamp("2026-04-01", tz=G["t0"].dt.tz)
early, late = G["t0"] < cut, G["t0"] >= cut
n = len(G); k = int(np.ceil(0.01 * n))
order = G.sort_values("nominal")
rows = []
for T in (2, 5, 10, 15, 20):
    ev = G["d_obs"] <= T
    e_sorted = (order["d_obs"] <= T).values
    ev_df = G[ev]
    rows.append({
        "T_km": T, "events": int(ev.sum()),
        "share_in_smallest_1pct": e_sorted[:k].sum() / ev.sum(),
        "share_in_smallest_5pct": e_sorted[:5 * k].sum() / ev.sum(),
        "attributable_share": float((ev_df["nominal"] >= T).mean()),
        "observed_rate_ratio_late_early": float(ev[late].mean() / ev[early].mean()),
        "counterfactual_rate_ratio_late_early": float((G["nominal"][late] < T).mean() / (G["nominal"][early] < T).mean()),
    })
out = pd.DataFrame(rows)
out.to_csv("out/threshold_sensitivity.csv", index=False)
print(out.round(3).to_string(index=False))
print("events for T = 9.6 / 10 / 10.4 km:", [int((G["d_obs"] <= t).sum()) for t in (9.6, 10, 10.4)])
