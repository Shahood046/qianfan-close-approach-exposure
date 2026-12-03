"""Checks behind the screening (watch-list) reading of the concentration result (JSSE manuscript, Section 7.4).

Primary population as in 14_locked_claims.py: on-grid, slowly drifting, standard-angle pair-windows; event = SGP4-screen d_obs <= 10 km.
1. Class baseline: a list of the same size as the smallest-1% list, drawn at random from even-step pair-windows (expected capture).
2. Out-of-sample: the 1% cutoff fixed on the first half of the windows (by date), applied unchanged to the second half.
3. Ranking skill: area under the ROC curve of (minus nominal margin) for events, in each half (Mann-Whitney, ties averaged).
4. Forecast: the pair's nominal margin h = 1, 7, 14, 30 days before an event, flagged against the whole-record 1% cutoff (recall, list share,
   precision); and, for each episode onset (event with no event the day before), the number of consecutive flagged days before it.
Writes MONITORING_CHECKS.md.   Usage: py 39_monitoring_checks.py
"""
import numpy as np
import pandas as pd

P = pd.read_pickle("data/pair_windows_daily.pkl.gz")
G = P[P["good"] & P["std_angle"]].copy()
G["ev"] = G["d_obs"] <= 10
N, E = len(G), int(G["ev"].sum())
assert (N, E) == (1576868, 1779), (N, E)
k1 = int(np.ceil(0.01 * N))
top = G.nsmallest(k1, "nominal")
share_top = top["ev"].sum() / E

even = G["k"] % 2 == 0
base = k1 / even.sum() * G.loc[even, "ev"].sum() / E          # expected capture of a random even-step list of size k1

days = np.sort(G["t0"].unique())
mid = days[len(days) // 2]
h1, h2 = G[G["t0"] < mid], G[G["t0"] >= mid]
cut = h1["nominal"].quantile(0.01)
cap1 = h1.loc[h1["nominal"] <= cut, "ev"].sum() / h1["ev"].sum()
cap2 = h2.loc[h2["nominal"] <= cut, "ev"].sum() / h2["ev"].sum()
frac2 = (h2["nominal"] <= cut).mean()

def auc(d):
    r = (-d["nominal"]).rank()
    pos = d["ev"].values
    npos, nneg = pos.sum(), (~pos).sum()
    return (r[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg)

a1, a2 = auc(h1), auc(h2)
assert 0.95 < share_top < 1 and base < 0.05 and cap2 > 0.9      # self-check against the published magnitudes

# 4. forecast: is the pair already flagged h days earlier?
cut_all = G["nominal"].quantile(0.01)
G["flag"] = G["nominal"] <= cut_all
fc = []
for h in (1, 7, 14, 30):
    prev = G[["t0", "a", "b", "flag"]].assign(t0=G["t0"] + pd.Timedelta(days=h))
    m = G.merge(prev, on=["t0", "a", "b"], suffixes=("", "_prev"))
    fc.append((h, int(m["ev"].sum()), m.loc[m["ev"], "flag_prev"].mean(), m["flag_prev"].mean(), 1000 * m.loc[m["flag_prev"], "ev"].mean(), 1000 * m["ev"].mean()))
G["day"] = (G["t0"] - G["t0"].min()).dt.days
lead = []
for _, g in G.groupby(["a", "b"]):
    if not g["ev"].any():
        continue
    d = dict(zip(g["day"], zip(g["flag"], g["ev"])))
    for day, (_, e) in d.items():
        if e and not d.get(day - 1, (False, False))[1]:
            n = 0
            while d.get(day - 1 - n, (False, False))[0]:
                n += 1
            lead.append(n)
lead = np.array(lead)
assert fc[1][2] > 0.95 and fc[3][2] > 0.85 and len(lead) > 100      # self-check against the reported magnitudes

lines = [
    "# Monitoring checks (39_monitoring_checks.py)", "",
    f"Primary population: {N:,} pair-windows, {E:,} events (d_obs <= 10 km).", "",
    "| Check | Value |", "|---|---|",
    f"| Smallest 1% by nominal margin ({k1:,} pair-windows): share of events | {share_top:.1%} |",
    f"| Even-step share of pair-windows / of events | {even.mean():.1%} / {G.loc[even, 'ev'].sum() / E:.1%} |",
    f"| Random list of {k1:,} even-step pair-windows: expected share of events | {base:.1%} |",
    f"| First half of the windows (before {pd.Timestamp(mid).date()}): pair-windows / events | {len(h1):,} / {int(h1['ev'].sum()):,} |",
    f"| Second half: pair-windows / events | {len(h2):,} / {int(h2['ev'].sum()):,} |",
    f"| Cutoff fixed on the first half (its smallest 1%) | nominal margin <= {cut:.1f} km |",
    f"| Share of first-half events below the cutoff | {cap1:.1%} |",
    f"| Share of second-half events below the same cutoff | {cap2:.1%} (those are {frac2:.2%} of second-half pair-windows) |",
    f"| ROC AUC of (-nominal margin), first half / second half | {a1:.3f} / {a2:.3f} |",
    "", f"Forecast: same pair h days earlier, flagged if its nominal margin <= {cut_all:.1f} km (whole-record 1% cutoff).", "",
    "| h (days) | Events with the pair present h days earlier | Recall | Share of pair-windows flagged | Events per 1,000 flagged / all |", "|---|---|---|---|---|",
    *[f"| {h} | {n:,} | {r:.1%} | {sh:.2%} | {pr:.1f} / {b:.2f} |" for h, n, r, sh, pr, b in fc],
    "", f"Episode onsets (event, no event the day before): {len(lead)}; consecutive flagged days before onset: median {np.median(lead):.0f}, "
        f"quartiles {np.percentile(lead, 25):.0f} and {np.percentile(lead, 75):.0f}; at least 1 day {np.mean(lead >= 1):.0%}, at least 7 days {np.mean(lead >= 7):.0%}.",
]
open("MONITORING_CHECKS.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
