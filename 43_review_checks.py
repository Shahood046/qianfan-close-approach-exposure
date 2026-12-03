"""Checks added in response to referee comments (JSSE manuscript, Sections 7, 8 and 10). Reads the stored pair-window tables; no new screening.

1. Dependence: intervals for the 1% concentration, the even/odd rate ratio and the attributable share from moving-block bootstraps over days
   with blocks of 7, 30 and 60 days, and from a cluster bootstrap over launch pairs (each launch populated one plane, so launch pairs are
   plane pairs or finer).
2. Screening within reach: the on-grid condition caps the pair phase deviation at 2 deg, i.e. about 260 cos(gamma/2) km at the crossing, so
   pair-windows with larger nominal margins cannot become events within the model. ROC AUC and the 1% concentration recomputed inside that region.
3. Qianfan vs OneWeb, 2026-04-01 to 2026-09-22: events and close passes per 1,000 pair-windows and per 100 satellite-days at 10, 5, 2 and 1 km;
   ratio Qianfan/OneWeb with 30-day moving-block bootstrap intervals (the same day blocks for both); the threshold at which the per-pair-window
   rates cross; the same with no slot-grid condition for either constellation (standard angle only), and with OneWeb's rules for Qianfan.
   Qianfan passes come from the daily screen out/encounters_dailyA.csv (element sets within 36 h of closest approach, as in Section 3.4).
Writes REVIEW_CHECKS.md.   Usage:  py 43_review_checks.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import DATA, OUT

rng = np.random.default_rng(1)
THR = 10.0
START = pd.Timestamp("2026-04-01", tz="UTC")
NB = 1000


def block_idx(n_days, L):
    """Day indices of one moving-block bootstrap replicate of length n_days."""
    starts = rng.integers(0, n_days - L + 1, int(np.ceil(n_days / L)))
    return np.concatenate([np.arange(s, s + L) for s in starts])[:n_days]


def ci(x):
    return np.nanpercentile(x, [2.5, 97.5])


def share_top1(nom, ev):
    k = int(np.ceil(0.01 * len(nom)))
    o = np.argpartition(nom, k - 1)[:k]
    return ev[o].sum() / ev.sum()


def auc(score, ev):
    r = pd.Series(score).rank().to_numpy()
    p, n = ev.sum(), (~ev).sum()
    return (r[ev].sum() - p * (p + 1) / 2) / (p * n)


Q = pd.read_pickle(DATA / "pair_windows_daily.pkl.gz")
G = Q[Q["good"] & Q["std_angle"]].reset_index(drop=True)
G["ev"] = G["d_obs"] <= THR
assert (len(G), int(G["ev"].sum())) == (1576868, 1779)
lines = ["# Review checks (43_review_checks.py)", ""]

# ---------------------------------------------------------------- 1. dependence
nom, ev = G["nominal"].to_numpy(), G["ev"].to_numpy()
even = (G["k"] % 2 == 0).to_numpy()
attr = ev & (nom >= THR)
day = (G["t0"] - G["t0"].min()).dt.days.to_numpy()
days = np.unique(day)
rows_by_day = [np.flatnonzero(day == d) for d in days]
agg = pd.DataFrame({"day": day, "pe": even, "pee": ev & even, "po": ~even, "peo": ev & ~even, "ev": ev, "attr": attr}).groupby("day").sum()
point = {"top1": share_top1(nom, ev), "parity": (agg["pee"].sum() / agg["pe"].sum()) / (agg["peo"].sum() / agg["po"].sum()),
         "attr": agg["attr"].sum() / agg["ev"].sum()}
res = {}
for L in (7, 30, 60):
    t1, par, at = [], [], []
    for _ in range(NB):
        b = block_idx(len(days), L)
        a = agg.iloc[b].sum()
        par.append((a["pee"] / a["pe"]) / (a["peo"] / a["po"]) if a["peo"] else np.nan)
        at.append(a["attr"] / a["ev"])
        if len(t1) < 300:
            idx = np.concatenate([rows_by_day[i] for i in b])
            t1.append(share_top1(nom[idx], ev[idx]))
    res[f"{L}-day blocks"] = (ci(t1), ci(par), ci(at))
cl = (G["a"].str[:8] + "|" + G["b"].str[:8]).to_numpy()
ucl, inv = np.unique(cl, return_inverse=True)
rows_by_cl = [np.flatnonzero(inv == i) for i in range(len(ucl))]
cagg = pd.DataFrame({"c": inv, "pe": even, "pee": ev & even, "po": ~even, "peo": ev & ~even, "ev": ev, "attr": attr}).groupby("c").sum()
t1, par, at = [], [], []
for _ in range(NB):
    b = rng.integers(0, len(ucl), len(ucl))
    a = cagg.reindex(b).sum()
    par.append((a["pee"] / a["pe"]) / (a["peo"] / a["po"]) if a["peo"] else np.nan)
    at.append(a["attr"] / a["ev"])
    if len(t1) < 300:
        idx = np.concatenate([rows_by_cl[i] for i in b])
        t1.append(share_top1(nom[idx], ev[idx]) if ev[idx].any() else np.nan)
res[f"launch-pair clusters ({len(ucl)})"] = (ci(t1), ci(par), ci(at))
lines += ["## 1. Intervals under dependence (95%, percentile)", "",
          f"Point values: share of events in the smallest 1% {point['top1']:.1%}; even/odd rate ratio {point['parity']:.0f}; attributable share {point['attr']:.1%}.", "",
          "| Resampling | Smallest-1% share | Even/odd rate ratio | Attributable share |", "|---|---|---|---|"]
lines += [f"| {k} | {a[0]:.1%}-{a[1]:.1%} | {b[0]:.0f}-{b[1]:.0f} | {c[0]:.1%}-{c[1]:.1%} |" for k, (a, b, c) in res.items()]
lines += ["", "(Smallest-1% share from 300 replicates, the others from 1,000.)", ""]

# ---------------------------------------------------------------- 2. screening within reach
reach = (nom < 7447 * np.radians(2.0) * G["cosg2"].to_numpy())
lines += ["## 2. Screening inside the region the model can reach (nominal margin < 260 cos(gamma/2) km)", "",
          f"Pair-windows in reach: {reach.sum():,} ({reach.mean():.1%}); events in reach: {ev[reach].sum():,} of {ev.sum():,}.",
          f"ROC AUC of (-nominal margin): all {auc(-nom, ev):.3f}; in reach {auc(-nom[reach], ev[reach]):.3f}.",
          f"Even-step pair-windows in reach: AUC {auc(-nom[reach & even], ev[reach & even]):.3f}.",
          f"Precision of the smallest-1% list (events per flagged pair-window): {ev[np.argsort(nom)[:int(np.ceil(0.01 * len(nom)))]].mean():.1%}.", ""]

# ---------------------------------------------------------------- 3. Qianfan vs OneWeb
O = pd.read_pickle(DATA / "pair_windows_oneweb.pkl.gz")
assert {"pass10", "pass2"} <= set(O.columns), "re-run 42_oneweb_analysis.py (pass counts)"
enc = pd.read_csv(OUT / "encounters_dailyA.csv", parse_dates=["t0"])
enc = enc[(enc["pair_type"] == "QQ_diff_launch") & (enc["age_1_h"] <= 36) & (enc["age_2_h"] <= 36)]
enc["a"], enc["b"] = np.minimum(enc["OBJECT_ID_1"], enc["OBJECT_ID_2"]), np.maximum(enc["OBJECT_ID_1"], enc["OBJECT_ID_2"])
enc["t0"] = pd.to_datetime(enc["t0"], utc=True)
QA = Q[Q["t0"] >= START].copy()
for t in (10, 5, 2):
    n = enc[enc["d_min_km"] <= t].groupby(["t0", "a", "b"]).size().rename(f"pass{t}")
    QA = QA.merge(n, left_on=["t0", "a", "b"], right_index=True, how="left")
    QA[f"pass{t}"] = QA[f"pass{t}"].fillna(0)
pops = {"Qianfan primary": QA[QA["good"] & QA["std_angle"]], "Qianfan OneWeb rules": QA[(QA["slot_max"] <= 1) & QA["std_angle"]],
        "Qianfan standard angle only": QA[QA["std_angle"]], "OneWeb on-grid": O[(O["slot_max"] <= 1) & O["std_angle"]],
        "OneWeb standard angle only": O[O["std_angle"]]}
assert int((pops["Qianfan primary"]["d_obs"] <= THR).sum()) == 1488
satdays = {"Qianfan": QA.groupby("t0")["n_op"].first().sum(), "OneWeb": O.groupby("t0")["n_op"].first().sum()}
cal = pd.date_range(START, pd.Timestamp("2026-09-22", tz="UTC"), freq="D")


def per_day(D, t, col):
    x = (D["d_obs"] <= t) if col == "ev" else D[f"pass{t}"]
    return x.groupby(D["t0"]).sum().reindex(cal, fill_value=0).to_numpy(), D.groupby("t0").size().reindex(cal, fill_value=0).to_numpy()


lines += ["## 3. Qianfan vs OneWeb, 2026-04-01 to 2026-09-22", "",
          f"Satellite-days (operational satellites summed over windows): Qianfan {satdays['Qianfan']:,}, OneWeb {satdays['OneWeb']:,}.", "",
          "| Population | Pair-windows | Events <=10 / 5 / 2 / 1 km | Passes <=10 / 5 / 2 km |", "|---|---|---|---|"]
for k, D in pops.items():
    e = [int((D["d_obs"] <= t).sum()) for t in (10, 5, 2, 1)]
    p = [int(D[f"pass{t}"].sum()) for t in (10, 5, 2)]
    lines.append(f"| {k} | {len(D):,} | {' / '.join(f'{x:,}' for x in e)} | {' / '.join(f'{x:,}' for x in p)} |")
lines += ["", "Ratio Qianfan / OneWeb (30-day moving-block bootstrap 95% interval, same day blocks for both):", "",
          "| Comparison | Measure | <=10 km | <=5 km | <=2 km |", "|---|---|---|---|---|"]
comp = {}
for qk, ok in (("Qianfan primary", "OneWeb on-grid"), ("Qianfan OneWeb rules", "OneWeb on-grid"), ("Qianfan standard angle only", "OneWeb standard angle only")):
    for meas in ("events per pair-window", "events per satellite-day", "passes per satellite-day"):
        cells = []
        for t in (10, 5, 2):
            col = "ev" if meas.startswith("events") else "pass"
            qe, qn = per_day(pops[qk], t, col)
            oe, on = per_day(pops[ok], t, col)
            if meas.endswith("pair-window"):
                qd, od = qn, on
            else:
                qd = QA.groupby("t0")["n_op"].first().reindex(cal, fill_value=0).to_numpy()
                od = O.groupby("t0")["n_op"].first().reindex(cal, fill_value=0).to_numpy()
            pt = (qe.sum() / qd.sum()) / (oe.sum() / od.sum()) if oe.sum() else np.inf
            bs = []
            for _ in range(NB):
                b = block_idx(len(cal), 30)
                bs.append((qe[b].sum() / qd[b].sum()) / (oe[b].sum() / od[b].sum()) if oe[b].sum() else np.nan)
            lo, hi = ci(bs)
            cells.append(f"{pt:.3g} ({lo:.3g}-{hi:.3g})")
            comp[(qk, meas, t)] = (pt, lo, hi)
        lines.append(f"| {qk} vs {ok} | {meas} | " + " | ".join(cells) + " |")
x = np.round(np.arange(0.5, 10.01, 0.05), 2)
qd, od = np.sort(pops["Qianfan primary"]["d_obs"].dropna()), np.sort(pops["OneWeb on-grid"]["d_obs"].dropna())
rq = np.searchsorted(qd, x, side="right") / len(pops["Qianfan primary"])
ro = np.searchsorted(od, x, side="right") / len(pops["OneWeb on-grid"])
cross = x[np.argmax(ro > rq)]
lines += ["", f"Per-pair-window rates cross at a threshold of {cross:.2f} km (OneWeb higher above it).",
          f"Rates per pair-window at 3 / 4 km, Qianfan vs OneWeb: {1000 * rq[x == 3.0][0]:.3f} vs {1000 * ro[x == 3.0][0]:.4f} and "
          f"{1000 * rq[x == 4.0][0]:.3f} vs {1000 * ro[x == 4.0][0]:.3f} per 1,000.", ""]
assert comp[("Qianfan primary", "events per pair-window", 2)][1] > 50      # the 2 km contrast survives the dependence correction
(OUT.parent / "REVIEW_CHECKS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
