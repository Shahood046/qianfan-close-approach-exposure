"""OneWeb comparison: the Qianfan exposure analysis repeated, with the same code, on a second near-polar Walker-star constellation.

Period: daily windows 2026-04-01 to 2026-09-22, the same as the Qianfan "from April 2026" period, so both are measured over the same days.
Steps (each the same as for Qianfan unless stated):
  operational   element set within X = 30 km of the modal operational altitude, and >= 95% of the satellite's element sets in the preceding
                K = 30 days in that band (02_states.py defines arrival the same way; OneWeb's build-out is finished, so only arrival/excursion matter)
  window        for each satellite the element set nearest the window centre t0 + 12 h (within 24 h); planes = RAAN clusters with gaps > 2 deg
  slot grid     slot count N (30-60) fitted per plane and window from the in-plane coherence (08_robustness.py T1; OneWeb planes carry 45 or 48 slots);
                phase = circular mean of the SGP4 mean argument of latitude modulo 360/N; slot error = distance to the nearest slot
  pair-windows  every operational inter-plane pair; nominal margin, window-model minimum and drift from 07/11 (same functions)
  events        SGP4 screen of the operational satellites over [t0, t0 + 24 h], 10 s step, 10 km (04_screen.screen); pair minimum per window
  population    on-grid (|slot error| <= 1 deg, both satellites), crossing angle within 2 deg of a multiple k of the adjacent-plane angle. The Qianfan
                drift condition (< 50 km/day) is not applied: OneWeb planes fly at altitudes 4 km apart, so inter-plane phase drifts by design
Differences from the Qianfan run: the 30 km band (OneWeb's planes span ~45 km in altitude) and one element set per satellite per window (nearest the centre) serves both the screen and the model; the Qianfan screen
started from the element set nearest t0. Qianfan values in the comparison table are recomputed here from data/pair_windows_daily.pkl.gz.

Outputs: data/pair_windows_oneweb.pkl.gz (not released), out/oneweb_planes.csv, out/oneweb_comparison.csv, out/oneweb_per_dr.csv, out/oneweb_residuals.csv,
out/fig12_oneweb_comparison.png/.pdf, ONEWEB_COMPARISON.md.          Usage:  py 42_oneweb_analysis.py [--workers 12] [--reuse]
"""
from __future__ import annotations

import argparse
import importlib.util
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import DATA, OUT, load_gp


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, OUT.parent / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cm = _load("cm", "07_crossing_model.py")          # crossing model (model_mean, mean_phase, unit_h, u_of_direction, wrap)
pl = cm.planes_mod                                  # 05_planes: elements_at, cluster_planes, circmean
sc = _load("sc", "04_screen.py")                   # SGP4 screen
pa = _load("pa", "11_per_angle.py")                # window_arrays (window-model minimum and drift)
rs = _load("rs", "03_residuals.py")                # residuals_for (SGP4 prediction residuals, as Table 3)

START, END = "2026-04-01", "2026-09-22"
X_KM, K_DAYS, THR = 30.0, 30, 10.0   # 30 km: OneWeb planes sit at distinct altitudes spread over ~1,190-1,220 km
FILES = sorted((DATA / "gp_history_oneweb").glob("*.json.gz"))


def operational(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    last = df[df["EPOCH"] >= df["EPOCH"].max() - pd.Timedelta(days=7)].groupby("NORAD_CAT_ID")["ALT_KM"].median()
    hist, edges = np.histogram(last, bins=np.arange(last.min() // 5 * 5, last.max() + 10, 5))
    mode = edges[hist.argmax()] + 2.5
    op_alt = float(last[(last - mode).abs() <= 25].median())
    df = df.sort_values(["NORAD_CAT_ID", "EPOCH"]).copy()
    df["inband"] = ((df["ALT_KM"] - op_alt).abs() <= X_KM).astype(float)
    frac = (df.set_index("EPOCH").groupby("NORAD_CAT_ID")["inband"].rolling(f"{K_DAYS}D").mean().reset_index(drop=True))
    df["OP"] = (df["inband"].to_numpy() == 1) & (frac.to_numpy() >= 0.95)
    return df, op_alt


def window_elements(df: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    near = df.assign(_dt=(df["EPOCH"] - t).abs())
    near = near[near["_dt"] <= pd.Timedelta(hours=24)]
    near = near.loc[near.groupby("NORAD_CAT_ID")["_dt"].idxmin()]
    op = near[near["OP"]].reset_index(drop=True)
    el = pl.elements_at(op, t)
    el["plane"] = pl.cluster_planes(el["raan"].to_numpy(), 2.0)
    el = el.join(op[["A_KM", "ECCENTRICITY", "ARG_OF_PERICENTER"]])
    el["ub"] = cm.mean_phase(el["u"], el["ECCENTRICITY"], el["ARG_OF_PERICENTER"])
    return el, op


def plane_slots(u: np.ndarray) -> int:
    """Slot count of one plane: N in 30-60 with the largest coherence R = |mean exp(2 pi i u / (360/N))| (08_robustness.py T1, per plane).

    OneWeb planes carry either 45 or 48 slots, so the grid is fitted plane by plane and window by window (30-60 excludes the harmonics 90, 96)."""
    R = {N: abs(np.exp(2j * np.pi * u * N / 360).mean()) for N in range(30, 61)}
    return max(R, key=R.get)


def slots(el):
    """Slot error per satellite on its own plane's grid; planes with fewer than 5 satellites get no grid (NaN, so never 'on-grid')."""
    e = el.copy()
    e["n_slots"], e["slot_err_deg"] = np.nan, np.nan
    for p, g in e.groupby("plane"):
        if len(g) < 5:
            continue
        N = plane_slots(g["um"].to_numpy()); s = 360 / N
        ph = pl.circmean(g["um"].to_numpy() % s, s)
        e.loc[g.index, "n_slots"] = N
        e.loc[g.index, "slot_err_deg"] = (g["um"] - ph + s / 2) % s - s / 2
        e.loc[g.index, "slot_idx"] = np.round((g["um"] - ph) / s) % N
    e["ub_slotted"] = e["ub"] - e["slot_err_deg"].fillna(0)
    return e


def radial_offset(el, iu, ju):
    """|r1 - r2| at the crossing with the smaller nominal along-track offset (the radial term of the model)."""
    a, b = el.iloc[iu].reset_index(drop=True), el.iloc[ju].reset_index(drop=True)
    h1, h2 = cm.unit_h(a["raan"].to_numpy(), a["inc"].to_numpy()), cm.unit_h(b["raan"].to_numpy(), b["inc"].to_numpy())
    line = np.cross(h1, h2); line /= np.linalg.norm(line, axis=1, keepdims=True)
    gamma = np.radians(np.degrees(np.arccos(np.clip((h1 * h2).sum(1), -1, 1))))
    best, dr_best = np.full(len(a), np.inf), np.zeros(len(a))
    for sgn in (1, -1):
        p = sgn * line
        out = []
        for x in (a, b):
            us = cm.u_of_direction(p, x["raan"].to_numpy(), x["inc"].to_numpy())
            out.append((us, x["A_KM"].to_numpy() * (1 - x["ECCENTRICITY"].to_numpy() * np.cos(np.radians(us - x["ARG_OF_PERICENTER"].to_numpy())))))
        (us1, r1), (us2, r2) = out
        dphi = np.radians(cm.wrap((a["ub_slotted"].to_numpy() - cm.mean_phase(us1, a["ECCENTRICITY"].to_numpy(), a["ARG_OF_PERICENTER"].to_numpy()))
                                  - (b["ub_slotted"].to_numpy() - cm.mean_phase(us2, b["ECCENTRICITY"].to_numpy(), b["ARG_OF_PERICENTER"].to_numpy()))))
        d = np.hypot(0.5 * (r1 + r2) * dphi * np.cos(gamma / 2), r1 - r2)
        upd = d < best
        best, dr_best = np.where(upd, d, best), np.where(upd, np.abs(r1 - r2), dr_best)
    return best, dr_best


_DF = None


def _init(df):
    global _DF
    _DF = df


def one_window(args):
    t0, spacing = args
    df = _DF
    el, op = window_elements(df, t0 + pd.Timedelta(hours=12))
    if len(el) < 6:
        return None
    el = slots(el)
    iu, ju = np.triu_indices(len(el), 1)
    keep = el["plane"].to_numpy()[iu] != el["plane"].to_numpy()[ju]
    iu, ju = iu[keep], ju[keep]
    gamma, dwin, drift = pa.window_arrays(el, iu, ju)
    nom = cm.model_mean(el, iu, ju, "ub_slotted")["d_model_km"].to_numpy()
    nom2, dr = radial_offset(el, iu, ju)
    assert np.allclose(nom, nom2, atol=1e-6)          # same model as 07_crossing_model.model_mean
    assert set(el.dropna(subset=["n_slots"])["n_slots"]) <= set(range(30, 61))
    slot = el["slot_err_deg"].to_numpy()
    # observed: SGP4 screen of the same element sets over [t0, t0 + 24 h]
    ev = sc.screen(op, None, t0, 24, 10, THR)
    d_obs = np.full(len(iu), np.nan)
    passes = {t: np.zeros(len(iu), np.int16) for t in (10, 5, 2)}     # close passes (local minima) per pair-window, for the per-pass counts
    if len(ev):
        g = ev.groupby(["i", "j"])["d_min_km"]
        lut = {(int(i), int(j)): d for (i, j), d in g.min().items()}
        d_obs = np.array([lut.get((min(i, j), max(i, j)), np.nan) for i, j in zip(iu, ju)])
        for t in passes:
            cnt = {(int(i), int(j)): n for (i, j), n in ev[ev["d_min_km"] <= t].groupby(["i", "j"]).size().items()}
            passes[t] = np.array([cnt.get((min(i, j), max(i, j)), 0) for i, j in zip(iu, ju)], np.int16)
    k = np.round(gamma / spacing).astype(np.int8)
    return pd.DataFrame({"t0": t0, "gamma": gamma.astype(np.float32), "nominal": nom.astype(np.float32), "d_win": dwin.astype(np.float32),
                         "drift": drift.astype(np.float32), "dr": dr.astype(np.float32), "d_obs": d_obs.astype(np.float32), "k": k,
                         "std_angle": np.abs(gamma - k * spacing) < 2.0,
                         "slot_max": np.maximum(np.abs(slot[iu]), np.abs(slot[ju])).astype(np.float32),
                         "slot_rel": (slot[iu] - slot[ju]).astype(np.float32), "n_op": np.int16(len(el)), "n_planes": np.int8(el["plane"].nunique()),
                         "pass10": passes[10], "pass5": passes[5], "pass2": passes[2]})


def residual_table(df: pd.DataFrame, n_sats: int = 40) -> pd.DataFrame:
    """SGP4 prediction residual |dr| of operational element sets (03_residuals.py method), for n_sats satellites drawn at random, by age."""
    op = df[df["OP"] & (df["EPOCH"] >= pd.Timestamp(START, tz="UTC")) & (df["EPOCH"] <= pd.Timestamp(END, tz="UTC") + pd.Timedelta(days=4))]
    ids = np.random.default_rng(0).choice(op["NORAD_CAT_ID"].unique(), n_sats, replace=False)
    res = pd.concat([rs.residuals_for(op[op["NORAD_CAT_ID"] == i].reset_index(drop=True)) for i in ids])
    res["dr"] = np.sqrt(res["dR"] ** 2 + res["dT"] ** 2 + res["dN"] ** 2)
    res["age_bin"] = pd.cut(res["age_h"], [0, 6, 12, 24, 48, 96])
    res["aR"], res["aT"] = res["dR"].abs(), res["dT"].abs()
    return res.groupby("age_bin", observed=True).agg(n=("dr", "size"), median=("dr", "median"), p95=("dr", lambda x: x.quantile(0.95)),
                                                     radial_p95=("aR", lambda x: x.quantile(0.95)), intrack_p95=("aT", lambda x: x.quantile(0.95)))


def metrics(G: pd.DataFrame, name: str) -> dict:
    """Event counts and rates at several thresholds, closest observed approach, and pair phase deviation."""
    d, N = G["d_obs"], len(G)
    out = {"constellation": name, "pair_windows": N}
    for t in (10, 5, 2, 1):
        out[f"events_le{t}km"] = int((d <= t).sum())
        out[f"rate_le{t}km_per_1000"] = 1000 * out[f"events_le{t}km"] / N
    out["closest_observed_km"] = float(d.min())
    out["median_abs_pair_slot_dev_deg"] = float(np.median(np.abs(G["slot_rel"])))
    return out


DR_EDGES, DR_LABELS = [0, 2, 6, 10, 14, 18, 1e9], ["<2", "~4", "~8", "~12", "~16", ">=18"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--reuse", action="store_true", help="load data/pair_windows_oneweb.pkl.gz instead of re-screening")
    args = ap.parse_args()
    df, op_alt = operational(load_gp(FILES))
    print(f"{df['NORAD_CAT_ID'].nunique()} objects, {len(df):,} element sets; operational altitude {op_alt:.1f} km")

    # one-off structure on the middle day: slot spacing and adjacent-plane angle
    tm = pd.Timestamp("2026-06-27 12:00", tz="UTC")
    el, _ = window_elements(df, tm)
    el = slots(el)
    per_plane = el.groupby("plane").size()
    pm = el.groupby("plane").agg(raan=("raan", lambda x: pl.circmean(x.to_numpy())), n=("raan", "size"), a_km=("A_KM", "mean"),
                                 alt_km=("A_KM", lambda a: a.mean() - 6378.135), e=("ECCENTRICITY", "mean"),
                                 w_deg=("ARG_OF_PERICENTER", lambda w: pl.circmean(w.to_numpy())), inc=("inc", "mean"),
                                 n_slots=("n_slots", "first"), alt_sd_km=("A_KM", "std")).sort_values("raan")
    ong = el[el["slot_err_deg"].abs() <= 1]
    pm = pm.join(ong.groupby("plane").agg(on_grid=("slot_idx", "size"), occupied_slots=("slot_idx", "nunique")))
    pm.to_csv(OUT / "oneweb_planes.csv")
    rr = np.sort(pm.loc[pm["n"] >= 5, "raan"].to_numpy())
    spacing = float(np.median(np.diff(rr)) * np.sin(np.radians(pm["inc"].mean())))
    print(f"{tm:%Y-%m-%d}: {len(el)} operational, {len(per_plane)} planes ({per_plane.min()}-{per_plane.max()} per plane); "
          f"slot counts {pm['n_slots'].value_counts().to_dict()}; within 1 deg of grid {(el['slot_err_deg'].abs() <= 1).mean():.1%}; "
          f"adjacent-plane angle {spacing:.2f} deg")
    print(pm.round(4).to_string())

    if args.reuse:
        P = pd.read_pickle(DATA / "pair_windows_oneweb.pkl.gz")
    else:
        days = pd.date_range(START, END, freq="D", tz="UTC")
        with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(df,)) as ex:
            frames = [f for f in ex.map(one_window, [(t, spacing) for t in days]) if f is not None]
        P = pd.concat(frames, ignore_index=True)
        P["good"] = (P["slot_max"] <= 1.0) & (P["drift"] < 50)
        P.to_pickle(DATA / "pair_windows_oneweb.pkl.gz")
    # OneWeb population: on-grid, standard-angle pair-windows. The Qianfan drift condition (< 50 km/day) is not applied: OneWeb planes fly at
    # different altitudes, so inter-plane phase drifts by design and almost no pair satisfies it.
    G = P[(P["slot_max"] <= 1.0) & P["std_angle"]]
    ev = G["d_obs"] <= THR
    both = G[(G["d_win"] <= THR) | ev]
    agree = (int(((both["d_win"] <= THR) & (both["d_obs"] <= THR)).sum()), int(((both["d_win"] <= THR) & ~(both["d_obs"] <= THR)).sum()),
             int((~(both["d_win"] <= THR) & (both["d_obs"] <= THR)).sum()))
    print(f"{len(P):,} pair-windows in {P['t0'].nunique()} windows; OneWeb population {len(G):,}; events {int(ev.sum())}; model/screen {agree}")

    Q = pd.read_pickle(DATA / "pair_windows_daily.pkl.gz")
    Qon = Q[(Q["slot_max"] <= 1.0) & Q["std_angle"]]
    Qp = Q[Q["good"] & Q["std_angle"]]
    QA = Qp[Qp["t0"] >= pd.Timestamp(START, tz="UTC")]
    assert len(Qp) == 1576868 and int((Qp["d_obs"] <= THR).sum()) == 1779      # the published Qianfan population
    QonA = Qon[Qon["t0"] >= pd.Timestamp(START, tz="UTC")]
    T = pd.DataFrame([metrics(Qp, "Qianfan, whole record"), metrics(QA, "Qianfan, Apr-Sep 2026"),
                      metrics(QonA, "Qianfan, Apr-Sep 2026, OneWeb rules (no drift condition)"), metrics(G, "OneWeb, Apr-Sep 2026")])
    T["share_drift_lt50_km_per_day"] = [(Qon["drift"] < 50).mean(), (QonA["drift"] < 50).mean(), (QonA["drift"] < 50).mean(), (G["drift"] < 50).mean()]
    T.to_csv(OUT / "oneweb_comparison.csv", index=False)
    cls = pd.cut(G["dr"], DR_EDGES, labels=DR_LABELS, right=False)
    perdr = G.groupby(cls, observed=False).agg(pair_windows=("dr", "size"), events_le10=("d_obs", lambda x: int((x <= THR).sum())),
                                              events_le5=("d_obs", lambda x: int((x <= 5).sum())), closest_km=("d_obs", "min"))
    perdr["share_pair_windows"] = perdr["pair_windows"] / len(G)
    perdr["rate_le10_per_1000"] = 1000 * perdr["events_le10"] / perdr["pair_windows"]
    perdr.index.name = "radial_separation_km"
    perdr.to_csv(OUT / "oneweb_per_dr.csv")
    in_lt10 = ev[G["dr"] < THR].sum() / ev.sum()
    assert agree[2] <= 0.001 * ev.sum()          # the window model misses at most 0.1% of screen events
    print(T.T.to_string()); print(perdr.round(4).to_string())

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
    x = np.linspace(0, THR, 401)
    for D, lab, c in ((QA, "Qianfan (primary)", "#2a78d6"), (G, "OneWeb (on-grid)", "#eb6834")):
        dd = np.sort(D["d_obs"].dropna().to_numpy())
        ax[0].plot(x, 1000 * np.searchsorted(dd, x, side="right") / len(D), color=c, lw=2, label=f"{lab}, {len(D):,} pair-windows")
    ax[0].set(xlabel="threshold x (km)", ylabel="pair-windows with SGP4 minimum <= x, per 1,000", xlim=(0, THR), ylim=(0, None),
              title="(a) Close approaches below a threshold, Apr-Sep 2026")
    ax[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    ax[1].bar(range(len(perdr)), perdr["rate_le10_per_1000"].to_numpy(), color="#eb6834")
    for i, (n, e) in enumerate(zip(perdr["pair_windows"], perdr["events_le10"])):
        ax[1].text(i, perdr["rate_le10_per_1000"].iloc[i], f"{e:,}\n/ {n:,}", ha="center", va="bottom", fontsize=6.8)
    ax[1].set_xticks(range(len(perdr))); ax[1].set_xticklabels(DR_LABELS); ax[1].set_ylim(0, 1.15 * perdr["rate_le10_per_1000"].max())
    ax[1].set(xlabel="radial separation at the crossing (km)", ylabel="events (<= 10 km) per 1,000 pair-windows", title="(b) OneWeb: events by radial separation")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig12_oneweb_comparison.png", dpi=200); fig.savefig(OUT / "fig12_oneweb_comparison.pdf")

    R = residual_table(df)
    R.to_csv(OUT / "oneweb_residuals.csv")
    print(R.round(3).to_string())
    print("radial p95 at 12-24 h:", R.loc[pd.Interval(12, 24), "radial_p95"])

    fmt = lambda v: f"{v:,.4g}" if isinstance(v, float) else f"{v:,}" if isinstance(v, (int, np.integer)) else str(v)
    lines = ["# OneWeb comparison (42_oneweb_analysis.py)", "",
             f"OneWeb element sets: {df['NORAD_CAT_ID'].nunique()} objects, {len(df):,} element sets (gp_history, epochs 2026-01-01 to 2026-09-26).",
             f"Operational altitude {op_alt:.1f} km (band +-{X_KM:g} km, {K_DAYS}-day dwell). Windows {START} to {END} ({P['t0'].nunique()}).",
             f"Structure on {tm:%Y-%m-%d}: {len(el)} operational satellites in {len(per_plane)} planes ({per_plane.min()}-{per_plane.max()} per plane); "
             f"slot grid fitted per plane: {pm['n_slots'].value_counts().to_dict()} (slots per plane: planes); satellites within 1 deg of their grid "
             f"{(el['slot_err_deg'].abs() <= 1).mean():.1%}; adjacent-plane crossing angle {spacing:.2f} deg.",
             f"Pair-windows {len(P):,}; OneWeb population (on-grid, standard angle, no drift condition) {len(G):,}.",
             f"Window model (minimum <= 10 km, linear drift) vs SGP4 screen, OneWeb population: both {agree[0]}, model only {agree[1]}, screen only {agree[2]}.",
             f"Share of OneWeb events (<= 10 km) in pair-windows with radial separation < 10 km at the crossing: {in_lt10:.1%} "
             f"(those pair-windows are {(G['dr'] < THR).mean():.1%} of the population); events with radial separation >= 10 km: {int((ev & (G['dr'] >= THR)).sum())}.",
             f"0.1th percentile of OneWeb event distances {G.loc[ev, 'd_obs'].quantile(0.001):.2f} km; median relative drift {G['drift'].median():.0f} km/day; "
             f"largest within-plane altitude SD on the middle day {pm.loc[pm['n'] >= 5, 'alt_sd_km'].max():.2f} km.",
             "", "## Comparison (Qianfan: primary population of the paper; OneWeb: as above)", "",
             "| Metric | " + " | ".join(T["constellation"]) + " |", "|---|" + "---|" * len(T)]
    for c in T.columns[1:]:
        lines.append(f"| {c} | " + " | ".join(fmt(v) for v in T[c]) + " |")
    lines += ["", "## OneWeb SGP4 prediction residuals, operational element sets (40 satellites, 03_residuals.py method)", "", "```", R.round(3).to_string(), "```"]
    lines += ["", "share_drift_lt50_km_per_day is computed over on-grid, standard-angle pair-windows for both constellations (no drift condition).",
              "", "## OneWeb planes on the middle day", "", "```", pm.round(4).to_string(), "```", "",
              "## OneWeb events by radial separation at the crossing", "", "```", perdr.round(4).to_string(), "```"]
    (OUT.parent / "ONEWEB_COMPARISON.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("written ONEWEB_COMPARISON.md")


if __name__ == "__main__":
    main()
