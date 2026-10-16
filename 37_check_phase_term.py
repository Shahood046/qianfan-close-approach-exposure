"""Check of the once-per-revolution term between the equation-of-centre phase u_b and SGP4's mean argument of latitude u_m
(manuscript Section 5.4).  For the operational satellites on 2026-09-22 12:00 UTC (element set nearest the window centre, within 48 h),
u_b = u - 2 e sin(u - w) is formed from the osculating argument of latitude and the element-set e and w; the difference u_b - u_m is
fitted by  a cos u + b sin u + c.  Prints the coefficients and the standard deviation and maximum of the fit residual.
Usage:  py 37_check_phase_term.py      (needs data/, so it can be run only where the raw element sets are available)
"""
import importlib.util
import numpy as np
import pandas as pd
from common import DATA, load_gp

spec = importlib.util.spec_from_file_location("planes", "05_planes.py")
pl = importlib.util.module_from_spec(spec); spec.loader.exec_module(pl)

se = pd.read_pickle(DATA / "slot_errors_daily.pkl.gz"); se["t"] = pd.to_datetime(se["t"])
ids = set(se[se.t.dt.strftime("%Y-%m-%d") == "2026-09-22"].NORAD_CAT_ID)
df = load_gp(sorted((DATA / "gp_history_qianfan").glob("*.json.gz")))
t = pd.Timestamp("2026-09-22 12:00", tz="UTC")
df = df[df.NORAD_CAT_ID.isin(ids)].copy(); df["_dt"] = (df.EPOCH - t).abs()
near = df.sort_values("_dt").groupby("NORAD_CAT_ID").head(1)
near = near[near._dt <= pd.Timedelta(hours=48)].reset_index(drop=True)
el = pl.elements_at(near, t)
e = near["ECCENTRICITY"].astype(float).values; w = near["ARG_OF_PERICENTER"].astype(float).values
ub = (el.u.values - np.degrees(2 * e * np.sin(np.radians(el.u.values - w)))) % 360
d = (ub - el.um.values + 180) % 360 - 180
u = np.radians(el.u.values); A = np.c_[np.cos(u), np.sin(u), np.ones(len(u))]
c = np.linalg.lstsq(A, d, rcond=None)[0]; r = d - A @ c
print(f"{len(near)} satellites; u_b - u_m = {c[0]:+.4f} cos u {c[1]:+.4f} sin u {c[2]:+.4f} deg; residual sd {r.std():.4f} deg, max {abs(r).max():.4f} deg")
