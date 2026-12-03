"""Download the OneWeb element-set history for the comparison constellation (manuscript Section 9.x, "OneWeb comparison").

Same Space-Track client, pacing and caching as 01_fetch.py. Payload list: every catalogue entry named ONEWEB that had not decayed
before the start of the period. History: gp_history restricted to the epoch range below (the full OneWeb history since 2019 is not
needed). Raw data stay in data/ and are never released (Space-Track User Agreement).

Usage:  py 41_oneweb_fetch.py [--start 2026-01-01] [--end 2026-09-26]
"""
from __future__ import annotations

import argparse
import importlib.util

from common import DATA, GP_PREDICATES

_spec = importlib.util.spec_from_file_location("fetch", DATA.parent / "01_fetch.py")
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2026-01-01")
    ap.add_argument("--end", default="2026-09-26")
    args = ap.parse_args()
    st = fx.SpaceTrack()
    path = DATA / "satcat_oneweb.json.gz"
    if path.exists():
        sats = fx.load(path)
    else:
        sats = st.query("class/satcat/SATNAME/~~ONEWEB/OBJECT_TYPE/PAYLOAD/orderby/NORAD_CAT_ID asc/format/json")
        fx.save(sats, path)
    live = [o for o in sats if not o.get("DECAY") or o["DECAY"] >= args.start]
    ids = sorted(int(o["NORAD_CAT_ID"]) for o in live)
    print(f"{len(sats)} ONEWEB payloads in the catalogue, {len(ids)} not decayed before {args.start}")
    preds = ",".join(GP_PREDICATES)
    out = DATA / "gp_history_oneweb"
    for b in range(0, len(ids), fx.BATCH):
        chunk = ids[b:b + fx.BATCH]
        p = out / f"{chunk[0]}_{chunk[-1]}.json.gz"
        if p.exists():
            continue
        recs = st.query(f"class/gp_history/NORAD_CAT_ID/{','.join(map(str, chunk))}/EPOCH/{args.start}--{args.end}"
                        f"/orderby/NORAD_CAT_ID asc,EPOCH asc/predicates/{preds}/format/json")
        fx.save(recs, p)
        print(f"  objects {chunk[0]}..{chunk[-1]} -> {len(recs)} element sets", flush=True)
    print(f"done ({st.n} requests)")


if __name__ == "__main__":
    main()
