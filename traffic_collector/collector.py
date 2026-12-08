"""Live traffic collector.

Examples
  export TOMTOM_API_KEY=xxxx
  python collector.py --plan                 # show the safest polling interval
  python collector.py --interval 2400        # poll every 40 min, run for months
  python collector.py --once                 # a single cycle (smoke test)
  python collector.py --mock --once          # offline test, no key needed
"""
import argparse
import logging
import math
import signal
import sys
import time
from collections import defaultdict

import config
import providers
import storage

log = logging.getLogger("collector")
_stop = False


def _handle_sig(signum, frame):
    global _stop
    _stop = True
    log.info("stop requested, finishing current cycle")


def min_safe_interval_s():
    """Smallest interval (s) that keeps both APIs inside their monthly budgets."""
    month_s = 30.44 * 86400
    flow = len(config.POINTS) * month_s / (config.MONTHLY_FLOW_BUDGET * config.BUDGET_SAFETY_MARGIN)
    inc = 1 * month_s / (config.MONTHLY_INCIDENT_BUDGET * config.BUDGET_SAFETY_MARGIN)
    return math.ceil(max(flow, inc))


def area_centroids():
    acc = defaultdict(list)
    for _, area, _, lat, lon in config.POINTS:
        acc[area].append((lat, lon))
    return {a: (sum(x for x, _ in v) / len(v), sum(y for _, y in v) / len(v))
            for a, v in acc.items()}


def assign_incidents(incidents, centroids, max_km=4.0):
    """Count incidents per area (nearest centroid within max_km)."""
    stats = {a: {"n": 0, "works": 0, "jam": 0, "mag": 0, "delay": 0.0} for a in centroids}
    for inc in incidents:
        area, best = None, max_km
        for a, (lat, lon) in centroids.items():
            d = providers.haversine_km(inc["lat"], inc["lon"], lat, lon)
            if d < best:
                area, best = a, d
        if area:
            s = stats[area]
            if inc["category"] == 9:        # road works
                s["works"] += 1
            elif inc["category"] == 6:      # jam: congestion itself, kept out of features
                s["jam"] += 1
            else:
                s["n"] += 1
            s["mag"] = max(s["mag"], inc["magnitude"] or 0)
            s["delay"] += inc["delay_s"] or 0
    return stats


def print_status(con):
    """Collection progress: rows, days, gaps, budget used, points that snap badly."""
    from datetime import datetime
    ts = [r[0] for r in con.execute("SELECT DISTINCT ts_utc FROM flow ORDER BY ts_utc")]
    if not ts:
        print("No data collected yet.")
        return
    t = [datetime.fromisoformat(x.replace("Z", "+00:00")) for x in ts]
    span_days = (t[-1] - t[0]).total_seconds() / 86400
    rows = con.execute("SELECT COUNT(*) FROM flow").fetchone()[0]
    gaps = [(a, b) for a, b in zip(t, t[1:]) if (b - a).total_seconds() > 2 * min_safe_interval_s()]
    print(f"City: {config.CITY}   database: {config.DB_PATH}")
    print(f"Cycles: {len(t)}   flow rows: {rows}   first: {ts[0]}   last: {ts[-1]}")
    print(f"Span: {span_days:.1f} days   avg rows/day: {rows / max(span_days, 1):.0f}")
    print(f"Gaps longer than 2 intervals: {len(gaps)}", end="")
    if gaps:
        a, b = max(gaps, key=lambda g: g[1] - g[0])
        print(f"   (longest: {(b - a).total_seconds() / 3600:.1f} h, starting {a:%Y-%m-%d %H:%M} UTC)")
    else:
        print()
    for prov, budget in (("tomtom_flow", config.MONTHLY_FLOW_BUDGET),
                         ("tomtom_incidents", config.MONTHLY_INCIDENT_BUDGET)):
        used = storage.usage(con, prov)
        print(f"API use this month ({prov}): {used}/{budget} ({used / budget:.0%})")
    bad = con.execute("SELECT road, ROUND(AVG(snap_km)*1000) FROM flow GROUP BY road "
                      "HAVING AVG(snap_km) > ?", (config.SNAP_WARN_KM,)).fetchall()
    for road, m in bad:
        print(f"CHECK point '{road}': TomTom matched a road {m:.0f} m from your coordinates")
    sev = con.execute("SELECT COUNT(*) FROM flow WHERE speed_ratio IS NULL").fetchone()[0]
    if sev:
        print(f"{sev} rows have no speed ratio (API returned no speed); the analysis drops them")


def run_cycle(con, flow_api, inc_api, wx_api):
    ts = storage.now_utc()
    ok_flow = 0

    # --- flow: one call per monitored point ---------------------------------
    need = len(config.POINTS)
    if storage.usage(con, "tomtom_flow") + need > config.MONTHLY_FLOW_BUDGET:
        log.error("monthly flow budget would be exceeded; skipping flow this cycle")
    else:
        for pid, area, road, lat, lon in config.POINTS:
            try:
                f = flow_api.flow(lat, lon)
            except Exception as e:
                log.error("flow failed for %s: %s", pid, type(e).__name__)
                continue
            finally:
                storage.add_usage(con, "tomtom_flow", 1)
            cur, ff = f["current_speed"], f["free_flow_speed"]
            tt, fftt = f["current_travel_time"], f["free_flow_travel_time"]
            tti = (tt / fftt) if tt and fftt else None
            ratio = (cur / ff) if cur is not None and ff else None
            if f.get("snap_km") is not None and f["snap_km"] > config.SNAP_WARN_KM:
                log.warning("%s (%s) snapped %.0f m from the requested point; "
                            "run --verify and adjust config.py", pid, road, f["snap_km"] * 1000)
            con.execute("INSERT INTO flow VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (ts, pid, area, road, lat, lon, cur, ff, tt, fftt,
                         f["confidence"], f["road_closure"], tti, ratio,
                         f.get("frc"), f.get("snap_km")))
            ok_flow += 1

    # --- incidents: one city-wide call, split by nearest area ----------------
    if storage.usage(con, "tomtom_incidents") + 1 <= config.MONTHLY_INCIDENT_BUDGET:
        try:
            incs = inc_api.incidents(config.CITY_BBOX)
            stats = assign_incidents(incs, area_centroids())
            for area, s in stats.items():
                con.execute("INSERT INTO incidents VALUES (?,?,?,?,?,?,?)",
                            (ts, area, s["n"], s["works"], s["jam"], s["mag"], s["delay"]))
        except Exception as e:
            log.error("incidents failed: %s", type(e).__name__)
        finally:
            storage.add_usage(con, "tomtom_incidents", 1)
    else:
        log.error("monthly incident budget reached; skipping incidents")

    # --- weather: one batched call for all areas -----------------------------
    try:
        cents = area_centroids()
        wx = wx_api.current([(a, lat, lon) for a, (lat, lon) in cents.items()])
        for area, w in wx.items():
            con.execute("INSERT INTO weather VALUES (?,?,?,?,?,?,?,?)",
                        (ts, area, w["temp_c"], w["precip_mm"], w["weather_code"],
                         w["weather"], w["wind_kmh"], w["visibility_m"]))
    except Exception as e:
        log.error("weather failed: %s", type(e).__name__)

    con.commit()
    log.info("cycle %s: %d/%d flow points stored", ts, ok_flow, need)
    return ok_flow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, help="seconds between cycles")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--mock", action="store_true", help="offline fake data")
    ap.add_argument("--plan", action="store_true", help="print budget plan and exit")
    ap.add_argument("--status", action="store_true",
                    help="show collection progress for the current city and exit")
    ap.add_argument("--verify", action="store_true",
                    help="one flow call per point: print snap distance and road class, then exit")
    ap.add_argument("--force", action="store_true",
                    help="allow an interval shorter than the budget-safe minimum")
    ap.add_argument("--db", help="override database path")
    args = ap.parse_args()

    config.LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(config.LOG_PATH)])

    safe = min_safe_interval_s()
    per_day = 86400 / safe
    print(f"{len(config.POINTS)} points; budget-safe minimum interval = {safe}s "
          f"({safe/60:.0f} min, about {per_day:.0f} cycles/day, "
          f"{per_day*len(config.POINTS)*30.44:.0f} flow calls/month)")
    if args.plan:
        return
    if args.status:
        if args.db:
            from pathlib import Path
            config.DB_PATH = Path(args.db)
        print_status(storage.connect(config.DB_PATH))
        return
    if args.verify:
        api = providers.Mock() if args.mock else providers.TomTom(config.TOMTOM_API_KEY)
        print(f"\nCity: {config.CITY}. Snap = distance from your point to the road TomTom used.")
        print("FRC0 motorway ... FRC2/3 arterial ... FRC5+ small street. Fix points with big snaps.\n")
        for pid, area, road, lat, lon in config.POINTS:
            try:
                f = api.flow(lat, lon)
                flag = "  <-- CHECK" if (f["snap_km"] or 0) > config.SNAP_WARN_KM else ""
                print(f"{pid}  {area:<12} {road:<26} snap={((f['snap_km'] or 0)*1000):6.0f} m  "
                      f"{f['frc']}  speed={f['current_speed']}/{f['free_flow_speed']} km/h{flag}")
            except Exception as e:
                print(f"{pid}  {area:<12} {road:<26} FAILED: {type(e).__name__}")
        return
    interval = args.interval or safe
    if interval < safe and not args.force and not args.mock:
        sys.exit(f"--interval {interval}s is under the budget-safe minimum {safe}s; "
                 f"raise it, trim config.POINTS, or pass --force")

    if args.db:
        from pathlib import Path
        config.DB_PATH = Path(args.db)
    con = storage.connect(config.DB_PATH)

    if args.mock:
        m = providers.Mock()
        flow_api = inc_api = wx_api = m
    else:
        tt = providers.TomTom(config.TOMTOM_API_KEY)
        flow_api = inc_api = tt
        wx_api = providers.OpenMeteo()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    while not _stop:
        t0 = time.time()
        try:
            run_cycle(con, flow_api, inc_api, wx_api)
        except Exception:
            log.exception("cycle crashed; will retry next interval")
        if args.once:
            break
        # sleep in 1 s slices so Ctrl+C is responsive
        while not _stop and time.time() - t0 < interval:
            time.sleep(1)
    con.close()
    log.info("collector stopped cleanly")


if __name__ == "__main__":
    main()
