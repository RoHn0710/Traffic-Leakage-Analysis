"""Offline tests: python -m pytest test_collector.py   (or: python test_collector.py)"""
import sqlite3
import tempfile
from pathlib import Path

import collector
import config
import providers
import storage


_a, _lat, _lon = list(collector.area_centroids().items())[0][0], *list(collector.area_centroids().values())[0]
FIRST_AREA, AREA_LAT, AREA_LON = _a, _lat, _lon


class FakeResp:
    def __init__(self, payload, status=200):
        self._p, self.status_code = payload, status
    def json(self): return self._p
    def raise_for_status(self): pass


class FakeSession:
    """Returns canned TomTom / Open-Meteo payloads in the documented shapes."""
    def get(self, url, params=None, timeout=None):
        if "flowSegmentData" in url:
            return FakeResp({"flowSegmentData": {
                "frc": "FRC2", "currentSpeed": 20, "freeFlowSpeed": 40,
                "currentTravelTime": 120, "freeFlowTravelTime": 60,
                "confidence": 0.9, "roadClosure": False,
                "coordinates": {"coordinate": [
                    {"latitude": float(params["point"].split(",")[0]) + 0.001,
                     "longitude": float(params["point"].split(",")[1])}]}}})
        if "incidentDetails" in url:
            return FakeResp({"incidents": [
                {"type": "Feature", "geometry": {"type": "Point",
                 "coordinates": [AREA_LON, AREA_LAT]},   # lon,lat at the first area
                 "properties": {"iconCategory": 1, "magnitudeOfDelay": 2, "delay": 180}},
                {"type": "Feature", "geometry": {"type": "Point",
                 "coordinates": [AREA_LON, AREA_LAT]},
                 "properties": {"iconCategory": 9, "magnitudeOfDelay": 1, "delay": 30}},
                {"type": "Feature", "geometry": {"type": "Point",
                 "coordinates": [AREA_LON, AREA_LAT]},
                 "properties": {"iconCategory": 6, "magnitudeOfDelay": 3, "delay": 400}},
                {"type": "Feature", "geometry": {"type": "LineString",
                 "coordinates": [[70.0, 10.0], [70.1, 10.1]]},   # far away: ignored
                 "properties": {"iconCategory": 6, "magnitudeOfDelay": 1, "delay": 10}}]})
        if "open-meteo" in url:
            n = len(params["latitude"].split(","))
            return FakeResp([{"current": {"temperature_2m": 25, "precipitation": 0.4,
                              "weather_code": 61, "wind_speed_10m": 9,
                              "visibility": 8000}}] * n)
        raise AssertionError(url)


def _db():
    return storage.connect(Path(tempfile.mkdtemp()) / "t.db")


def test_real_provider_parsing():
    s = FakeSession()
    tt, wx = providers.TomTom("k", s), providers.OpenMeteo(s)
    con = _db()
    n = collector.run_cycle(con, tt, tt, wx)
    assert n == len(config.POINTS)
    r = con.execute("SELECT travel_time_index, speed_ratio FROM flow LIMIT 1").fetchone()
    assert r == (2.0, 0.5)
    ind = con.execute("SELECT incident_count, roadworks_count, jam_count, max_magnitude "
                      "FROM incidents WHERE area=?", (FIRST_AREA,)).fetchone()
    assert ind == (1, 1, 1, 3)                      # accident / roadworks / jam split out
    assert con.execute("SELECT SUM(incident_count+roadworks_count+jam_count) FROM incidents"
                       ).fetchone()[0] == 3         # far incident dropped
    frc, snap = con.execute("SELECT frc, snap_km FROM flow LIMIT 1").fetchone()
    assert frc == "FRC2" and 0.09 < snap < 0.13     # 0.001 deg lat is about 111 m
    assert con.execute("SELECT weather FROM weather LIMIT 1").fetchone()[0] == "Rain"
    assert providers.weather_label(1, 40) == "Windy" and providers.weather_label(61, 40) == "Rain"
    assert storage.usage(con, "tomtom_flow") == len(config.POINTS)


def test_export_uses_project_column_names():
    import export, pandas as pd
    s = FakeSession()
    tt, wx = providers.TomTom("k", s), providers.OpenMeteo(s)
    con = _db()
    collector.run_cycle(con, tt, tt, wx)
    out = export.build(pd.read_sql_query(export.SQL, con))
    for col in ["Date", "Area Name", "Road/Intersection Name", "Average Speed",
                "Travel Time Index", "Congestion Level", "Incident Reports",
                "Weather Conditions", "Roadwork and Construction Activity",
                "Pedestrian and Cyclist Count", "Traffic Volume"]:
        assert col in out.columns, col
    first = out[out["Area Name"] == FIRST_AREA].iloc[0]
    assert first["Roadwork and Construction Activity"] == "Yes"
    assert first["Incident Reports"] == 1           # jam and roadworks not counted
    assert first["Congestion Level"] == 50.0        # speed 20 / free flow 40
    assert out["Traffic Volume"].isna().all()       # unavailable, left empty


def test_budget_guard_blocks_overspend():
    con = _db()
    storage.add_usage(con, "tomtom_flow", config.MONTHLY_FLOW_BUDGET - 3)
    m = providers.Mock()
    assert collector.run_cycle(con, m, m, m) == 0   # 16 calls would exceed budget


def test_failures_do_not_crash_cycle():
    class Boom(providers.Mock):
        def flow(self, lat, lon): raise RuntimeError("x")
    con = _db()
    b = Boom()
    assert collector.run_cycle(con, b, b, b) == 0
    assert con.execute("SELECT COUNT(*) FROM weather").fetchone()[0] > 0


def test_safe_interval_respects_budget():
    s = collector.min_safe_interval_s()
    calls = len(config.POINTS) * 30.44 * 86400 / s
    assert calls <= config.MONTHLY_FLOW_BUDGET * config.BUDGET_SAFETY_MARGIN + 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
