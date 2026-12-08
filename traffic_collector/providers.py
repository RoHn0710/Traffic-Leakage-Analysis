"""API clients: TomTom (flow, incidents), Open-Meteo (weather), and a mock."""
import math
import random
import time
import logging

import requests

import config

log = logging.getLogger("collector")


def haversine_km(lat1, lon1, lat2, lon2):
    q = math.pi / 180
    a = (math.sin((lat2 - lat1) * q / 2) ** 2 +
         math.cos(lat1 * q) * math.cos(lat2 * q) * math.sin((lon2 - lon1) * q / 2) ** 2)
    return 12742 * math.asin(math.sqrt(a))

# WMO weather codes -> labels close to the dataset's Weather categories
_WMO = {
    0: "Clear", 1: "Clear", 2: "Overcast", 3: "Overcast",
    45: "Fog", 48: "Fog",
    51: "Rain", 53: "Rain", 55: "Rain", 56: "Rain", 57: "Rain",
    61: "Rain", 63: "Rain", 65: "Rain", 66: "Rain", 67: "Rain",
    80: "Rain", 81: "Rain", 82: "Rain",
    95: "Rain", 96: "Rain", 99: "Rain",     # thunderstorms: grouped with Rain
}
WINDY_KMH = 35


def weather_label(code, wind_kmh=None):
    """Dataset-style label: Clear / Overcast / Fog / Rain / Windy."""
    if code is None:
        return None
    label = _WMO.get(int(code), "Clear")
    if label in ("Clear", "Overcast") and wind_kmh is not None and wind_kmh >= WINDY_KMH:
        return "Windy"
    return label


def _get_json(session, url, params):
    """GET with retries and exponential backoff. Raises after MAX_RETRIES."""
    last = None
    for attempt in range(1, config.MAX_RETRIES + 1):
        try:
            r = session.get(url, params=params, timeout=config.REQUEST_TIMEOUT_S)
            if r.status_code == 429:
                raise requests.HTTPError("429 rate limited", response=r)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as e:
            last = e
            # Never log the URL: it contains the API key.
            log.warning("request failed (attempt %d/%d): %s",
                        attempt, config.MAX_RETRIES, type(e).__name__)
            time.sleep(2 ** attempt)
    raise last


class TomTom:
    FLOW_URL = "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"
    INCIDENT_URL = "https://api.tomtom.com/traffic/services/5/incidentDetails"

    def __init__(self, key, session=None):
        if not key:
            raise RuntimeError("TOMTOM_API_KEY is not set (use --mock to test offline)")
        self.key = key
        self.s = session or requests.Session()

    def flow(self, lat, lon):
        j = _get_json(self.s, self.FLOW_URL,
                      {"key": self.key, "point": f"{lat},{lon}", "unit": "kmph"})
        d = j["flowSegmentData"]
        pts = (d.get("coordinates") or {}).get("coordinate") or []
        snap_km = None
        if pts:
            snap_km = min(haversine_km(lat, lon, c["latitude"], c["longitude"]) for c in pts)
        return {
            "frc": d.get("frc"),
            "snap_km": snap_km,
            "current_speed": d.get("currentSpeed"),
            "free_flow_speed": d.get("freeFlowSpeed"),
            "current_travel_time": d.get("currentTravelTime"),
            "free_flow_travel_time": d.get("freeFlowTravelTime"),
            "confidence": d.get("confidence"),
            "road_closure": int(bool(d.get("roadClosure"))),
        }

    def incidents(self, bbox):
        fields = ("{incidents{type,geometry{type,coordinates},"
                  "properties{iconCategory,magnitudeOfDelay,delay}}}")
        j = _get_json(self.s, self.INCIDENT_URL, {
            "key": self.key, "bbox": ",".join(map(str, bbox)), "fields": fields,
            "language": "en-GB", "timeValidityFilter": "present"})
        out = []
        for inc in j.get("incidents", []):
            geom = inc.get("geometry", {})
            coords = geom.get("coordinates")
            if geom.get("type") == "LineString" and coords:
                lon, lat = coords[0]
            elif geom.get("type") == "Point" and coords:
                lon, lat = coords
            else:
                continue
            p = inc.get("properties", {})
            out.append({"lat": lat, "lon": lon,
                        "category": p.get("iconCategory"),
                        "magnitude": p.get("magnitudeOfDelay"),
                        "delay_s": p.get("delay") or 0})
        return out


class OpenMeteo:
    URL = "https://api.open-meteo.com/v1/forecast"

    def __init__(self, session=None):
        self.s = session or requests.Session()

    def current(self, areas):
        """areas: list of (area, lat, lon). One request for all areas."""
        j = _get_json(self.s, self.URL, {
            "latitude": ",".join(str(a[1]) for a in areas),
            "longitude": ",".join(str(a[2]) for a in areas),
            "current": "temperature_2m,precipitation,weather_code,wind_speed_10m,visibility",
            "timezone": "UTC"})
        rows = j if isinstance(j, list) else [j]
        out = {}
        for (area, _, _), r in zip(areas, rows):
            c = r.get("current", {})
            out[area] = {"temp_c": c.get("temperature_2m"),
                         "precip_mm": c.get("precipitation"),
                         "weather_code": c.get("weather_code"),
                         "weather": weather_label(c.get("weather_code"), c.get("wind_speed_10m")),
                         "wind_kmh": c.get("wind_speed_10m"),
                         "visibility_m": c.get("visibility")}
        return out


class Mock:
    """Offline stand-in so the pipeline can be tested without keys or network."""
    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def flow(self, lat, lon):
        ff = self.rng.uniform(35, 60)
        cur = ff * self.rng.uniform(0.25, 1.0)
        return {"frc": "FRC3", "snap_km": round(self.rng.uniform(0, 0.1), 3),
                "current_speed": round(cur, 1), "free_flow_speed": round(ff, 1),
                "current_travel_time": round(1000 / max(cur, 1) * 3.6),
                "free_flow_travel_time": round(1000 / ff * 3.6),
                "confidence": round(self.rng.uniform(0.6, 1), 2), "road_closure": 0}

    def incidents(self, bbox):
        n = self.rng.choice([0, 0, 1, 2, 3])
        return [{"lat": self.rng.uniform(bbox[1], bbox[3]),
                 "lon": self.rng.uniform(bbox[0], bbox[2]),
                 "category": self.rng.choice([1, 6, 9]),
                 "magnitude": self.rng.choice([1, 2, 3]),
                 "delay_s": self.rng.choice([0, 60, 300])} for _ in range(n)]

    def current(self, areas):
        return {a: {"temp_c": 27.0, "precip_mm": self.rng.choice([0, 0, 1.2]),
                    "weather_code": 0, "weather": "Clear", "wind_kmh": 8.0,
                    "visibility_m": 10000} for a, _, _ in areas}
