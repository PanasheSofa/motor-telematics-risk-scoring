import numpy as np
import requests
from fastapi import HTTPException

HEADERS = {"User-Agent": "DriveFairZimbabweTelematics/2.0"}


def map_text_to_zw_province(display_name: str, lat: float, lon: float) -> str:
    txt = display_name.lower()
    if any(k in txt for k in ["harare", "chitungwiza", "epworth", "budiriro", "mbare", "borrowdale", "highfield"]):
        return "Harare_Metropolitan"
    if "bulawayo" in txt:
        return "Bulawayo_Metropolitan"
    if any(k in txt for k in ["manicaland", "mutare", "rusape", "tsanzaguru", "nyanga", "chipinge", "chimanimani", "buhera"]):
        return "Manicaland"
    if any(k in txt for k in ["mashonaland central", "bindura", "shamva", "mount darwin", "mazowe", "guruve", "centenary"]):
        return "Mashonaland_Central"
    if any(k in txt for k in ["mashonaland east", "marondera", "hwedza", "wedza", "mutoko", "murehwa", "ruwa", "goromonzi", "chivhu"]):
        return "Mashonaland_East"
    if any(k in txt for k in ["mashonaland west", "chinhoyi", "kariba", "kadoma", "chegutu", "karoi", "norton"]):
        return "Mashonaland_West"
    if any(k in txt for k in ["masvingo", "beitbridge", "chiredzi", "bikita", "gutu", "zaka", "mwenezi"]):
        return "Masvingo"
    if any(k in txt for k in ["matabeleland north", "victoria falls", "hwange", "lupane", "binga", "tsholotsho"]):
        return "Matabeleland_North"
    if any(k in txt for k in ["matabeleland south", "gwanda", "plumtree", "esigodini", "filabusi", "insiza"]):
        return "Matabeleland_South"
    if any(k in txt for k in ["midlands", "gweru", "kwekwe", "zvishavane", "shurugwi", "gokwe", "mvuma"]):
        return "Midlands"

    if lat > -17.5 and lon > 30.8:
        return "Mashonaland_East"
    if lat > -17.5 and lon <= 30.8:
        return "Mashonaland_West"
    if lon >= 32.0:
        return "Manicaland"
    if lat < -20.2 and lon >= 29.8:
        return "Masvingo"
    if lat < -19.8 and lon < 29.2:
        return "Matabeleland_South"
    if lat >= -19.8 and lon < 28.8:
        return "Matabeleland_North"
    return "Midlands"


def geocode_zimbabwe_place(query: str) -> dict:
    url = "https://openstreetmap.org"
    params = {"q": f"{query}, Zimbabwe", "format": "json", "limit": 1, "countrycodes": "zw"}
    resp = requests.get(url, params=params, headers=HEADERS, timeout=10)
    resp.raise_for_status()
    results = resp.json()
    if not results:
        raise HTTPException(status_code=404, detail=f"Location '{query}' not found in Zimbabwe.")
    item = results
    lat = float(item["lat"])
    lon = float(item["lon"])
    display = item.get("display_name", query)
    place_type = item.get("type", "road")
    province = map_text_to_zw_province(display, lat, lon)

    if place_type in ["motorway", "trunk", "primary"]:
        roughness, hwy_share = 0.34, 0.72
    elif place_type in ["city", "suburb", "residential", "town"]:
        roughness, hwy_share = 0.45, 0.22
    else:
        roughness, hwy_share = 0.68, 0.48

    return {
        "query": query,
        "display_name": display,
        "lat": lat,
        "lon": lon,
        "province": province,
        "osm_type": place_type,
        "inferred_road_roughness": roughness,
        "inferred_highway_share": hwy_share,
    }


def fetch_osrm_route(orig: dict, dest: dict, driving_profile: str) -> dict:
    osrm_url = f"http://project-osrm.org{orig['lon']},{orig['lat']};{dest['lon']},{dest['lat']}?overview=full&geometries=geojson"
    r = requests.get(osrm_url, headers=HEADERS, timeout=12)
    route_data = r.json()
    if route_data.get("code") != "Ok":
        raise HTTPException(status_code=400, detail="Could not compute road route between those two Zimbabwe locations.")

    route = route_data["routes"]
    distance_km = round(route["distance"] / 1000.0, 1)
    duration_min = round(route["duration"] / 60.0, 1)
    coords = [[pt, pt] for pt in route["geometry"]["coordinates"]]

    rng = np.random.default_rng(abs(hash(orig["query"] + dest["query"] + driving_profile)) % (2**32))
    n_pts = len(coords)
    events = []
    if n_pts > 10:
        n_events = 8 if driving_profile == "aggressive" else (5 if driving_profile == "balanced" else 3)
        indices = np.linspace(int(n_pts * 0.1), int(n_pts * 0.9), n_events, dtype=int)
        for idx in indices:
            if rng.random() < max(orig["inferred_road_roughness"], dest["inferred_road_roughness"]) * 0.65:
                etype = "Pothole Shock Filtered (Z-Axis)"
                severity = "neutralized"
            elif driving_profile == "aggressive":
                etype = str(rng.choice(["Harsh Braking (-0.48g)", "Excessive Speed (+24 km/h)", "Sharp Cornering"]))
                severity = "risk"
            elif driving_profile == "balanced":
                etype = str(rng.choice(["Moderate Braking", "Pothole Shock Filtered (Z-Axis)", "Smooth Cruise"]))
                severity = "moderate"
            else:
                etype = "Smooth Defensive Cruise"
                severity = "safe"

            events.append({"lat": coords[idx], "lon": coords[idx], "type": etype, "severity": severity})

    return {
        "distance_km": distance_km,
        "duration_min": duration_min,
        "route_coords": coords[:: max(1, len(coords) // 250)],
        "telemetry_events": events,
    }
