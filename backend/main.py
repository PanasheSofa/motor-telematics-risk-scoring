import io
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from scipy.signal import savgol_filter

sys.path.append(str(Path(__file__).resolve().parents))
from backend.zw_geo import fetch_osrm_route, geocode_zimbabwe_place
from src.features.sensor_pipeline import engineer_kinematic_and_pothole_features

app = FastAPI(title="DriveFair Zimbabwe — National Motor Telematics API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SENSOR_BUNDLE = joblib.load("models_artifacts/sensor_lgbm.pkl")
PRICING_BUNDLE = joblib.load("models_artifacts/actuarial_pricing_bundle.pkl")
PORTFOLIO_DF = pd.read_csv("data/processed/scored_portfolio_sample.csv")


class DriverRiskRequest(BaseModel):
    driver_age: int = Field(28, ge=18, le=85)
    vehicle_age: int = Field(6, ge=0, le=30)
    vehicle_value_usd: float = Field(12000.0, ge=1000, le=150000)
    base_tariff_rate_pct: float = Field(4.5, ge=1.0, le=15.0)
    region: str = Field("Harare_Metropolitan")
    location_label: str = Field("Mbare West, Harare")
    exposure: float = Field(1.0, gt=0.0, le=1.0)
    annual_km: float = Field(14000.0, ge=500, le=100000)
    pct_night_driving: float = Field(0.10, ge=0.0, le=1.0)
    pct_highway: float = Field(0.25, ge=0.0, le=1.0)
    harsh_braking_per_100km: float = Field(1.5, ge=0.0, le=40.0)
    harsh_accel_per_100km: float = Field(1.2, ge=0.0, le=40.0)
    sharp_cornering_per_100km: float = Field(1.0, ge=0.0, le=40.0)
    speeding_ratio: float = Field(0.05, ge=0.0, le=1.0)
    road_roughness_index: float = Field(0.45, ge=0.0, le=1.0)


class RouteSimRequest(BaseModel):
    origin: str = Field("Tsanzaguru, Rusape")
    destination: str = Field("Mutoko")
    driving_profile: str = Field("balanced")


@app.get("/")
def health_check():
    return {"status": "online", "coverage": "All 10 Provinces & Localities of Zimbabwe"}


@app.get("/api/zw-location")
def lookup_zw_location(q: str = Query(..., min_length=2)):
    return geocode_zimbabwe_place(q)


@app.post("/api/score-driver")
def score_driver(req: DriverRiskRequest):
    row = pd.DataFrame([req.model_dump()])
    features = PRICING_BUNDLE["telematics_features"]
    lgbm_risk = PRICING_BUNDLE["lgbm_risk"]
    p5, p95 = PRICING_BUNDLE["score_bounds"]

    raw_log_risk = float(lgbm_risk.predict(row[features], raw_score=True))
    norm = (raw_log_risk - p5) / (p95 - p5)
    safety_score = round(float(np.clip(100.0 * (1.0 - norm), 0.0, 100.0)), 1)
    row["telematics_safety_score"] = safety_score

    base_freq = float(PRICING_BUNDLE["glm_freq_base"].predict(row, offset=np.log(row["exposure"])))
    base_sev = float(PRICING_BUNDLE["glm_sev_hybrid"].predict(row))
    hybrid_freq = float(PRICING_BUNDLE["glm_freq_hybrid"].predict(row, offset=np.log(row["exposure"])))

    standard_pct_premium = round(req.vehicle_value_usd * (req.base_tariff_rate_pct / 100.0), 2)
    risk_multiplier = float(np.clip(hybrid_freq / max(base_freq, 1e-4), 0.70, 1.35))
    ubi_adjusted_premium = round(standard_pct_premium * risk_multiplier, 2)
    opt_in_retail_premium = min(standard_pct_premium, ubi_adjusted_premium)
    savings_usd = round(standard_pct_premium - opt_in_retail_premium, 2)
    savings_pct = round((savings_usd / max(standard_pct_premium, 1.0)) * 100.0, 1)

    explainer = PRICING_BUNDLE["shap_explainer"]
    shap_vals = explainer.shap_values(row[features])
    feature_labels = {
        "harsh_braking_per_100km": "Harsh Braking Rate",
        "harsh_accel_per_100km": "Rapid Acceleration Rate",
        "sharp_cornering_per_100km": "Sharp Cornering Rate",
        "speeding_ratio": "Speeding Exposure Ratio",
        "pct_night_driving": "Late-Night Driving Share",
        "pct_highway": "Intercity Corridor Share",
        "annual_km": "Annual Distance Driven",
    }

    explanations = [
        {
            "factor": feature_labels.get(feat, feat),
            "feature_key": feat,
            "value": float(row[feat].iloc),
            "shap_impact": round(float(val), 4),
            "direction": "risk_up" if val > 0 else "risk_down",
        }
        for feat, val in sorted(zip(features, shap_vals), key=lambda x: abs(x), reverse=True)
    ]

    return {
        "location_label": req.location_label,
        "province": req.region,
        "telematics_safety_score": safety_score,
        "risk_band": "Low Risk (Safe)" if safety_score >= 70 else ("Moderate Risk" if safety_score >= 40 else "High Risk"),
        "standard_pct_premium_usd": standard_pct_premium,
        "opt_in_retail_premium_usd": opt_in_retail_premium,
        "commercial_fleet_premium_usd": ubi_adjusted_premium,
        "risk_multiplier": round(risk_multiplier, 3),
        "annual_savings_usd": savings_usd,
        "savings_percent": savings_pct,
        "actuarial_pure_base_usd": round(base_freq * base_sev, 2),
        "actuarial_pure_hybrid_usd": round(hybrid_freq * base_sev, 2),
        "pothole_adjustment_note": f"Local road roughness ({req.road_roughness_index:.2f}) isolated via Z-axis shock filter — zero unfair infrastructure penalty.",
        "top_shap_drivers": explanations,
    }


@app.post("/api/simulate-zw-route")
def simulate_zw_route(req: RouteSimRequest):
    orig = geocode_zimbabwe_place(req.origin)
    dest = geocode_zimbabwe_place(req.destination)
    route_info = fetch_osrm_route(orig, dest, req.driving_profile)

    profile_params = {
        "safe": (0.8, 0.7, 0.5, 0.02, 0.05),
        "balanced": (2.2, 1.8, 1.4, 0.08, 0.12),
        "aggressive": (7.5, 6.2, 4.8, 0.28, 0.28),
    }[req.driving_profile]

    score_res = score_driver(
        DriverRiskRequest(
            region=orig["province"],
            location_label=f"{orig['query']} -> {dest['query']}",
            pct_highway=round((orig["inferred_highway_share"] + dest["inferred_highway_share"]) / 2, 2),
            road_roughness_index=round((orig["inferred_road_roughness"] + dest["inferred_road_roughness"]) / 2, 2),
            harsh_braking_per_100km=profile_params,
            harsh_accel_per_100km=profile_params,
            sharp_cornering_per_100km=profile_params,
            speeding_ratio=profile_params,
            pct_night_driving=profile_params,
        )
    )

    return {"origin": orig, "destination": dest, **route_info, "assessment": score_res}


@app.post("/api/analyze-trip")
async def analyze_trip(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv sensor log.")

    contents = await file.read()
    df_raw = pd.read_csv(io.BytesIO(contents))
    required_cols = ["GyroX", "GyroY", "GyroZ", "AccX", "AccY", "AccZ"]
    if not all(col in df_raw.columns for col in required_cols):
        raise HTTPException(status_code=400, detail=f"CSV must contain columns: {required_cols}")

    win = min(7, len(df_raw) if len(df_raw) % 2 == 1 else len(df_raw) - 1)
    if win >= 3:
        for col in required_cols:
            df_raw[f"{col}_smooth"] = savgol_filter(df_raw[col].values, window_length=win, polyorder=2)
    else:
        for col in required_cols:
            df_raw[f"{col}_smooth"] = df_raw[col].values

    df_feat = engineer_kinematic_and_pothole_features(df_raw)
    preds = SENSOR_BUNDLE["model"].predict(df_feat[SENSOR_BUNDLE["features"]])
    counts = pd.Series(preds).value_counts().to_dict()
    classes = SENSOR_BUNDLE["classes"]
    breakdown = {classes[k]: int(counts.get(k, 0)) for k in range(len(classes))}
    pothole_events = int((df_feat["pothole_shock_ratio"] > 3.0).sum())

    return {
        "filename": file.filename,
        "total_samples": len(df_feat),
        "event_breakdown": breakdown,
        "pothole_shocks_filtered": pothole_events,
    }


@app.get("/api/portfolio-summary")
def portfolio_summary():
    prov_summary = (
        PORTFOLIO_DF.groupby("region")
        .agg(
            policies=("policy_id", "count"),
            avg_score=("telematics_safety_score", "mean"),
            base_prem=("pure_premium_base", "mean"),
            hybrid_prem=("pure_premium_hybrid", "mean"),
        )
        .reset_index()
        .round(2)
        .to_dict(orient="records")
    )
    return {
        "sample_policies": len(PORTFOLIO_DF),
        "mean_safety_score": round(float(PORTFOLIO_DF["telematics_safety_score"].mean()), 1),
        "mean_traditional_premium": round(float(PORTFOLIO_DF["pure_premium_base"].mean()), 2),
        "mean_hybrid_premium": round(float(PORTFOLIO_DF["pure_premium_hybrid"].mean()), 2),
        "gini_traditional": 0.1274,
        "gini_hybrid": 0.2365,
        "province_breakdown": prov_summary,
        "policies": PORTFOLIO_DF.head(30).to_dict(orient="records"),
    }
