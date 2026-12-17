from pathlib import Path
import numpy as np
import pandas as pd

ZIM_PROVINCES = [
    "Harare_Metropolitan",
    "Bulawayo_Metropolitan",
    "Manicaland",
    "Mashonaland_Central",
    "Mashonaland_East",
    "Mashonaland_West",
    "Masvingo",
    "Matabeleland_North",
    "Matabeleland_South",
    "Midlands",
]

PROVINCE_WEIGHTS = [0.34, 0.14, 0.09, 0.05, 0.06, 0.07, 0.08, 0.05, 0.04, 0.08]

# Baseline road roughness (potholes/gravel/corrugations) & intercity highway share by province
PROVINCE_ROUGHNESS = {
    "Harare_Metropolitan": 0.42,
    "Bulawayo_Metropolitan": 0.38,
    "Manicaland": 0.58,
    "Mashonaland_Central": 0.62,
    "Mashonaland_East": 0.52,
    "Mashonaland_West": 0.55,
    "Masvingo": 0.48,
    "Matabeleland_North": 0.60,
    "Matabeleland_South": 0.57,
    "Midlands": 0.46,
}

PROVINCE_HIGHWAY_SHARE = {
    "Harare_Metropolitan": 0.18,
    "Bulawayo_Metropolitan": 0.22,
    "Manicaland": 0.55,
    "Mashonaland_Central": 0.48,
    "Mashonaland_East": 0.52,
    "Mashonaland_West": 0.56,
    "Masvingo": 0.68,
    "Matabeleland_North": 0.65,
    "Matabeleland_South": 0.66,
    "Midlands": 0.60,
}


def generate_syntelematics_portfolio(n_policies: int = 100_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    policy_id = [f"ZW-POL-{i:06d}" for i in range(1, n_policies + 1)]
    exposure = np.round(rng.uniform(0.25, 1.0, size=n_policies), 3)
    driver_age = rng.integers(18, 76, size=n_policies)
    years_licensed = np.clip(driver_age - 18 - rng.integers(0, 5, size=n_policies), 0, 55)
    vehicle_age = rng.integers(0, 22, size=n_policies)
    vehicle_value_usd = np.round(
        np.clip(rng.lognormal(mean=9.35, sigma=0.55, size=n_policies), 2500, 75000), 2
    )
    region = rng.choice(ZIM_PROVINCES, p=PROVINCE_WEIGHTS, size=n_policies)

    latent_risk = rng.normal(loc=0.0, scale=1.0, size=n_policies)

    annual_km = np.round(
        exposure * np.clip(rng.lognormal(mean=9.50, sigma=0.45, size=n_policies), 1500, 65000), 1
    )
    pct_night_driving = np.round(
        np.clip(0.12 + 0.05 * latent_risk + rng.normal(0, 0.06, n_policies), 0.0, 0.65), 3
    )

    base_hwy = np.array([PROVINCE_HIGHWAY_SHARE[r] for r in region])
    pct_highway = np.round(np.clip(base_hwy + rng.normal(0, 0.10, n_policies), 0.05, 0.90), 3)

    harsh_braking_per_100km = np.round(
        np.clip(np.exp(0.6 + 0.55 * latent_risk + rng.normal(0, 0.35, n_policies)), 0.0, 25.0), 2
    )
    harsh_accel_per_100km = np.round(
        np.clip(np.exp(0.5 + 0.50 * latent_risk + rng.normal(0, 0.35, n_policies)), 0.0, 22.0), 2
    )
    sharp_cornering_per_100km = np.round(
        np.clip(np.exp(0.3 + 0.45 * latent_risk + rng.normal(0, 0.35, n_policies)), 0.0, 18.0), 2
    )
    speeding_ratio = np.round(
        np.clip(0.08 + 0.06 * latent_risk + rng.normal(0, 0.05, n_policies), 0.0, 0.60), 3
    )

    base_rough = np.array([PROVINCE_ROUGHNESS[r] for r in region])
    road_roughness_index = np.round(
        np.clip(base_rough + rng.normal(0, 0.14, n_policies), 0.05, 1.0), 3
    )

    # Actuarial Claim Frequency (Poisson GLM DGP)
    age_effect = np.where(driver_age < 25, 0.45, np.where(driver_age > 65, 0.25, 0.0))
    corridor_effect = np.where(
        np.isin(region, ["Masvingo", "Matabeleland_North", "Matabeleland_South", "Manicaland"]), 0.18, 0.05
    )
    telematics_log_risk = (
        0.055 * harsh_braking_per_100km
        + 0.040 * harsh_accel_per_100km
        + 0.045 * sharp_cornering_per_100km
        + 1.85 * speeding_ratio
        + 1.40 * pct_night_driving
        + 0.18 * (annual_km / 15000.0)
    )
    log_lambda = -2.85 + age_effect + corridor_effect + telematics_log_risk
    claim_count = rng.poisson(lam=exposure * np.exp(log_lambda))

    # Actuarial Claim Severity (Gamma GLM DGP in USD)
    mean_severity = (
        850.0
        + 0.045 * vehicle_value_usd
        + 900.0 * speeding_ratio
        + 450.0 * pct_highway
        + 350.0 * pct_night_driving
    )
    gamma_shape = 2.5
    claim_amount = np.where(
        claim_count > 0,
        np.round(rng.gamma(shape=gamma_shape, scale=(mean_severity / gamma_shape) * claim_count), 2),
        0.0,
    )

    return pd.DataFrame(
        {
            "policy_id": policy_id,
            "exposure": exposure,
            "driver_age": driver_age,
            "years_licensed": years_licensed,
            "vehicle_age": vehicle_age,
            "vehicle_value_usd": vehicle_value_usd,
            "region": region,
            "annual_km": annual_km,
            "pct_night_driving": pct_night_driving,
            "pct_highway": pct_highway,
            "harsh_braking_per_100km": harsh_braking_per_100km,
            "harsh_accel_per_100km": harsh_accel_per_100km,
            "sharp_cornering_per_100km": sharp_cornering_per_100km,
            "speeding_ratio": speeding_ratio,
            "road_roughness_index": road_roughness_index,
            "claim_count": claim_count,
            "claim_amount": claim_amount,
        }
    )


if __name__ == "__main__":
    out_dir = Path("data/raw/syntelematics")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "syntelematics_100k.csv"
    df_policies = generate_syntelematics_portfolio()
    df_policies.to_csv(out_path, index=False)
    print(f"Generated {len(df_policies):,} nationwide Zimbabwe policies -> {out_path}")
