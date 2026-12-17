from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import statsmodels.api as sm
import statsmodels.formula.api as smf
from lightgbm import LGBMRegressor
from sklearn.model_selection import train_test_split


def normalized_gini(y_true: np.ndarray, y_pred: np.ndarray, exposure: np.ndarray) -> float:
    """Computes exposure-weighted Normalized Gini Coefficient (standard actuarial lift metric)."""
    order = np.argsort(y_pred)
    y_true_s = y_true[order]
    exp_s = exposure[order]

    cum_exp = np.cumsum(exp_s) / np.sum(exp_s)
    cum_loss = np.cumsum(y_true_s) / np.sum(y_true_s)
    gini_model = np.sum((cum_loss[1:] + cum_loss[:-1]) * np.diff(cum_exp)) - 1.0

    # Oracle ordering
    oracle_order = np.argsort(y_true / np.maximum(exposure, 1e-6))
    y_true_o = y_true[oracle_order]
    exp_o = exposure[oracle_order]
    cum_exp_o = np.cumsum(exp_o) / np.sum(exp_o)
    cum_loss_o = np.cumsum(y_true_o) / np.sum(y_true_o)
    gini_oracle = np.sum((cum_loss_o[1:] + cum_loss_o[:-1]) * np.diff(cum_exp_o)) - 1.0

    return float(gini_model / gini_oracle)


def train_hybrid_actuarial_engine():
    df = pd.read_csv("data/raw/syntelematics/syntelematics_100k.csv")
    train_df, test_df = train_test_split(df, test_size=0.25, random_state=42)
    train_df = train_df.copy()
    test_df = test_df.copy()

    # --- STAGE 1: TRADITIONAL ACTUARIAL BASELINE (DEMOGRAPHICS ONLY) ---
    freq_formula_base = "claim_count ~ driver_age + I(driver_age**2) + vehicle_age + C(region)"
    glm_freq_base = smf.glm(
        formula=freq_formula_base,
        data=train_df,
        family=sm.families.Poisson(),
        offset=np.log(train_df["exposure"]),
    ).fit()

    sev_train = train_df[train_df["claim_count"] > 0].copy()
    sev_train["avg_sev"] = sev_train["claim_amount"] / sev_train["claim_count"]
    sev_formula = "avg_sev ~ vehicle_value_usd + C(region)"
    glm_sev = smf.glm(
        formula=sev_formula,
        data=sev_train,
        family=sm.families.Gamma(sm.families.links.Log()),
        freq_weights=sev_train["claim_count"],
    ).fit()

    test_df["pred_freq_base"] = glm_freq_base.predict(test_df, offset=np.log(test_df["exposure"]))
    test_df["pred_sev_base"] = glm_sev.predict(test_df)
    test_df["pure_premium_base"] = test_df["pred_freq_base"] * test_df["pred_sev_base"]

    # --- STAGE 2: TELEMATICS ML RISK SCORER (0-100 SCALE, POTHOLE-NEUTRAL) ---
    # Note: road_roughness_index is excluded so drivers on rough roads are NOT penalized
    telematics_features = [
        "harsh_braking_per_100km",
        "harsh_accel_per_100km",
        "sharp_cornering_per_100km",
        "speeding_ratio",
        "pct_night_driving",
        "pct_highway",
        "annual_km",
    ]

    lgbm_risk = LGBMRegressor(
        objective="poisson",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbose=-1,
    )
    lgbm_risk.fit(
        train_df[telematics_features],
        train_df["claim_count"],
        init_score=np.log(train_df["exposure"]),
    )

    # Raw log-risk multiplier -> Calibrate to intuitive 0-100 Safety Score (100 = Safest)
    raw_log_risk_train = lgbm_risk.predict(train_df[telematics_features], raw_score=True)
    p5, p95 = np.percentile(raw_log_risk_train, [2, 98])

    def to_safety_score(raw_scores: np.ndarray) -> np.ndarray:
        norm = (raw_scores - p5) / (p95 - p5)
        return np.round(np.clip(100.0 * (1.0 - norm), 0.0, 100.0), 1)

    train_df["telematics_safety_score"] = to_safety_score(raw_log_risk_train)
    raw_log_risk_test = lgbm_risk.predict(test_df[telematics_features], raw_score=True)
    test_df["telematics_safety_score"] = to_safety_score(raw_log_risk_test)

    # --- STAGE 3: HYBRID ACTUARIAL-ML PRICING GLM ---
    freq_formula_hybrid = (
        "claim_count ~ driver_age + I(driver_age**2) + vehicle_age + C(region) + telematics_safety_score"
    )
    glm_freq_hybrid = smf.glm(
        formula=freq_formula_hybrid,
        data=train_df,
        family=sm.families.Poisson(),
        offset=np.log(train_df["exposure"]),
    ).fit()

    sev_formula_hybrid = "avg_sev ~ vehicle_value_usd + C(region) + speeding_ratio + pct_highway"
    glm_sev_hybrid = smf.glm(
        formula=sev_formula_hybrid,
        data=sev_train,
        family=sm.families.Gamma(sm.families.links.Log()),
        freq_weights=sev_train["claim_count"],
    ).fit()

    test_df["pred_freq_hybrid"] = glm_freq_hybrid.predict(test_df, offset=np.log(test_df["exposure"]))
    test_df["pred_sev_hybrid"] = glm_sev_hybrid.predict(test_df)
    test_df["pure_premium_hybrid"] = test_df["pred_freq_hybrid"] * test_df["pred_sev_hybrid"]

    # --- STAGE 4: ACTUARIAL EVALUATION (NORMALIZED GINI & LIFT) ---
    gini_base = normalized_gini(
        test_df["claim_amount"].values, test_df["pure_premium_base"].values, test_df["exposure"].values
    )
    gini_hybrid = normalized_gini(
        test_df["claim_amount"].values, test_df["pure_premium_hybrid"].values, test_df["exposure"].values
    )

    print("=== MODULE 2: ACTUARIAL PRICING PERFORMANCE (25,000 TEST POLICIES) ===")
    print(f"Traditional Demographic GLM -> Normalized Gini: {gini_base:.4f}")
    print(f"Hybrid Telematics-ML Model  -> Normalized Gini: {gini_hybrid:.4f}")
    print(f"Actuarial Lift Improvement  -> +{(gini_hybrid - gini_base) * 100:.2f} Gini points\n")
    print(f"Telematics Safety Score Coefficient in Frequency GLM: {glm_freq_hybrid.params['telematics_safety_score']:.5f} (p={glm_freq_hybrid.pvalues['telematics_safety_score']:.2e})")

    # Save Figures for Thesis
    docs_dir = Path("thesis_docs")
    docs_dir.mkdir(parents=True, exist_ok=True)

    # Figure 3: Decile Lift Chart
    test_df["risk_decile"] = pd.qcut(test_df["pure_premium_hybrid"], q=10, labels=False) + 1
    lift = test_df.groupby("risk_decile").agg(
        actual_loss=("claim_amount", "mean"),
        base_pred=("pure_premium_base", "mean"),
        hybrid_pred=("pure_premium_hybrid", "mean"),
    )

    plt.figure(figsize=(9, 5.5))
    plt.plot(lift.index, lift["actual_loss"], "o-", linewidth=2.5, label="Actual Observed Loss (USD)", color="#111111")
    plt.plot(lift.index, lift["hybrid_pred"], "s--", linewidth=2, label="Hybrid Telematics-ML Premium", color="#1f77b4")
    plt.plot(lift.index, lift["base_pred"], "^:", linewidth=2, label="Traditional Demographic GLM", color="#d62728")
    plt.title("Actuarial Decile Lift Chart: Actual Loss vs. Predicted Pure Premium")
    plt.xlabel("Predicted Risk Decile (1 = Safest Drivers, 10 = Highest Risk)")
    plt.ylabel("Mean Annual Pure Premium / Loss (USD)")
    plt.xticks(range(1, 11))
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(docs_dir / "fig3_actuarial_lift_chart.png", dpi=300)
    plt.close()

    # Figure 4: SHAP Explainability Summary
    explainer = shap.TreeExplainer(lgbm_risk)
    shap_sample = test_df[telematics_features].iloc[:1000]
    shap_values = explainer.shap_values(shap_sample)

    plt.figure(figsize=(9, 5.5))
    shap.summary_plot(shap_values, shap_sample, show=False)
    plt.title("SHAP Behavioral Risk Impact on Claim Frequency")
    plt.tight_layout()
    plt.savefig(docs_dir / "fig4_shap_pricing_explanations.png", dpi=300)
    plt.close()

    # Save complete pricing bundle for FastAPI backend
    artifact_dir = Path("models_artifacts")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "lgbm_risk": lgbm_risk,
            "glm_freq_base": glm_freq_base,
            "glm_freq_hybrid": glm_freq_hybrid,
            "glm_sev_hybrid": glm_sev_hybrid,
            "telematics_features": telematics_features,
            "score_bounds": (float(p5), float(p95)),
            "shap_explainer": explainer,
        },
        artifact_dir / "actuarial_pricing_bundle.pkl",
    )

    # Save scored test sample for frontend portfolio explorer
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    test_df.head(500).to_csv("data/processed/scored_portfolio_sample.csv", index=False)
    print("\nSaved pricing engine -> models_artifacts/actuarial_pricing_bundle.pkl")
    print("Saved thesis figures -> thesis_docs/fig3_actuarial_lift_chart.png & fig4_shap_pricing_explanations.png")


if __name__ == "__main__":
    train_hybrid_actuarial_engine()
