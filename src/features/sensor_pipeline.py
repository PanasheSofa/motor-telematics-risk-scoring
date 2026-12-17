from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


def load_and_clean_sensor_data(csv_path: str | Path, window_length: int = 7, polyorder: int = 2) -> pd.DataFrame:
    """
    Loads raw smartphone IMU readings and applies Savitzky-Golay smoothing
    to suppress high-frequency engine/mount vibration without flattening peaks.
    """
    df = pd.read_csv(csv_path).copy()
    df = df.rename(columns={"Target(Class)": "target_class"})

    imu_cols = ["GyroX", "GyroY", "GyroZ", "AccX", "AccY", "AccZ"]
    for col in imu_cols:
        df[f"{col}_smooth"] = savgol_filter(df[col].values, window_length=window_length, polyorder=polyorder)

    return df


def engineer_kinematic_and_pothole_features(df: pd.DataFrame, rolling_win: int = 10) -> pd.DataFrame:
    """
    Engineers telematics risk features and separates horizontal aggressive maneuvers
    from vertical Z-axis road roughness (pothole/bump) shocks.
    """
    out = df.copy()

    # 1. Horizontal (Braking/Acceleration/Cornering) vs Vertical (Road Surface) Acceleration
    out["horiz_acc_mag"] = np.sqrt(out["AccX_smooth"] ** 2 + out["AccY_smooth"] ** 2)
    out["total_acc_mag"] = np.sqrt(out["AccX_smooth"] ** 2 + out["AccY_smooth"] ** 2 + out["AccZ_smooth"] ** 2)
    out["gyro_mag"] = np.sqrt(out["GyroX_smooth"] ** 2 + out["GyroY_smooth"] ** 2 + out["GyroZ_smooth"] ** 2)

    # 2. Jerk (Rate of change of acceleration - captures suddenness of maneuvers)
    out["horiz_jerk"] = out["horiz_acc_mag"].diff().fillna(0.0).abs()
    out["vert_jerk_z"] = out["AccZ_smooth"].diff().fillna(0.0).abs()

    # 3. Emerging-Market Road-Shock Ratio (High Z-shock relative to horizontal maneuver)
    # High ratio -> likely pothole/speed-hump impact rather than reckless braking/swerving
    out["pothole_shock_ratio"] = out["vert_jerk_z"] / (out["horiz_jerk"] + 1e-3)

    # 4. Rolling Window Behavioral Aggregations (captures sustained driving style)
    for col in ["horiz_acc_mag", "gyro_mag", "horiz_jerk", "vert_jerk_z", "pothole_shock_ratio"]:
        out[f"{col}_roll_mean"] = out[col].rolling(window=rolling_win, min_periods=1).mean()
        out[f"{col}_roll_std"] = out[col].rolling(window=rolling_win, min_periods=1).std().fillna(0.0)
        out[f"{col}_roll_max"] = out[col].rolling(window=rolling_win, min_periods=1).max()

    return out


if __name__ == "__main__":
    raw_path = Path("data/raw/sensor_behavior/sensor_raw.csv")
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)

    df_clean = load_and_clean_sensor_data(raw_path)
    print("Target Class Distribution:")
    print(df_clean["target_class"].value_counts())

    df_features = engineer_kinematic_and_pothole_features(df_clean)
    out_file = processed_dir / "sensor_features.csv"
    df_features.to_csv(out_file, index=False)
    print(f"\nSaved engineered sensor dataset: {df_features.shape} -> {out_file}")
