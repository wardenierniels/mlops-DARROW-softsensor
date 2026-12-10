import argparse
import os
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_data", type=str, required=True)
    parser.add_argument("--transformed_data", type=str, required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.raw_data)

    # Parse timestamp en maak cyclische tijdskenmerken (dag- en seizoenspatroon)
    df["DATETIME"] = pd.to_datetime(df["DATETIME"], errors="coerce")
    df = df.dropna(subset=["DATETIME"]).sort_values("DATETIME")

    df["hour"] = df["DATETIME"].dt.hour
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["dayofweek"] = df["DATETIME"].dt.dayofweek

    feature_cols = [
        "Q_inf",
        "Q_air_1",
        "Q_air_2",
        "Q_air_3",
        "Q_air_4",
        "Q_air_5",
        "Temp",
        "hour_sin",
        "hour_cos",
        "dayofweek",
    ]
    target_col = "NH4"

    # Selecteer kolommen en filter ontbrekende of fysisch onmogelijke sensorwaarden
    clean_df = df[feature_cols + [target_col]].dropna()
    clean_df = clean_df[(clean_df["Q_inf"] > 0) & (clean_df[target_col] >= 0)]

    os.makedirs(args.transformed_data, exist_ok=True)
    output_path = os.path.join(args.transformed_data, "cleaned_darrow.csv")
    clean_df.to_csv(output_path, index=False)
    print(f"Opgeschoonde dataset opgeslagen op {output_path} met {len(clean_df)} rijen.")


if __name__ == "__main__":
    main()
