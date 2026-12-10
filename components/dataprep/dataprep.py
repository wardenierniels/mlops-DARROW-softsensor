import argparse
import os
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_data", type=str, required=True)
    parser.add_argument("--transformed_data", type=str, required=True)
    args = parser.parse_args()

    # Lees CSV in (detecteer automatisch komma of puntkomma)
    df = pd.read_csv(args.raw_data, sep=None, engine="python")
    df.columns = df.columns.str.strip()
    print("Gevonden kolommen in ruwe dataset:", list(df.columns))

    # Zoek de datum/tijd kolom (ongeacht hoofdletters)
    dt_col = next((c for c in df.columns if "date" in c.lower() or "time" in c.lower()), None)
    if dt_col is None:
        raise ValueError(f"Geen datum/tijd kolom gevonden in kolommen: {list(df.columns)}")

    df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce")
    df = df.dropna(subset=[dt_col]).sort_values(dt_col)

    df["hour"] = df[dt_col].dt.hour
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["dayofweek"] = df[dt_col].dt.dayofweek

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

    # Controleer of alle vereiste kolommen aanwezig zijn
    missing = [c for c in feature_cols + [target_col] if c not in df.columns]
    if missing:
        raise KeyError(f"Ontbrekende kolommen: {missing}. Beschikbaar: {list(df.columns)}")

    # Zet kolommen expliciet om naar numeriek en filter ongeldige waarden
    for col in feature_cols + [target_col]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    clean_df = df[feature_cols + [target_col]].dropna()
    clean_df = clean_df[(clean_df["Q_inf"] > 0) & (clean_df[target_col] >= 0)]

    os.makedirs(args.transformed_data, exist_ok=True)
    output_path = os.path.join(args.transformed_data, "cleaned_darrow.csv")
    clean_df.to_csv(output_path, index=False)
    print(f"Opgeschoonde dataset opgeslagen op {output_path} met {len(clean_df)} rijen.")


if __name__ == "__main__":
    main()
