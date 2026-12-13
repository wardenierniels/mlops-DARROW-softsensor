import argparse
import os
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--transformed_data", type=str, required=True)
    parser.add_argument("--model_output", type=str, required=True)
    parser.add_argument("--registered_model_name", type=str, default="darrow-nh4-softsensor")
    args = parser.parse_args()

    mlflow.start_run()

    data_file = os.path.join(args.transformed_data, "cleaned_darrow.csv")
    df = pd.read_csv(data_file)

    X = df.drop(columns=["NH4"])
    y = df["NH4"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    candidates = {
        "MultipleLinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=100, max_depth=15, random_state=42, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=150, max_depth=10, learning_rate=0.05, random_state=42
        ),
    }

    best_model = None
    best_name = None
    best_rmse = float("inf")

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))

        mlflow.log_metric(f"{name}_rmse", rmse)
        mlflow.log_metric(f"{name}_mae", mae)
        mlflow.log_metric(f"{name}_r2", r2)
        print(f"{name} -> RMSE: {rmse:.4f} mg/L | MAE: {mae:.4f} mg/L | R2: {r2:.4f}")

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_name = name

    mlflow.log_param("selected_model", best_name)
    mlflow.log_metric("best_rmse", best_rmse)
    print(f"Geselecteerd winnend model: {best_name} (RMSE: {best_rmse:.4f} mg/L)")

    os.makedirs(args.model_output, exist_ok=True)
    joblib_path = os.path.join(args.model_output, "model.joblib")
    joblib.dump(best_model, joblib_path)

    local_mlflow_dir = os.path.join(args.model_output, "mlflow_model")
    mlflow.sklearn.save_model(sk_model=best_model, path=local_mlflow_dir)
    mlflow.log_artifacts(local_mlflow_dir, artifact_path="model")
    mlflow.log_artifact(joblib_path, artifact_path="model")

    run_id = mlflow.active_run().info.run_id
    mlflow.register_model(
        model_uri=f"runs:/{run_id}/model",
        name=args.registered_model_name,
    )

    mlflow.end_run()


if __name__ == "__main__":
    main()
