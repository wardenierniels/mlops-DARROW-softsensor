import os
import glob
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="DARROW NH4 Soft Sensor API",
    description="Voorspelt realtime ammoniumconcentratie (NH4 in mg/L) op basis van RWZI-procesdata.",
    version="1.0.0",
)

# Zoek automatisch het gedownloade model.joblib in de inference-map
model = None
model_files = glob.glob("**/model.joblib", recursive=True)
if model_files:
    model = joblib.load(model_files[0])
    print(f"Model succesvol geladen vanaf: {model_files[0]}")
else:
    print("WAARSCHUWING: Geen model.joblib gevonden bij opstarten.")


class SensorInput(BaseModel):
    Q_inf: float = Field(..., example=2450.0, description="Influentdebiet (m3/h)")
    Q_air_1: float = Field(..., example=1200.0, description="Luchtdebiet zone 1 (Nm3/h)")
    Q_air_2: float = Field(..., example=1100.0, description="Luchtdebiet zone 2 (Nm3/h)")
    Q_air_3: float = Field(..., example=950.0, description="Luchtdebiet zone 3 (Nm3/h)")
    Q_air_4: float = Field(..., example=800.0, description="Luchtdebiet zone 4 (Nm3/h)")
    Q_air_5: float = Field(..., example=600.0, description="Luchtdebiet zone 5 (Nm3/h)")
    Temp: float = Field(..., example=16.5, description="Watertemperatuur (°C)")
    hour: int = Field(..., ge=0, le=23, example=14, description="Uur van de dag (0-23)")
    dayofweek: int = Field(..., ge=0, le=6, example=2, description="Dag van de week (0=ma, 6=zo)")


@app.get("/")
def health_check():
    return {
        "status": "online",
        "service": "DARROW NH4 Soft Sensor",
        "model_loaded": model is not None,
    }


@app.post("/predict")
def predict_nh4(data: SensorInput):
    if model is None:
        raise HTTPException(status_code=503, detail="AI model is nog niet geladen.")

    hour_sin = np.sin(2 * np.pi * data.hour / 24.0)
    hour_cos = np.cos(2 * np.pi * data.hour / 24.0)

    features = np.array([[
        data.Q_inf,
        data.Q_air_1,
        data.Q_air_2,
        data.Q_air_3,
        data.Q_air_4,
        data.Q_air_5,
        data.Temp,
        hour_sin,
        hour_cos,
        data.dayofweek,
    ]])

    predicted_nh4 = float(model.predict(features)[0])
    predicted_nh4 = max(0.0, round(predicted_nh4, 3))

    return {
        "predicted_NH4_mg_L": predicted_nh4,
        "unit": "mg/L",
        "status": "alarm_high_nh4" if predicted_nh4 > 2.0 else "normal",
    }
