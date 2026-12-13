import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
def generate_synthetic_data(n_samples: int = 500, random_state: int = 42) -> pd.DataFrame:
    np.random.seed(random_state)
    rainfall = np.random.uniform(0.0, 300.0, n_samples)
    soil_moisture = np.random.uniform(10.0, 100.0, n_samples)
    slope_angle = np.random.uniform(5.0, 60.0, n_samples)
    humidity = np.random.uniform(20.0, 100.0, n_samples)
    risk_score = (
        0.35 * (rainfall / 300.0) +
        0.30 * (soil_moisture / 100.0) +
        0.25 * (slope_angle / 60.0) +
        0.10 * (humidity / 100.0) +
        np.random.normal(0, 0.04, n_samples)
    )
    conditions = [
        risk_score < 0.40,
        (risk_score >= 0.40) & (risk_score < 0.65),
        risk_score >= 0.65
    ]
    landslide_risk = np.select(conditions, [0, 1, 2], default=1)
    return pd.DataFrame({
        'Rainfall_mm': np.round(rainfall, 2),
        'Soil_Moisture_percent': np.round(soil_moisture, 2),
        'Slope_angle': np.round(slope_angle, 2),
        'Humidity': np.round(humidity, 2),
        'Landslide_Risk': landslide_risk
    })
def train_and_save_model(model_path: str = 'model.pkl'):
    df = generate_synthetic_data(n_samples=500)
    features = ['Rainfall_mm', 'Soil_Moisture_percent', 'Slope_angle', 'Humidity']
    X, y = df[features], df['Landslide_Risk']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    rf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    rf.fit(X_train, y_train)
    print("--- Model Evaluation Report ---")
    print(classification_report(y_test, rf.predict(X_test), target_names=['Safe (0)', 'Warning (1)', 'High Risk (2)']))
    joblib.dump(rf, model_path)
    print(f"\n[SUCCESS] Model successfully saved to {model_path}!")
if __name__ == '__main__':
    train_and_save_model()