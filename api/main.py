from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Hospital Readmission Risk API")

# Load saved model artifacts
model = joblib.load("model/readmission_model.pkl")
encoders = joblib.load("model/encoders.pkl")
feature_columns = joblib.load("model/feature_columns.pkl")

class PatientEncounter(BaseModel):
    admission_type_id: int
    discharge_disposition_id: int
    admission_source_id: int
    time_in_hospital: int
    num_lab_procedures: int
    num_procedures: int
    num_medications: int
    number_outpatient: int
    number_emergency: int
    number_inpatient: int
    max_glu_serum: str
    A1Cresult: str
    change: str
    diabetesMed: str

@app.get("/")
def root():
    return {"message": "Hospital Readmission Risk API is running"}

@app.post("/predict")
def predict(encounter: PatientEncounter):
    data = pd.DataFrame([encounter.dict()])

    # Apply the same label encoders used in training
    import numpy as np
    for col, le in encoders.items():
        if col in data.columns:
            if 'Unknown' not in le.classes_:
                le.classes_ = np.append(le.classes_, 'Unknown')
            data[col] = data[col].apply(lambda x: x if x in le.classes_ else 'Unknown')
            data[col] = le.transform(data[col].astype(str))

    data = data[feature_columns]

    risk_proba = model.predict_proba(data)[0][1]
    risk_label = "High Risk" if risk_proba >= 0.5 else "Low Risk"

    return {
        "readmission_risk_probability": round(float(risk_proba), 3),
        "risk_label": risk_label
    }