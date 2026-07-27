import pandas as pd
import numpy as np
from sqlalchemy import create_engine

# --- 1. Load raw data ---
df = pd.read_csv("data/raw/diabetic_data.csv")
print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")

# --- 2. Replace '?' with actual NaN so pandas treats it as missing ---
df = df.replace('?', np.nan)

# --- 3. Drop columns that are mostly missing or not useful for modeling ---
# weight and payer_code are >90% missing in this dataset; medical_specialty is ~50% missing
df = df.drop(columns=['weight', 'payer_code', 'medical_specialty'])

# --- 4. Drop duplicate patient encounters ---
# Keep only the first encounter per patient to avoid leakage from repeat visits
df = df.drop_duplicates(subset='patient_nbr', keep='first')
print(f"After removing duplicate patients: {df.shape[0]} rows")

# --- 5. Create the binary target we actually care about ---
# <30 days = high risk (1), NO or >30 = not high risk (0)
df['readmit_30d'] = (df['readmitted'] == '<30').astype(int)

# --- 6. Fill remaining missing values in diagnosis columns ---
df['diag_1'] = df['diag_1'].fillna('Unknown')
df['diag_2'] = df['diag_2'].fillna('Unknown')
df['diag_3'] = df['diag_3'].fillna('Unknown')
df['race'] = df['race'].fillna('Unknown')

# --- 7. Build dimension tables ---
patients_dim = df[['patient_nbr', 'race', 'gender', 'age']].drop_duplicates(subset='patient_nbr')

diagnoses_dim = df[['encounter_id', 'diag_1', 'diag_2', 'diag_3', 'number_diagnoses']]

# --- 8. Build the fact table (core encounter-level data) ---
fact_encounters = df[[
    'encounter_id', 'patient_nbr', 'admission_type_id', 'discharge_disposition_id',
    'admission_source_id', 'time_in_hospital', 'num_lab_procedures', 'num_procedures',
    'num_medications', 'number_outpatient', 'number_emergency', 'number_inpatient',
    'max_glu_serum', 'A1Cresult', 'change', 'diabetesMed', 'readmit_30d'
]]

# --- 9. Load everything into PostgreSQL ---
engine = create_engine("postgresql://postgres:ragavi!21@localhost:5432/hospital_readmission")

patients_dim.to_sql('dim_patients', engine, if_exists='replace', index=False)
diagnoses_dim.to_sql('dim_diagnoses', engine, if_exists='replace', index=False)
fact_encounters.to_sql('fact_encounters', engine, if_exists='replace', index=False)

print("ETL complete. Tables loaded: dim_patients, dim_diagnoses, fact_encounters")