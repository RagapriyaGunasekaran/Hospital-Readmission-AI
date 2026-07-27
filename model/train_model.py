import pandas as pd
import joblib
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score

# --- 1. Load the fact table back from PostgreSQL ---
engine = create_engine("postgresql://postgres:ragavi!21@localhost:5432/hospital_readmission")
df = pd.read_sql("SELECT * FROM fact_encounters", engine)
print(f"Loaded {df.shape[0]} rows for training")

# --- 2. Separate features and target ---
X = df.drop(columns=['encounter_id', 'patient_nbr', 'readmit_30d'])
y = df['readmit_30d']

# --- 3. Encode categorical columns (models need numbers, not text) ---
categorical_cols = X.select_dtypes(include='object').columns
encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = X[col].fillna('Unknown')
    X[col] = le.fit_transform(X[col].astype(str))
    encoders[col] = le

# --- 4. Train/test split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- 5. Train the model ---
# class_weight='balanced' handles the imbalance we saw earlier (~11% positive class)
model = RandomForestClassifier(
    n_estimators=200, max_depth=10, class_weight='balanced', random_state=42
)
model.fit(X_train, y_train)

# --- 6. Evaluate ---
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\nClassification report:")
print(classification_report(y_test, y_pred))
print(f"ROC-AUC score: {roc_auc_score(y_test, y_proba):.3f}")

# --- 7. Feature importance ---
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nTop 10 most important features:")
print(importances.head(10))

# --- 8. Save the model and encoders for later use in the API ---
joblib.dump(model, 'model/readmission_model.pkl')
joblib.dump(encoders, 'model/encoders.pkl')
joblib.dump(list(X.columns), 'model/feature_columns.pkl')
print("\nModel saved to model/readmission_model.pkl")