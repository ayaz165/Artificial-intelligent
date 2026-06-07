import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
df = pd.read_csv('disease_symptom_dataset.csv')

# Clean column names
df.columns = df.columns.str.strip()

# Get all unique symptoms
all_symptoms = set()
for col in df.columns[1:]:
    vals = df[col].dropna().str.strip().unique()
    all_symptoms.update(vals)

all_symptoms = sorted(list(all_symptoms))
all_symptoms = [s for s in all_symptoms if s != '']

print(f"Total symptoms found: {len(all_symptoms)}")

# Create binary feature matrix
def create_features(row):
    row_symptoms = [str(v).strip() for v in row.values[1:] if pd.notna(v)]
    return [1 if s in row_symptoms else 0 for s in all_symptoms]

X = df.apply(create_features, axis=1, result_type='expand')
y = df.iloc[:, 0].str.strip()

print(f"Total diseases: {y.nunique()}")
print(f"Total samples: {len(df)}")

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# Save
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('symptoms.pkl', 'wb') as f:
    pickle.dump(all_symptoms, f)

print("Model trained and saved successfully!")