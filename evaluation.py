import os
import pickle
import json
import pandas as pd
from sklearn.metrics import silhouette_score

model_path = "models/gmm_model.pkl"
scaler_path = "models/scaler.pkl"
meta_path = "models/metadata.json"
data_path = "data/Mall_Customers.csv"

# Validate files
if not (os.path.exists(model_path) and os.path.exists(scaler_path) and os.path.exists(meta_path)):
    print("Error: Missing GMM model files. Run 'model_training.py' first.")
    exit()

with open(model_path, "rb") as f:
    gmm = pickle.load(f)

with open(scaler_path, "rb") as f:
    scaler = pickle.load(f)

with open(meta_path, "r") as f:
    metadata = json.load(f)

features = metadata["features"]
df = pd.read_csv(data_path)

# Process Dataset
X = df[features].dropna()
X_scaled = scaler.transform(X)
labels = gmm.predict(X_scaled)

# Quality metrics
bic_score = gmm.bic(X_scaled)
aic_score = gmm.aic(X_scaled)
sil_score = silhouette_score(X_scaled, labels, random_state=42)

print("\n" + "="*45)
print("             GMM EVALUATION REPORT")
print("="*45)
print(f"Features Analyzed  : {features}")
print(f"Total Samples      : {len(X_scaled)}")
print(f"Components (K)     : {gmm.n_components}")
print(f"Covariance Type    : {gmm.covariance_type}")
print(f"BIC Score          : {bic_score:.2f}")
print(f"AIC Score          : {aic_score:.2f}")
print(f"Silhouette Score   : {sil_score:.4f}")
print("\n--- Demographics & Feature Means by GMM Segment ---")
df_eval = X.copy()
df_eval['Segment'] = labels
print(df_eval.groupby('Segment').mean())
print("="*45)