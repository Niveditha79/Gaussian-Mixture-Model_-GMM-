import os
import pickle
import json
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# Ensure models directory exists
os.makedirs("models", exist_ok=True)

data_path = "data/Mall_Customers.csv"

if not os.path.exists(data_path):
    raise FileNotFoundError(f"Could not find '{data_path}'. Please verify the path.")

# 1. Load Dataset
df = pd.read_csv(data_path)

# 2. Select variables for customer segmentation
features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
X = df[features].dropna()

# 3. Standardize variables
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Train Gaussian Mixture Model (5 components, full covariance)
n_components = 5
gmm = GaussianMixture(n_components=n_components, covariance_type='full', random_state=42)
gmm.fit(X_scaled)

# 5. Save model, scaler, and metadata
with open("models/gmm_model.pkl", "wb") as f:
    pickle.dump(gmm, f)

with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Store feature list configuration
with open("models/metadata.json", "w") as f:
    json.dump({
        "features": features, 
        "n_components": n_components,
        "covariance_type": "full"
    }, f)

print("GMM Model training successfully finished.")