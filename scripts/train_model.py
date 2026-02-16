import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

input_path = "/opt/ml/processing/input/rfm.csv"
model_output_path = "/opt/ml/processing/output/model.pkl"

rfm = pd.read_csv(input_path)

scaler = StandardScaler()
scaled = scaler.fit_transform(rfm[["recency","frequency","monetary"]])

model = KMeans(n_clusters=3, random_state=42)
model.fit(scaled)

joblib.dump((model, scaler), model_output_path)

print("Model trained and saved.")
