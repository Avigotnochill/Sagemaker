import pandas as pd
import numpy as np
import os
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Input and Output paths
input_path = "/opt/ml/processing/input/christmas_crm.csv"
output_path = "/opt/ml/processing/output/recommendations.csv"

# =========================
# Load Data
# =========================
df = pd.read_csv(input_path)
df['order_ts'] = pd.to_datetime(df['order_ts'])

# =========================
# Feature Engineering (RFM)
# =========================
today = datetime.now()

rfm = df.groupby("customer_id").agg({
    "order_ts": lambda x: (today - x.max()).days,
    "order_id": "count",
    "price": "sum"
}).reset_index()

rfm.columns = ["customer_id", "recency", "frequency", "monetary"]

# =========================
# Train KMeans
# =========================
scaler = StandardScaler()
scaled = scaler.fit_transform(rfm[['recency','frequency','monetary']])

model = KMeans(n_clusters=3, random_state=42)
rfm['cluster'] = model.fit_predict(scaled)

# =========================
# Generate Recommendations
# =========================
cluster_data = df.merge(rfm[['customer_id','cluster']], on='customer_id')

cluster_popularity = (
    cluster_data
    .groupby(['cluster','product_id'])['quantity']
    .sum()
    .reset_index()
    .sort_values(['cluster','quantity'], ascending=[True, False])
)

recommendations = []

for customer in rfm['customer_id']:

    customer_cluster = rfm[rfm['customer_id']==customer]['cluster'].values[0]
    bought = df[df['customer_id']==customer]['product_id'].unique()

    cluster_products = cluster_popularity[
        cluster_popularity['cluster']==customer_cluster
    ]

    rank = 1
    for _, row in cluster_products.iterrows():
        product = row['product_id']

        if product not in bought:
            recommendations.append({
                "customer_id": customer,
                "recommended_product": product,
                "score": round(row['quantity'] / cluster_products['quantity'].max(), 2),
                "rank": rank
            })
            rank += 1

        if rank > 3:
            break

recommendations_df = pd.DataFrame(recommendations)

# =========================
# Save Output
# =========================
recommendations_df.to_csv(output_path, index=False)

print("Pipeline step completed successfully.")
