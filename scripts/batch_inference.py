import pandas as pd
import joblib
import os

for root, dirs, files in os.walk("/opt/ml/processing"):
    print("ROOT:", root)
    print("FILES:", files)

raw_path = "/opt/ml/processing/input/raw/christmas_crm.csv"
rfm_path = "/opt/ml/processing/input/features/rfm.csv"
model_path = "/opt/ml/processing/input/model/model.pkl"

output_path = "/opt/ml/processing/output/recommendations.csv"

df = pd.read_csv(raw_path)
rfm = pd.read_csv(rfm_path)

model, scaler = joblib.load(model_path)

scaled = scaler.transform(rfm[["recency","frequency","monetary"]])
rfm["cluster"] = model.predict(scaled)

cluster_data = df.merge(rfm[["customer_id","cluster"]], on="customer_id")

cluster_popularity = (
    cluster_data
    .groupby(["cluster","product_id"])["quantity"]
    .sum()
    .reset_index()
    .sort_values(["cluster","quantity"], ascending=[True, False])
)

recommendations = []

for customer in rfm["customer_id"]:

    customer_cluster = rfm[rfm["customer_id"]==customer]["cluster"].values[0]
    bought = df[df["customer_id"]==customer]["product_id"].unique()

    cluster_products = cluster_popularity[
        cluster_popularity["cluster"]==customer_cluster
    ]

    rank = 1
    for _, row in cluster_products.iterrows():
        product = row["product_id"]

        if product not in bought:
            recommendations.append({
                "customer_id": customer,
                "recommended_product": product,
                "rank": rank
            })
            rank += 1

        if rank > 3:
            break

pd.DataFrame(recommendations).to_csv(output_path, index=False)

print("Recommendations generated.")
