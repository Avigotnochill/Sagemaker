import pandas as pd
from datetime import datetime

input_path = "/opt/ml/processing/input/christmas_crm.csv"
output_path = "/opt/ml/processing/output/rfm.csv"

df = pd.read_csv(input_path)
df["order_ts"] = pd.to_datetime(df["order_ts"])

today = datetime.now()

rfm = df.groupby("customer_id").agg({
    "order_ts": lambda x: (today - x.max()).days,
    "order_id": "count",
    "price": "sum"
}).reset_index()

rfm.columns = ["customer_id", "recency", "frequency", "monetary"]

rfm.to_csv(output_path, index=False)

print("RFM features saved.")
