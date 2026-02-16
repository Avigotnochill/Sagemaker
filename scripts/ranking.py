import boto3
import pandas as pd
import io

BUCKET = "crm-reco-poc-aradhya"
INPUT_KEY = "raw/christmas_crm.csv"
OUTPUT_KEY = "output/recommendations.csv"

# --------------------------------
# Load raw data from S3
# --------------------------------
s3 = boto3.client("s3")
obj = s3.get_object(Bucket=BUCKET, Key=INPUT_KEY)
df = pd.read_csv(obj["Body"])

# --------------------------------
# Simple Popularity-Based Recommendation
# --------------------------------
product_popularity = (
    df.groupby("product_id")["quantity"]
    .sum()
    .sort_values(ascending=False)
)

recommendations = []

for customer in df["customer_id"].unique():

    bought_products = df[df["customer_id"] == customer]["product_id"].unique()
    rank = 1

    for product in product_popularity.index:
        if product not in bought_products:
            recommendations.append({
                "customer_id": customer,
                "recommended_product": product,
                "rank": rank
            })
            rank += 1

        if rank > 3:
            break

# --------------------------------
# Create DataFrame
# --------------------------------
recommendations_df = pd.DataFrame(recommendations)

# --------------------------------
# Save to S3 (Overwrite)
# --------------------------------
csv_buffer = io.StringIO()
recommendations_df.to_csv(csv_buffer, index=False)

s3.put_object(
    Bucket=BUCKET,
    Key=OUTPUT_KEY,
    Body=csv_buffer.getvalue()
)

print("Recommendations written to S3 successfully.")
