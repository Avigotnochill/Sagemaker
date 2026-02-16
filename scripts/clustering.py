from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

def run_kmeans(rfm, n_clusters=2):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(rfm[['recency','frequency','monetary']])

    model = KMeans(n_clusters=n_clusters, random_state=42)
    rfm['cluster'] = model.fit_predict(scaled)

    return rfm, model
