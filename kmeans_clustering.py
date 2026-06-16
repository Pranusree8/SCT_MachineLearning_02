# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans

# ---------------------------------------
# Load Dataset
# ---------------------------------------
df = pd.read_csv("Mall_Customers.csv")

print("First 5 Rows")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# ---------------------------------------
# Selecting Features
# ---------------------------------------
X = df.iloc[:, [3, 4]].values
# Annual Income and Spending Score

# ---------------------------------------
# Elbow Method
# ---------------------------------------
wcss = []

for i in range(1, 11):
    kmeans = KMeans(
        n_clusters=i,
        init='k-means++',
        random_state=42,
        n_init=10
    )
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(range(1,11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.grid(True)
plt.show()

# ---------------------------------------
# Train KMeans
# ---------------------------------------
kmeans = KMeans(
    n_clusters=5,
    init='k-means++',
    random_state=42,
    n_init=10
)

y_kmeans = kmeans.fit_predict(X)

# ---------------------------------------
# Add Cluster to Dataset
# ---------------------------------------
df["Cluster"] = y_kmeans

print("\nClustered Dataset")
print(df.head())

# ---------------------------------------
# Plot Clusters
# ---------------------------------------
plt.figure(figsize=(10,7))

colors = ['red','blue','green','cyan','magenta']

for i in range(5):
    plt.scatter(
        X[y_kmeans == i,0],
        X[y_kmeans == i,1],
        s=80,
        c=colors[i],
        label=f'Cluster {i+1}'
    )

plt.scatter(
    kmeans.cluster_centers_[:,0],
    kmeans.cluster_centers_[:,1],
    s=300,
    c='yellow',
    label='Centroids',
    edgecolors='black'
)

plt.title("Customer Segments")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.show()

# ---------------------------------------
# Cluster Summary
# ---------------------------------------
print("\nCluster Summary:")
print(df.groupby("Cluster")[["Annual Income (k$)", "Spending Score (1-100)"]].mean())