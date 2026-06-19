"""
Etapa 2: Clusterização K-means (K=2 a 6) sobre temperatura, umidade e peso
Replica a abordagem de Maciel (2018) e Braga et al. (2020a), que usaram K-means
sobre dados do HiveTool.net para identificar padrões sazonais/fisiológicos.
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

df = pd.read_csv("../data/dados_limpos.csv")
features = ["hive_weight", "hive_temperature", "hive_humidity"]
X = df[features].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

resultados = []
for k in range(2, 7):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    resultados.append({"k": k, "silhouette": sil})
    print(f"K={k}: silhouette={sil:.4f}")

melhor_k = max(resultados, key=lambda r: r["silhouette"])["k"]
print(f"\nMelhor K pelo silhouette score: {melhor_k}")

kmeans_final = KMeans(n_clusters=melhor_k, random_state=42, n_init=10)
df["cluster"] = kmeans_final.fit_predict(X_scaled)

centroides_original = scaler.inverse_transform(kmeans_final.cluster_centers_)
print("\nCentroides (escala original):")
for i, c in enumerate(centroides_original):
    print(f"  Cluster {i}: peso={c[0]:.2f}kg, temp={c[1]:.2f}°C, umidade={c[2]:.2f}%")

df.to_csv("../data/dados_com_clusters.csv", index=False)
np.save("../results/centroides.npy", centroides_original)

plt.figure(figsize=(7, 4))
ks = [r["k"] for r in resultados]
sils = [r["silhouette"] for r in resultados]
plt.plot(ks, sils, marker="o", color="#2A6F77")
plt.xlabel("K (número de clusters)")
plt.ylabel("Silhouette score")
plt.title("Seleção de K via Silhouette Score")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("../results/02_silhouette_scores.png", dpi=150)

fig, ax = plt.subplots(figsize=(12, 4))
df["date"] = pd.to_datetime(df["date"])
scatter = ax.scatter(df["date"], df["hive_temperature"], c=df["cluster"], cmap="tab10", s=3)
ax.set_ylabel("Temp. interna (°C)")
ax.set_title(f"Clusters K-means (K={melhor_k}) sobre temperatura interna ao longo do tempo")
legend1 = ax.legend(*scatter.legend_elements(), title="Cluster", loc="upper right")
ax.add_artist(legend1)
plt.tight_layout()
plt.savefig("../results/03_clusters_no_tempo.png", dpi=150)

print("\nGráficos salvos em results/")
