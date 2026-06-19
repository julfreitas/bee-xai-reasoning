"""
Etapa 3: Árvore de decisão como modelo substituto (surrogate) do K-means.

o K-means gera fronteiras de decisão baseadas em distância
euclidiana aos centroides (hiperplanos / bissetrizes), que não são diretamente
proposicionais. A árvore de decisão, por outro lado, gera regras puras do tipo
"se atributo < limiar", que se traduzem em cláusulas lógicas (CNF) de forma direta.
Por isso, treinei a árvore para REPLICAR os rótulos do K-means (não para resolver
o problema original) e medi a fidelidade dessa aproximação.
"""

import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

df = pd.read_csv("../data/dados_com_clusters.csv")
features = ["hive_weight", "hive_temperature", "hive_humidity"]
X = df[features].values
y = df["cluster"].values  

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

melhor_arvore, melhor_fidelidade, melhor_depth = None, 0, None
for depth in [2, 3, 4, 5, 6]:
    arvore = DecisionTreeClassifier(max_depth=depth, random_state=42)
    arvore.fit(X_train, y_train)
    fidelidade = accuracy_score(y_test, arvore.predict(X_test))
    print(f"max_depth={depth}: fidelidade (acordo com K-means) = {fidelidade:.4f}")
    if fidelidade > melhor_fidelidade:
        melhor_fidelidade = fidelidade
        melhor_arvore = arvore
        melhor_depth = depth

print(f"\nMelhor profundidade: {melhor_depth}, fidelidade: {melhor_fidelidade:.4f}")

y_pred_completo = melhor_arvore.predict(X)
fidelidade_completa = accuracy_score(y, y_pred_completo)
print(f"Fidelidade no dataset completo: {fidelidade_completa:.4f}")
print()
print("Relatório de classificação (árvore vs. K-means):")
print(classification_report(y, y_pred_completo))

regras_texto = export_text(melhor_arvore, feature_names=features)
print("\nRegras da árvore:")
print(regras_texto)

with open("../results/regras_arvore.txt", "w") as f:
    f.write(regras_texto)

plt.figure(figsize=(16, 8))
plot_tree(
    melhor_arvore,
    feature_names=features,
    class_names=[f"Cluster {i}" for i in sorted(set(y))],
    filled=True,
    fontsize=9,
)
plt.title(f"Árvore de decisão surrogate (max_depth={melhor_depth}, fidelidade={fidelidade_completa:.2%})")
plt.tight_layout()
plt.savefig("../results/04_arvore_surrogate.png", dpi=150)

import pickle
with open("../results/arvore_surrogate.pkl", "wb") as f:
    pickle.dump(melhor_arvore, f)

metadados = {"depth": melhor_depth, "fidelidade": fidelidade_completa, "features": features}
with open("../results/metadados_arvore.txt", "w") as f:
    f.write(str(metadados))

print("\nÁrvore, regras e gráfico salvos em results/")
