"""
Etapa 4: Compilação da árvore de decisão em fórmula proposicional (CNF) e
extração de Razões Suficientes Mínimas via PySAT.

Abordagem (baseada em Ignatiev, Narodytska & Marques-Silva, 2019):
1. Cada nó de decisão da árvore (ex.: "hive_temperature <= 34.15") se torna uma
   variável proposicional booleana.
2. Cada caminho raiz-folha se torna uma cláusula que implica a classe da folha.
3. Para uma instância específica, uma Razão Suficiente Mínima é o menor subconjunto
   de literais (condições) que, fixados, FORÇAM a classificação observada — ou seja,
   nenhuma atribuição das variáveis restantes pode mudar o resultado.
"""

import pickle
import numpy as np
import pandas as pd
from sklearn.tree import _tree
from pysat.formula import IDPool
from pysat.solvers import Solver

with open("../results/arvore_surrogate.pkl", "rb") as f:
    arvore = pickle.load(f)

features = ["hive_weight", "hive_temperature", "hive_humidity"]


def extrair_condicoes(tree_model, feature_names):
    """Extrai todas as condições (feature, limiar) únicas usadas na árvore,
    uma por nó interno, e mapeia para um índice de variável proposicional."""
    tree_ = tree_model.tree_
    condicoes = []
    for node_id in range(tree_.node_count):
        if tree_.feature[node_id] != _tree.TREE_UNDEFINED:
            feat = feature_names[tree_.feature[node_id]]
            thr = tree_.threshold[node_id]
            condicoes.append((node_id, feat, thr))
    return condicoes


def caminhos_raiz_folha(tree_model):
    """Retorna todos os caminhos da raiz até as folhas como listas de
    (node_id, vai_para_esquerda) e a classe predita em cada folha."""
    tree_ = tree_model.tree_
    caminhos = []

    def percorrer(node_id, caminho_atual):
        if tree_.feature[node_id] == _tree.TREE_UNDEFINED:
            classe = int(np.argmax(tree_.value[node_id]))
            caminhos.append((list(caminho_atual), classe))
            return
        percorrer(tree_.children_left[node_id], caminho_atual + [(node_id, True)])
        percorrer(tree_.children_right[node_id], caminho_atual + [(node_id, False)])

    percorrer(0, [])
    return caminhos


condicoes = extrair_condicoes(arvore, features)
caminhos = caminhos_raiz_folha(arvore)

print(f"Total de condições (variáveis proposicionais): {len(condicoes)}")
print(f"Total de caminhos raiz-folha (regras): {len(caminhos)}")
print()

# Pool de identificadores de variáveis: uma variável proposicional por condição de nó
pool = IDPool()
node_var = {}
for node_id, feat, thr in condicoes:
    var_nome = f"n{node_id}_{feat}<={thr:.2f}"
    node_var[node_id] = pool.id(var_nome)
    print(f"  Variável {node_var[node_id]:3d}  <=>  {feat} <= {thr:.2f}")

with open("../results/mapa_variaveis.txt", "w") as f:
    for node_id, feat, thr in condicoes:
        f.write(f"{node_var[node_id]}\t{feat} <= {thr:.2f}\n")

print()
print("Exemplo de caminho (regra) extraído da árvore:")
exemplo_caminho, exemplo_classe = caminhos[0]
literais_legiveis = []
for node_id, vai_esquerda in exemplo_caminho:
    feat = [f for nid, f, t in condicoes if nid == node_id][0]
    thr = [t for nid, f, t in condicoes if nid == node_id][0]
    sinal = "<=" if vai_esquerda else ">"
    literais_legiveis.append(f"{feat} {sinal} {thr:.2f}")
print("  SE " + " E ".join(literais_legiveis) + f"  ENTÃO Cluster {exemplo_classe}")

with open("../results/caminhos_arvore.pkl", "wb") as f:
    pickle.dump({"caminhos": caminhos, "condicoes": condicoes, "node_var": node_var}, f)

print("\nEstrutura da árvore compilada salva em results/caminhos_arvore.pkl")
