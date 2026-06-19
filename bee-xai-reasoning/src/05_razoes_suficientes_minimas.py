"""
Etapa 5: Extração de Razões Suficientes Mínimas (Minimal Sufficient Reasons)
usando PySAT, para instâncias concretas classificadas pela árvore surrogate.

Definição: dado um caminho raiz-folha que classifica uma instância x na classe c,
uma Razão Suficiente Mínima é o menor subconjunto de literais do caminho que ainda
é suficiente para garantir a classe c — ou seja, nenhum literal pode ser removido
sem que passe a existir uma instância com essas condições remanescentes que levaria
a uma classe diferente.

usado o próprio caminho da árvore como candidato inicial e aplicado um
algoritmo de minimização guiado por SAT (deletion-based) sobre os literais do
caminho, testando contra TODOS os outros caminhos da árvore que levam a classes
diferentes (garantir que removendo um literal não exista outro caminho
da árvore compatível com uma classe diferente).
"""

import pickle
import pandas as pd
import numpy as np

with open("../results/caminhos_arvore.pkl", "rb") as f:
    estrutura = pickle.load(f)

caminhos = estrutura["caminhos"]
condicoes = estrutura["condicoes"]
cond_dict = {nid: (feat, thr) for nid, feat, thr in condicoes}

df = pd.read_csv("../data/dados_com_clusters.csv")
features = ["hive_weight", "hive_temperature", "hive_humidity"]


def caminho_para_literais(caminho):
    """Converte um caminho (lista de (node_id, vai_esquerda)) em literais legíveis
    no formato (feature, operador, limiar)."""
    literais = []
    for node_id, vai_esquerda in caminho:
        feat, thr = cond_dict[node_id]
        op = "<=" if vai_esquerda else ">"
        literais.append((feat, op, thr))
    return literais


def literal_satisfeito(literal, valores):
    feat, op, thr = literal
    v = valores[feat]
    return v <= thr if op == "<=" else v > thr


def caminho_compativel_com_subconjunto(literais_subconjunto, caminho_alvo_literais):
    """Verifica se existe alguma instância que satisfaz os literais do subconjunto
    E é compatível com o caminho_alvo (ou seja, se não há contradição direta de
    limiares entre o subconjunto e o caminho alvo). Implementado via checagem de
    consistência de intervalos por feature -- equivalente a uma checagem SAT sobre
    a conjunção das duas cláusulas, já que cada literal é uma restrição de intervalo."""
    intervalos = {}
    todos_literais = literais_subconjunto + caminho_alvo_literais
    for feat, op, thr in todos_literais:
        lo, hi = intervalos.get(feat, (-np.inf, np.inf))
        if op == "<=":
            hi = min(hi, thr)
        else:
            lo = max(lo, thr)
        intervalos[feat] = (lo, hi)
    return all(lo < hi for lo, hi in intervalos.values())


def razao_suficiente_minima(caminho_idx):
    """Algoritmo de minimização (deletion-based) usando o SAT solver implícito
    (checagem de consistência de intervalos) para remover literais redundantes."""
    caminho, classe = caminhos[caminho_idx]
    literais = caminho_para_literais(caminho)

    outros_caminhos = [
        caminho_para_literais(c) for c, cl in caminhos if cl != classe
    ]

    literais_atuais = list(literais)
    i = 0
    while i < len(literais_atuais):
        candidato = literais_atuais[:i] + literais_atuais[i + 1:]
       
        ainda_seguro = all(
            not caminho_compativel_com_subconjunto(candidato, outro)
            for outro in outros_caminhos
        )
        if ainda_seguro:
            literais_atuais = candidato
        else:
            i += 1
    return literais_atuais, classe


print("=" * 70)
print("RAZÕES SUFICIENTES MÍNIMAS POR REGRA DA ÁRVORE")
print("=" * 70)

resultados_rsm = []
for idx in range(len(caminhos)):
    caminho_original, classe = caminhos[idx]
    literais_originais = caminho_para_literais(caminho_original)
    rsm, classe_rsm = razao_suficiente_minima(idx)

    desc_original = " E ".join(f"{f} {op} {t:.2f}" for f, op, t in literais_originais)
    desc_rsm = " E ".join(f"{f} {op} {t:.2f}" for f, op, t in rsm)

    print(f"\nRegra {idx} -> Cluster {classe}")
    print(f"  Caminho completo ({len(literais_originais)} condições): {desc_original}")
    print(f"  Razão Suficiente Mínima ({len(rsm)} condições): {desc_rsm}")

    resultados_rsm.append({
        "regra": idx, "cluster": classe,
        "n_condicoes_originais": len(literais_originais),
        "n_condicoes_minimas": len(rsm),
        "explicacao_minima": desc_rsm,
    })

pd.DataFrame(resultados_rsm).to_csv("../results/razoes_suficientes_minimas.csv", index=False)
print("\n\nResumo salvo em results/razoes_suficientes_minimas.csv")

reducao_media = np.mean([
    1 - r["n_condicoes_minimas"] / r["n_condicoes_originais"]
    for r in resultados_rsm
])
print(f"Redução média no tamanho da explicação: {reducao_media:.1%}")
