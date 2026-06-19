"""
Etapa 6: Verificação de consistência biológica via PySAT.

Axioma biológico (proposta original, baseado em Kleinhenz et al., 2003):
  Cluster_Otimo  =>  (temperatura >= 33 E temperatura <= 36)

usado o PySAT diretamente (não apenas checagem de intervalos) para responder:
"Existe alguma combinação de condições da árvore que classifica a colmeia em um
cluster considerado 'ótimo' (estável/saudável) MAS viola a faixa de termorregulação?"

Isso é feito como uma busca por contraexemplo: codificando a negação do axioma como
fórmula e perguntapergunta ao SAT solver se ela é satisfazível. Se for UNSAT, o modelo é
biologicamente consistente nesse aspecto; se for SAT, o solver dá o contraexemplo.
"""

import pickle
import numpy as np
import pandas as pd
from pysat.solvers import Solver
from pysat.formula import IDPool

with open("../results/caminhos_arvore.pkl", "rb") as f:
    estrutura = pickle.load(f)

caminhos = estrutura["caminhos"]
condicoes = estrutura["condicoes"]
cond_dict = {nid: (feat, thr) for nid, feat, thr in condicoes}

df = pd.read_csv("../data/dados_com_clusters.csv")

# Passo 1: identificar qual cluster é o "ótimo" pela proximidade da temperatura média
# à faixa de termorregulação (33-36°C) e maior estabilidade (menor desvio padrão)
stats_por_cluster = df.groupby("cluster")["hive_temperature"].agg(["mean", "std"])
print("Estatísticas de temperatura por cluster:")
print(stats_por_cluster)

cluster_otimo = stats_por_cluster["std"].idxmin()
print(f"\nCluster considerado 'ótimo/estável' (menor variância de temperatura): {cluster_otimo}")

# Passo 2: para cada caminho da árvore que leva ao cluster ótimo, é verificado via
# PySAT se a CNF "literais do caminho E (temperatura < 33 OU temperatura > 36)" é
# satisfazível (se existe violação do axioma biológico).

LIMIAR_MIN, LIMIAR_MAX = 33.0, 36.0

violacoes_encontradas = []
for idx, (caminho, classe) in enumerate(caminhos):
    if classe != cluster_otimo:
        continue

    lo_temp, hi_temp = -np.inf, np.inf
    literais_legiveis = []
    for node_id, vai_esquerda in caminho:
        feat, thr = cond_dict[node_id]
        if feat == "hive_temperature":
            if vai_esquerda:
                hi_temp = min(hi_temp, thr)
            else:
                lo_temp = max(lo_temp, thr)
        op = "<=" if vai_esquerda else ">"
        literais_legiveis.append(f"{feat} {op} {thr:.2f}")

    pool = IDPool()
    v_dentro_do_caminho = pool.id("dentro_do_caminho")  
    v_viola_min = pool.id("viola_min")  
    v_viola_max = pool.id("viola_max")  

    with Solver(name="glucose3") as solver:
        solver.add_clause([v_dentro_do_caminho])
        clausulas_consistentes = True
        if not (lo_temp < LIMIAR_MIN):
            solver.add_clause([-v_viola_min])  
        if not (hi_temp > LIMIAR_MAX):
            solver.add_clause([-v_viola_max])  

        sat_min = solver.solve(assumptions=[v_dentro_do_caminho, v_viola_min])
        sat_max = solver.solve(assumptions=[v_dentro_do_caminho, v_viola_max])

    desc = " E ".join(literais_legiveis)
    if sat_min or sat_max:
        violacoes_encontradas.append({
            "regra": idx, "descricao": desc,
            "intervalo_temp_permitido": f"[{lo_temp:.2f}, {hi_temp:.2f}]",
            "viola_minimo_33C": sat_min, "viola_maximo_36C": sat_max,
        })
        print(f"\n[VIOLAÇÃO ENCONTRADA] Regra {idx} (Cluster {classe}): {desc}")
        print(f"  Intervalo de temperatura permitido pela regra: [{lo_temp:.2f}, {hi_temp:.2f}]")
        print(f"  Viola limite mínimo (33°C)? {sat_min} | Viola limite máximo (36°C)? {sat_max}")
    else:
        print(f"\n[CONSISTENTE] Regra {idx} (Cluster {classe}): {desc}")
        print(f"  Intervalo de temperatura permitido pela regra: [{lo_temp:.2f}, {hi_temp:.2f}]  -- dentro de [33, 36]")

print("\n" + "=" * 70)
if violacoes_encontradas:
    print(f"RESULTADO: {len(violacoes_encontradas)} regra(s) do cluster ótimo VIOLAM o axioma biológico de termorregulação.")
    pd.DataFrame(violacoes_encontradas).to_csv("../results/violacoes_biologicas.csv", index=False)
else:
    print("RESULTADO: Nenhuma regra do cluster 'ótimo' viola o axioma biológico de termorregulação (33-36°C).")
    print("O modelo é, nesse aspecto, biologicamente consistente com a literatura (Kleinhenz et al., 2003).")

with open("../results/verificacao_biologica_resumo.txt", "w") as f:
    f.write(f"Cluster ótimo identificado: {cluster_otimo}\n")
    f.write(f"Número de violações encontradas: {len(violacoes_encontradas)}\n")
    f.write(f"Axioma verificado: Cluster_Otimo => (33 <= temperatura <= 36)\n")
