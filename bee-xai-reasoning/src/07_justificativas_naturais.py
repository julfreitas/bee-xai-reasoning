"""
Etapa 7: Mapeamento de clusters numéricos para rótulos semânticos e geração de
justificativas em linguagem natural a partir das Razões Suficientes Mínimas.
"""

import pandas as pd

df = pd.read_csv("../data/dados_com_clusters.csv")
rsm = pd.read_csv("../results/razoes_suficientes_minimas.csv")

stats = df.groupby("cluster")[["hive_weight", "hive_temperature", "hive_humidity"]].mean()
print("Perfil médio por cluster:")
print(stats)

rotulos = {
    0: "Colônia em estabelecimento (peso baixo, possivelmente pós-enxameação ou início de monitoramento)",
    1: "Colônia em estado estável de baixa umidade interna",
    2: "Colônia em estado estável de alta umidade interna (possível pós-chuva ou fluxo de néctar)",
}

print("\nRótulos semânticos atribuídos:")
for c, r in rotulos.items():
    print(f"  Cluster {c}: {r}")

def gerar_justificativa(row):
    explicacao = row["explicacao_minima"]
    cluster = row["cluster"]
    rotulo = rotulos.get(cluster, f"Cluster {cluster}")
    explicacao_natural = (
        explicacao.replace("hive_weight", "o peso da colmeia")
        .replace("hive_temperature", "a temperatura interna")
        .replace("hive_humidity", "a umidade interna")
        .replace("<=", "é menor ou igual a")
        .replace(">", "é maior que")
    )
    return f"A colônia está classificada como '{rotulo}' porque {explicacao_natural}."

rsm["justificativa_natural"] = rsm.apply(gerar_justificativa, axis=1)
rsm.to_csv("../results/justificativas_finais.csv", index=False)

print("\nExemplos de justificativas geradas:")
for just in rsm["justificativa_natural"].head(4):
    print(f"  - {just}")

print("\nArquivo final salvo em results/justificativas_finais.csv")
