import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("../data/FHA_Stade1_30dias.csv")
df["date"] = pd.to_datetime(df["date"])

cols = ["date", "hive_weight", "hive_temperature", "hive_humidity"]
df = df[cols].dropna().reset_index(drop=True)

print(f"Total de registros: {len(df)}")
print(f"Período: {df['date'].min()} até {df['date'].max()}")
print()
print(df[["hive_weight", "hive_temperature", "hive_humidity"]].describe())

df.to_csv("../data/dados_limpos.csv", index=False)

fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
axes[0].plot(df["date"], df["hive_weight"], color="#8B5E3C", linewidth=0.8)
axes[0].set_ylabel("Peso (kg)")
axes[0].set_title("Série temporal — Colmeia FHA_Stade1 (30 dias)")

axes[1].plot(df["date"], df["hive_temperature"], color="#D62828", linewidth=0.8)
axes[1].axhspan(33, 36, color="green", alpha=0.15, label="Faixa de termorregulação (33-36°C)")
axes[1].set_ylabel("Temp. interna (°C)")
axes[1].legend(loc="upper right", fontsize=8)

axes[2].plot(df["date"], df["hive_humidity"], color="#1D70A2", linewidth=0.8)
axes[2].set_ylabel("Umidade (%)")
axes[2].set_xlabel("Data")

plt.tight_layout()
plt.savefig("../results/01_series_temporais.png", dpi=150)
print("\nGráfico salvo em results/01_series_temporais.png")
